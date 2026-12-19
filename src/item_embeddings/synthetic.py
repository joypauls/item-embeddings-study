"""Synthetic user-item interactions with known latent structure.

Generative process:

1. Each category has a random unit vector. An item's latent vector is its category's
   vector plus Gaussian noise, rescaled to unit length.
2. Each user has one or more categories of interest. Their latent vector is a random
   weighted mix of those category vectors plus Gaussian noise, rescaled to unit length.
3. Item popularity follows a power law, independent of category.
4. Each user makes a Poisson number of baskets at uniformly random times. Rates
   vary between users, so many interact rarely or never.
5. Basket items are distinct. Each is drawn from a mixture: with probability `noise` by
   popularity alone, otherwise by popularity * exp(affinity_strength * cosine similarity).
"""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl

from item_embeddings.data import Dataset, GroundTruth

# Shape of the gamma distribution of user activity rates. Lower is more unequal.
_ACTIVITY_SHAPE = 1.0
_SECONDS_PER_DAY = 24 * 60 * 60

type FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


@dataclass(frozen=True, kw_only=True)
class SyntheticConfig:
    n_users: int = 1_000
    n_items: int = 500
    n_categories: int = 20
    latent_dim: int = 16

    start: datetime = datetime(2024, 1, 1)
    n_days: int = 365
    mean_baskets: float = 5.0
    """Average baskets per user over the whole period."""
    mean_basket_size: float = 2.5
    """Average distinct items per basket, before capping at the catalog size."""

    max_interests: int = 3
    """Each user is interested in between 1 and this many categories."""
    latent_spread: float = 0.5
    """Noise around category vectors. 0 makes all items in a category identical."""
    affinity_strength: float = 6.0
    """How strongly interests drive item choice. 0 means not at all."""
    popularity_skew: float = 0.8
    """Power-law exponent of item popularity. 0 makes all items equally popular."""
    noise: float = 0.1
    """Probability that an item is chosen without regard to the user's interests."""

    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("n_users", "n_items", "n_categories", "latent_dim", "n_days"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        for name in (
            "mean_baskets",
            "latent_spread",
            "affinity_strength",
            "popularity_skew",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.n_categories > self.n_items:
            raise ValueError("n_categories must not exceed n_items")
        if not 1 <= self.max_interests <= self.n_categories:
            raise ValueError("max_interests must be between 1 and n_categories")
        if self.mean_basket_size < 1:
            raise ValueError("mean_basket_size must be at least 1")
        if not 0 <= self.noise <= 1:
            raise ValueError("noise must be between 0 and 1")


def generate(config: SyntheticConfig) -> Dataset:
    """Generate a dataset. The same config always produces the same data."""
    rng = np.random.default_rng(config.seed)

    category_latents = _normalize(rng.normal(size=(config.n_categories, config.latent_dim)))
    # Near-equal category sizes, with no empty categories.
    item_categories = rng.permutation(np.arange(config.n_items) % config.n_categories)
    item_latents = _perturb(category_latents[item_categories], config.latent_spread, rng)
    user_latents = _perturb(
        _sample_interest_weights(config, rng) @ category_latents,
        config.latent_spread,
        rng,
    )
    popularity = rng.permutation(np.arange(1, config.n_items + 1) ** -config.popularity_skew)
    popularity /= popularity.sum()

    item_ids = np.arange(config.n_items)
    return Dataset(
        events=_generate_events(config, user_latents, item_latents, popularity, rng),
        items=pl.DataFrame({"item_id": item_ids, "category": item_categories}),
        ground_truth=GroundTruth(
            users=pl.DataFrame(
                {
                    "user_id": np.arange(config.n_users),
                    "latent": user_latents,
                }
            ),
            items=pl.DataFrame(
                {"item_id": item_ids, "latent": item_latents, "popularity": popularity}
            ),
        ),
    )


def _normalize(vectors: FloatArray) -> FloatArray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _perturb(vectors: FloatArray, spread: float, rng: np.random.Generator) -> FloatArray:
    # Scaling by sqrt(dim) keeps the noise's length near `spread` in any dimension.
    noise = rng.normal(scale=spread / np.sqrt(vectors.shape[1]), size=vectors.shape)
    return _normalize(vectors + noise)


def _sample_interest_weights(config: SyntheticConfig, rng: np.random.Generator) -> FloatArray:
    """Return a (users, categories) matrix whose rows sum to 1."""
    weights = np.zeros((config.n_users, config.n_categories))
    for row in weights:
        n_interests = rng.integers(1, config.max_interests + 1)
        interests = rng.choice(config.n_categories, size=n_interests, replace=False)
        row[interests] = rng.dirichlet(np.ones(n_interests))
    return weights


def _generate_events(
    config: SyntheticConfig,
    user_latents: FloatArray,
    item_latents: FloatArray,
    popularity: FloatArray,
    rng: np.random.Generator,
) -> pl.DataFrame:
    rates = rng.gamma(
        _ACTIVITY_SHAPE,
        config.mean_baskets / _ACTIVITY_SHAPE,
        size=config.n_users,
    )
    # One entry per basket, grouped by user.
    user_ids = np.repeat(np.arange(config.n_users), rng.poisson(rates))
    n_baskets = len(user_ids)
    seconds = rng.integers(config.n_days * _SECONDS_PER_DAY, size=n_baskets)
    basket_sizes = 1 + rng.poisson(config.mean_basket_size - 1, size=n_baskets)
    basket_sizes = np.minimum(basket_sizes, config.n_items)

    # Number baskets chronologically so that IDs do not reveal the grouping.
    basket_ids = np.empty(n_baskets, dtype=np.int64)
    basket_ids[np.argsort(seconds, kind="stable")] = np.arange(n_baskets)

    item_ids = np.empty(basket_sizes.sum(), dtype=np.int64)
    position = 0
    previous_user = -1
    probabilities = popularity
    for user_id, size in zip(user_ids, basket_sizes, strict=True):
        if user_id != previous_user:
            affinity = item_latents @ user_latents[user_id]
            interest = popularity * np.exp(config.affinity_strength * affinity)
            interest /= interest.sum()
            probabilities = (1 - config.noise) * interest + config.noise * popularity
            previous_user = user_id
        item_ids[position : position + size] = rng.choice(
            config.n_items, size=size, replace=False, p=probabilities
        )
        position += size

    timestamps = np.datetime64(config.start, "us") + seconds.astype("timedelta64[s]")
    return pl.DataFrame(
        {
            "basket_id": np.repeat(basket_ids, basket_sizes),
            "user_id": np.repeat(user_ids, basket_sizes),
            "item_id": item_ids,
            "timestamp": np.repeat(timestamps, basket_sizes),
        }
    ).sort("basket_id", "item_id")
