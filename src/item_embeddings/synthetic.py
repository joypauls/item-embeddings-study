"""Synthetic customer-item interactions with known latent structure.

Generative process:

1. Each category has a random unit vector. An item's latent vector is its category's
   vector plus Gaussian noise, rescaled to unit length.
2. Each customer has one or more categories of interest. Their latent vector is a random
   weighted mix of those category vectors plus Gaussian noise, rescaled to unit length.
3. Item popularity follows a power law, independent of category.
4. Each customer makes a Poisson number of transactions at uniformly random times. Rates
   vary between customers, so many buy rarely or never.
5. Basket items are distinct. Each is drawn from a mixture: with probability `noise` by
   popularity alone, otherwise by popularity * exp(affinity_strength * cosine similarity).
"""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl

# Shape of the gamma distribution of customer purchase rates. Lower is more unequal.
_ACTIVITY_SHAPE = 1.0
_SECONDS_PER_DAY = 24 * 60 * 60

type FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


@dataclass(frozen=True, kw_only=True)
class SyntheticConfig:
    n_customers: int = 1_000
    n_items: int = 500
    n_categories: int = 20
    latent_dim: int = 16

    start: datetime = datetime(2024, 1, 1)
    n_days: int = 365
    mean_transactions: float = 5.0
    """Average transactions per customer over the whole period."""
    mean_basket_size: float = 2.5
    """Average distinct items per transaction, before capping at the catalog size."""

    max_interests: int = 3
    """Each customer is interested in between 1 and this many categories."""
    latent_spread: float = 0.5
    """Noise around category vectors. 0 makes all items in a category identical."""
    affinity_strength: float = 6.0
    """How strongly interests drive item choice. 0 means not at all."""
    popularity_skew: float = 0.8
    """Power-law exponent of item popularity. 0 makes all items equally popular."""
    noise: float = 0.1
    """Probability that an item is chosen without regard to the customer's interests."""

    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("n_customers", "n_items", "n_categories", "latent_dim", "n_days"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        for name in (
            "mean_transactions",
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


@dataclass(frozen=True)
class GroundTruth:
    """Hidden simulator state. For evaluation only, never for training."""

    customers: pl.DataFrame
    """customer_id, latent. Includes customers who never purchased."""
    items: pl.DataFrame
    """item_id, latent, popularity (base choice probability, sums to 1)."""


@dataclass(frozen=True)
class SyntheticDataset:
    events: pl.DataFrame
    """transaction_id, customer_id, item_id, timestamp. One row per item in a basket."""
    items: pl.DataFrame
    """item_id, category_id. Includes items that were never purchased."""
    ground_truth: GroundTruth


def generate(config: SyntheticConfig) -> SyntheticDataset:
    """Generate a dataset. The same config always produces the same data."""
    rng = np.random.default_rng(config.seed)

    category_latents = _normalize(rng.normal(size=(config.n_categories, config.latent_dim)))
    # Near-equal category sizes, with no empty categories.
    item_categories = rng.permutation(np.arange(config.n_items) % config.n_categories)
    item_latents = _perturb(category_latents[item_categories], config.latent_spread, rng)
    customer_latents = _perturb(
        _sample_interest_weights(config, rng) @ category_latents,
        config.latent_spread,
        rng,
    )
    popularity = rng.permutation(np.arange(1, config.n_items + 1) ** -config.popularity_skew)
    popularity /= popularity.sum()

    item_ids = np.arange(config.n_items)
    return SyntheticDataset(
        events=_generate_events(config, customer_latents, item_latents, popularity, rng),
        items=pl.DataFrame({"item_id": item_ids, "category_id": item_categories}),
        ground_truth=GroundTruth(
            customers=pl.DataFrame(
                {
                    "customer_id": np.arange(config.n_customers),
                    "latent": customer_latents,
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
    """Return a (customers, categories) matrix whose rows sum to 1."""
    weights = np.zeros((config.n_customers, config.n_categories))
    for row in weights:
        n_interests = rng.integers(1, config.max_interests + 1)
        interests = rng.choice(config.n_categories, size=n_interests, replace=False)
        row[interests] = rng.dirichlet(np.ones(n_interests))
    return weights


def _generate_events(
    config: SyntheticConfig,
    customer_latents: FloatArray,
    item_latents: FloatArray,
    popularity: FloatArray,
    rng: np.random.Generator,
) -> pl.DataFrame:
    rates = rng.gamma(
        _ACTIVITY_SHAPE,
        config.mean_transactions / _ACTIVITY_SHAPE,
        size=config.n_customers,
    )
    # One entry per transaction, grouped by customer.
    customer_ids = np.repeat(np.arange(config.n_customers), rng.poisson(rates))
    n_transactions = len(customer_ids)
    seconds = rng.integers(config.n_days * _SECONDS_PER_DAY, size=n_transactions)
    basket_sizes = 1 + rng.poisson(config.mean_basket_size - 1, size=n_transactions)
    basket_sizes = np.minimum(basket_sizes, config.n_items)

    # Number transactions chronologically so that IDs do not reveal the grouping.
    transaction_ids = np.empty(n_transactions, dtype=np.int64)
    transaction_ids[np.argsort(seconds, kind="stable")] = np.arange(n_transactions)

    item_ids = np.empty(basket_sizes.sum(), dtype=np.int64)
    position = 0
    previous_customer = -1
    probabilities = popularity
    for customer_id, size in zip(customer_ids, basket_sizes, strict=True):
        if customer_id != previous_customer:
            affinity = item_latents @ customer_latents[customer_id]
            interest = popularity * np.exp(config.affinity_strength * affinity)
            interest /= interest.sum()
            probabilities = (1 - config.noise) * interest + config.noise * popularity
            previous_customer = customer_id
        item_ids[position : position + size] = rng.choice(
            config.n_items, size=size, replace=False, p=probabilities
        )
        position += size

    timestamps = np.datetime64(config.start, "us") + seconds.astype("timedelta64[s]")
    return pl.DataFrame(
        {
            "transaction_id": np.repeat(transaction_ids, basket_sizes),
            "customer_id": np.repeat(customer_ids, basket_sizes),
            "item_id": item_ids,
            "timestamp": np.repeat(timestamps, basket_sizes),
        }
    ).sort("transaction_id", "item_id")
