"""Metrics and simple baselines for evaluating item embeddings.

User-level functions work on (users, items) matrices whose rows and columns follow
`RetrievalData`. Scoring functions take only training counts, so they have no access to
held-out interactions.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_array


@dataclass(frozen=True)
class RetrievalData:
    """Interactions as dense (users, items) matrices."""

    user_ids: pl.Series
    """Evaluated users: those with both training and held-out interactions, sorted."""
    item_ids: pl.Series
    """The vocabulary, sorted. These are the retrieval candidates for every method."""
    popularity: np.ndarray
    """Training interactions per item, over all users rather than only evaluated ones."""
    train_counts: np.ndarray
    """How often each user interacted with each item in training."""
    held_out: np.ndarray
    """Whether each user interacted with each item in the held-out baskets."""

    @property
    def seen(self) -> np.ndarray:
        """Whether each user interacted with each item in training."""
        return self.train_counts > 0


def retrieval_data(
    train_events: pl.DataFrame, held_out_events: pl.DataFrame, max_users: int | None = None
) -> RetrievalData:
    """Index interactions by user and item.

    The vocabulary is the items in `train_events`, so filter rare items first. Held-out
    interactions with other items are dropped. If more than `max_users` users qualify, a
    fixed random sample of them is evaluated.
    """
    popularity = train_events.group_by("item_id").len().sort("item_id")
    item_ids = popularity["item_id"]
    known = held_out_events.join(popularity, on="item_id", how="semi")
    user_ids = (
        known.join(train_events, on="user_id", how="semi").select("user_id").unique().to_series()
    ).sort()
    if max_users is not None and len(user_ids) > max_users:
        user_ids = user_ids.sample(max_users, seed=0).sort()

    users = pl.DataFrame({"user_id": user_ids}).with_row_index("row")
    items = pl.DataFrame({"item_id": item_ids}).with_row_index("column")

    def count(events: pl.DataFrame) -> np.ndarray:
        cells = events.join(users, on="user_id").join(items, on="item_id")
        counts = np.zeros((len(users), len(items)), dtype=np.int64)
        np.add.at(counts, (cells["row"].to_numpy(), cells["column"].to_numpy()), 1)
        return counts

    return RetrievalData(
        user_ids, item_ids, popularity["len"].to_numpy(), count(train_events), count(known) > 0
    )


# Item representations


def top_neighbors(item_vectors: np.ndarray, k: int) -> np.ndarray:
    """Return the row indices of each item's `k` nearest others, shape (items, k).

    `item_vectors` must have unit length.
    """
    if not 0 < k < len(item_vectors):
        raise ValueError("k must be between 1 and the number of items minus 1")
    similarity = item_vectors @ item_vectors.T
    np.fill_diagonal(similarity, -np.inf)
    return np.argsort(-similarity, axis=1, kind="stable")[:, :k]


def context_neighbors(item_vectors: np.ndarray, context_vectors: np.ndarray, k: int) -> np.ndarray:
    """Like `top_neighbors`, but ranks other items by their context vector's similarity to
    each item's vector. Both must have unit length."""
    similarity = item_vectors @ context_vectors.T
    np.fill_diagonal(similarity, -np.inf)
    return np.argsort(-similarity, axis=1, kind="stable")[:, :k]


def category_precision(neighbors: np.ndarray, categories: np.ndarray) -> float:
    """Share of neighbors in the same category as their item."""
    return float((categories[neighbors] == categories[:, None]).mean())


def co_bought_precision(
    neighbors: np.ndarray,
    item_ids: pl.Series,
    baskets: pl.DataFrame,
    categories: np.ndarray | None = None,
    min_lift: float = 0.0,
) -> float:
    """Share of neighbors bought in the same basket as their item, in `baskets`.

    `baskets` has item_id and basket_id, typically the held-out ones. Only items bought
    with at least one other known item count, since the rest cannot score. With
    `categories`, a neighbor only counts if it is also in a different category than the
    item: bought together but not alike, which is what complements look like.

    With `min_lift`, a pair only counts if it is bought together at least that many times
    more often than the two items' popularity alone predicts. Without it, best sellers that
    land in most baskets score well as everyone's neighbors.
    """
    index = pl.DataFrame({"item_id": item_ids, "row": np.arange(len(item_ids))})
    known = baskets.join(index, on="item_id").unique(["basket_id", "row"])
    basket_codes = known["basket_id"].rank("dense").to_numpy() - 1
    membership = csr_array(
        (np.ones(len(known)), (basket_codes, known["row"].to_numpy())),
        shape=(int(basket_codes.max()) + 1 if len(known) else 0, len(item_ids)),
    )
    together = (membership.T @ membership).tolil()
    together.setdiag(0)
    together = together.tocsr()
    together.eliminate_zeros()
    has_partner = np.diff(together.indptr) > 0
    rows = np.repeat(np.arange(len(item_ids)), neighbors.shape[1])
    counts = np.asarray(together[rows, neighbors.ravel()]).reshape(neighbors.shape)
    hits = counts > 0
    if min_lift > 0:
        n_baskets = membership.shape[0]
        per_item = np.asarray(membership.sum(axis=0)).ravel()
        expected = per_item[:, None] * per_item[neighbors] / n_baskets
        hits &= counts >= min_lift * expected
    if categories is not None:
        hits &= categories[neighbors] != categories[:, None]
    return float(hits[has_partner].mean())


def neighbor_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Mean share of each item's neighbors that two models have in common."""
    k = a.shape[1]
    return float(np.mean([len(np.intersect1d(x, y)) / k for x, y in zip(a, b, strict=True)]))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pl.select(pl.corr(pl.Series(a), pl.Series(b), method="spearman")).item()


def similarity_correlation(item_vectors: np.ndarray, true_vectors: np.ndarray) -> float:
    """Spearman correlation of cosine similarities over all distinct pairs of items.

    Both inputs must have unit length.
    """
    pairs = np.triu_indices(len(item_vectors), k=1)
    return spearman((item_vectors @ item_vectors.T)[pairs], (true_vectors @ true_vectors.T)[pairs])


# Structure of the embedding space


def effective_dimensions(item_vectors: np.ndarray) -> float:
    """How many dimensions the vectors really use: the participation ratio of the variance.

    It equals the number of dimensions when variance is spread evenly, and 1 when it is all
    in one direction.
    """
    variances = np.linalg.eigvalsh(np.cov(item_vectors, rowvar=False))
    return float(variances.sum() ** 2 / (variances**2).sum())


def mean_cosine(item_vectors: np.ndarray) -> float:
    """Mean cosine similarity between distinct items. High values mean a crowded space.

    `item_vectors` must have unit length.
    """
    n = len(item_vectors)
    total = item_vectors.sum(axis=0)
    # The sum over all pairs is |sum|^2. Remove each item's similarity with itself.
    return float((total @ total - n) / (n * (n - 1)))


def hub_share(neighbors: np.ndarray, top_share: float = 0.01) -> float:
    """Share of all nearest-neighbor slots taken by the most frequent 1% of items.

    Without hubs this is about `top_share`. Much higher means a few items are everyone's
    neighbors.
    """
    occurrences = np.sort(np.bincount(neighbors.ravel(), minlength=len(neighbors)))[::-1]
    n_top = max(1, round(top_share * len(occurrences)))
    return float(occurrences[:n_top].sum() / occurrences.sum())


def popularity_groups(popularity: np.ndarray) -> np.ndarray:
    """Label items 0 (most popular third), 1 (middle third), or 2 (least popular third)."""
    ranks = np.empty(len(popularity), dtype=np.int64)
    ranks[np.argsort(-popularity, kind="stable")] = np.arange(len(popularity))
    return ranks * 3 // len(popularity)


# Linear probes


def probe_split(n_items: int) -> np.ndarray:
    """A fixed random half of the items to fit probes on. The rest are for testing."""
    return np.random.default_rng(0).permutation(n_items) < n_items // 2


def _ridge(features: np.ndarray, targets: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Fit ridge regression on the `fit` rows and predict all rows."""
    features = np.column_stack([features, np.ones(len(features))])
    gram = features[fit].T @ features[fit] + np.eye(features.shape[1])
    return features @ np.linalg.solve(gram, features[fit].T @ targets[fit])


def category_probe(item_vectors: np.ndarray, categories: np.ndarray) -> float:
    """Accuracy of a linear classifier predicting category from vectors, on held-out items."""
    labels, codes = np.unique(categories, return_inverse=True)
    fit = probe_split(len(item_vectors))
    predicted = _ridge(item_vectors, np.eye(len(labels))[codes], fit).argmax(axis=1)
    return float((predicted[~fit] == codes[~fit]).mean())


def regression_probe(item_vectors: np.ndarray, targets: np.ndarray) -> float:
    """R² of a linear regression predicting `targets` from vectors, on held-out items.

    `targets` can have several columns, and R² is then pooled over them.
    """
    targets = targets.reshape(len(targets), -1)
    fit = probe_split(len(item_vectors))
    errors = targets[~fit] - _ridge(item_vectors, targets, fit)[~fit]
    spread = targets[~fit] - targets[~fit].mean(axis=0)
    return float(1 - (errors**2).sum() / (spread**2).sum())


# User representations


def embedding_scores(train_counts: np.ndarray, item_vectors: np.ndarray) -> np.ndarray:
    """Score items by dot product with the mean vector of the user's training items.

    `item_vectors` must have unit length. Repeat interactions count each time.
    """
    user_vectors = train_counts @ item_vectors / train_counts.sum(axis=1, keepdims=True)
    return user_vectors @ item_vectors.T


def frequency_scores(train_counts: np.ndarray, popularity: np.ndarray) -> np.ndarray:
    """Score items by the user's own training interactions, breaking ties by popularity.

    For items the user has not interacted with, this ranks exactly as popularity does.
    """
    return train_counts + popularity / (popularity.max() + 1)


def ease_weights(
    train_events: pl.DataFrame, item_ids: pl.Series, regularization: float
) -> np.ndarray:
    """Fit EASE (Steck, 2019), a linear recommender that is simple but hard to beat.

    Returns an (items, items) matrix where entry (i, j) is how much having item i predicts
    having item j. Score users with `seen @ weights`. It has no item embeddings. Memory
    grows with the square of the number of items, and time with its cube.
    """
    items = pl.DataFrame({"item_id": item_ids}).with_row_index("column")
    cells = (
        train_events.select("user_id", "item_id")
        .unique()
        .join(items, on="item_id")
        .select(pl.col("user_id").rank("dense").alias("row") - 1, "column")
    )
    users_by_items = csr_array(
        (np.ones(len(cells)), (cells["row"].to_numpy(), cells["column"].to_numpy())),
        shape=(cells["row"].max() + 1, len(items)),
    )
    # Ridge regression of each item on all others, solved for every item at once.
    co_occurrence = (users_by_items.T @ users_by_items).toarray()
    inverse = np.linalg.inv(co_occurrence + regularization * np.eye(len(items)))
    weights = -inverse / np.diag(inverse)
    np.fill_diagonal(weights, 0)
    return weights


def affinity_correlation(
    scores: np.ndarray, true_affinity: np.ndarray, candidates: np.ndarray
) -> float:
    """Mean over users of the Spearman correlation between scores and true affinity.

    Each user is evaluated on their own candidates. Those with fewer than three are
    skipped.
    """
    correlations = [
        spearman(scores[row, mask], true_affinity[row, mask])
        for row, mask in enumerate(candidates)
        if mask.sum() >= 3
    ]
    return float(np.mean(correlations))


def recall_and_ndcg(
    scores: np.ndarray, relevant: np.ndarray, candidates: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return Recall@k and NDCG@k for each user with a relevant candidate.

    Only candidates are ranked, and relevant items that are not candidates are ignored.
    Recall divides by the number of relevant candidates, even when that exceeds `k`.
    """
    relevant = relevant & candidates
    evaluated = relevant.any(axis=1)
    relevant = relevant[evaluated]
    ranked = np.where(candidates[evaluated], scores[evaluated], -np.inf)
    top = np.argsort(-ranked, axis=1, kind="stable")[:, :k]
    hits = np.take_along_axis(relevant, top, axis=1)

    n_relevant = relevant.sum(axis=1)
    discounts = 1 / np.log2(np.arange(2, hits.shape[1] + 2))
    ideal = np.cumsum(discounts)[np.minimum(n_relevant, hits.shape[1]) - 1]
    return hits.sum(axis=1) / n_relevant, hits @ discounts / ideal
