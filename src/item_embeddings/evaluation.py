"""Metrics and simple baselines for evaluating item embeddings.

Customer-level functions work on (customers, items) matrices whose rows and columns
follow `RetrievalData`. Scoring functions take only training purchase counts, so they
have no access to held-out purchases.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from item_embeddings.corpus import filter_rare_items


@dataclass(frozen=True)
class RetrievalData:
    """Purchases as (customers, items) matrices."""

    customer_ids: np.ndarray
    """Customers with at least one training purchase of a vocabulary item, sorted."""
    item_ids: np.ndarray
    """The vocabulary, sorted. These are the retrieval candidates for every method."""
    train_counts: np.ndarray
    """How often each customer bought each item in training."""
    held_out: np.ndarray
    """Whether each customer bought each item in the held-out period."""

    @property
    def seen(self) -> np.ndarray:
        """Whether each customer bought each item in training."""
        return self.train_counts > 0


def retrieval_data(
    train_events: pl.DataFrame, held_out_events: pl.DataFrame, min_item_count: int
) -> RetrievalData:
    """Index purchases. Customers and items are determined by `train_events` alone.

    Held-out purchases of items outside the vocabulary are dropped.
    """
    train = filter_rare_items(train_events, min_item_count)
    customer_ids = train["customer_id"].unique().sort().to_numpy()
    item_ids = train["item_id"].unique().sort().to_numpy()

    def count(events: pl.DataFrame) -> np.ndarray:
        known = events.filter(
            pl.col("customer_id").is_in(customer_ids.tolist()),
            pl.col("item_id").is_in(item_ids.tolist()),
        )
        counts = np.zeros((len(customer_ids), len(item_ids)), dtype=np.int64)
        rows = np.searchsorted(customer_ids, known["customer_id"].to_numpy())
        columns = np.searchsorted(item_ids, known["item_id"].to_numpy())
        np.add.at(counts, (rows, columns), 1)
        return counts

    return RetrievalData(customer_ids, item_ids, count(train), count(held_out_events) > 0)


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


def category_precision(neighbors: np.ndarray, categories: np.ndarray) -> float:
    """Share of neighbors in the same category as their item."""
    return float((categories[neighbors] == categories[:, None]).mean())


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


# Customer representations


def embedding_scores(train_counts: np.ndarray, item_vectors: np.ndarray) -> np.ndarray:
    """Score items by dot product with the customer's mean purchased item vector.

    `item_vectors` must have unit length. Repeat purchases count each time.
    """
    customer_vectors = train_counts @ item_vectors / train_counts.sum(axis=1, keepdims=True)
    return customer_vectors @ item_vectors.T


def popularity_scores(train_counts: np.ndarray) -> np.ndarray:
    """Score items by total training purchases, the same for every customer."""
    return np.broadcast_to(train_counts.sum(axis=0).astype(np.float64), train_counts.shape)


def frequency_scores(train_counts: np.ndarray) -> np.ndarray:
    """Score items by the customer's own training purchases, breaking ties by popularity.

    For items the customer has not bought, this ranks exactly as popularity does.
    """
    popularity = popularity_scores(train_counts)
    return train_counts + popularity / (popularity.max() + 1)


def affinity_correlation(
    scores: np.ndarray, true_affinity: np.ndarray, candidates: np.ndarray
) -> float:
    """Mean over customers of the Spearman correlation between scores and true affinity.

    Each customer is evaluated on their own candidates. Those with fewer than three are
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
    """Return Recall@k and NDCG@k for each customer with a relevant candidate.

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
