import math

import numpy as np
import polars as pl
import pytest

from item_embeddings import evaluation as ev
from item_embeddings.corpus import split_by_customer
from item_embeddings.synthetic import SyntheticConfig, generate


def test_neighbor_metrics() -> None:
    angles = np.radians([0, 10, 90, 105])
    vectors = np.column_stack([np.cos(angles), np.sin(angles)])
    neighbors = ev.top_neighbors(vectors, k=1)
    assert neighbors.tolist() == [[1], [0], [3], [2]]
    assert ev.category_precision(neighbors, np.array([0, 0, 1, 2])) == 0.5

    assert ev.neighbor_overlap(np.array([[1, 2], [0, 2]]), np.array([[2, 1], [0, 3]])) == 0.75


def test_similarity_correlation_ignores_rotation() -> None:
    # Two models can agree perfectly on similarities with entirely different coordinates.
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(20, 4))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    rotation, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    assert ev.similarity_correlation(vectors, vectors @ rotation) == pytest.approx(1)


def test_affinity_correlation_averages_customers_over_their_candidates() -> None:
    scores = np.array([[1.0, 2, 3, 0], [1, 2, 3, 0], [1, 2, 3, 0]])
    truth = np.array([[1.0, 2, 3, 9], [3, 2, 1, 9], [1, 2, 3, 9]])
    candidates = np.array([[True, True, True, False]] * 2 + [[True, False, False, False]])
    # Perfect for the first, reversed for the second, and the third has too few.
    assert ev.affinity_correlation(scores, truth, candidates) == pytest.approx(0)


def test_recall_and_ndcg() -> None:
    scores = np.array([[4.0, 3, 2, 1], [4, 3, 2, 1], [4, 3, 2, 1]])
    relevant = np.array(
        [
            [False, True, False, True],  # Item 1 is ranked second, item 3 misses the cutoff.
            [True, True, False, False],  # Item 0 is not a candidate, so item 1 is first.
            [False, False, False, False],  # Nothing relevant, so not evaluated.
        ]
    )
    candidates = np.ones((3, 4), dtype=bool)
    candidates[1, 0] = False
    recall, ndcg = ev.recall_and_ndcg(scores, relevant, candidates, k=2)
    assert recall.tolist() == [0.5, 1.0]
    first_expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    np.testing.assert_allclose(ndcg, [first_expected, 1.0])


def test_scores() -> None:
    counts = np.array([[2, 1, 0, 0], [0, 3, 1, 0], [0, 0, 1, 0]])
    vectors = np.array([[1.0, 0], [0, 1], [0.6, 0.8], [-1, 0]])
    # The first customer's mean vector is (2/3, 1/3).
    np.testing.assert_allclose(
        ev.embedding_scores(counts, vectors)[0], [2 / 3, 1 / 3, 2 / 3, -2 / 3]
    )
    assert ev.popularity_scores(counts)[2].tolist() == [2, 4, 2, 0]
    # Own purchases come first, then the rest by popularity.
    assert np.argsort(-ev.frequency_scores(counts)[2], kind="stable").tolist() == [2, 1, 0, 3]


def test_held_out_purchases_do_not_leak_into_training_inputs() -> None:
    events = generate(SyntheticConfig(n_customers=200, n_items=50, n_categories=5)).events
    split = split_by_customer(events)

    # Each customer's training purchases all come before their held-out ones.
    last_train = split.train.group_by("customer_id").agg(pl.col("timestamp").max().alias("last"))
    held_out = pl.concat([split.validation, split.test]).join(last_train, on="customer_id")
    assert len(held_out) == len(split.validation) + len(split.test)
    assert (held_out["timestamp"] >= held_out["last"]).all()

    # Rewriting every held-out purchase changes nothing the models or baselines can see.
    is_held_out = pl.col("transaction_id").is_in(held_out["transaction_id"].unique().to_list())
    altered = split_by_customer(
        events.with_columns(
            pl.when(is_held_out).then(49 - pl.col("item_id")).otherwise("item_id").alias("item_id")
        )
    )
    assert altered.train.equals(split.train)
    original_data = ev.retrieval_data(split.train, split.test, min_item_count=5)
    altered_data = ev.retrieval_data(altered.train, altered.test, min_item_count=5)
    np.testing.assert_array_equal(original_data.item_ids, altered_data.item_ids)
    np.testing.assert_array_equal(original_data.train_counts, altered_data.train_counts)
    assert not np.array_equal(original_data.held_out, altered_data.held_out)
