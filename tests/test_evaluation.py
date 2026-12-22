import math

import numpy as np
import polars as pl

from item_embeddings import evaluation as ev
from item_embeddings.data import split_by_user
from item_embeddings.synthetic import SyntheticConfig, generate


def test_neighbor_metrics() -> None:
    angles = np.radians([0, 10, 90, 105])
    vectors = np.column_stack([np.cos(angles), np.sin(angles)])
    neighbors = ev.top_neighbors(vectors, k=1)
    assert neighbors.tolist() == [[1], [0], [3], [2]]
    assert ev.category_precision(neighbors, np.array([0, 0, 1, 2])) == 0.5

    assert ev.neighbor_overlap(np.array([[1, 2], [0, 2]]), np.array([[2, 1], [0, 3]])) == 0.75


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


def test_ease_learns_which_items_go_together() -> None:
    # Items "a" and "b" always occur together, and "c" occurs alone.
    events = pl.DataFrame(
        {"user_id": [1, 1, 2, 2, 3], "item_id": ["a", "b", "a", "b", "c"]},
    )
    weights = ev.ease_weights(events, pl.Series(["a", "b", "c"]), regularization=1.0)
    # Ridge regression of b on a: 2 co-occurrences / (2 occurrences + 1).
    np.testing.assert_allclose(weights, [[0, 2 / 3, 0], [2 / 3, 0, 0], [0, 0, 0]], atol=1e-12)


def test_held_out_events_do_not_leak_into_training_inputs() -> None:
    events = generate(SyntheticConfig(n_users=200, n_items=50, n_categories=5)).events
    split = split_by_user(events)

    # Each user's training events all come before their held-out ones.
    last_train = split.train.group_by("user_id").agg(pl.col("timestamp").max().alias("last"))
    held_out = pl.concat([split.validation, split.test]).join(last_train, on="user_id")
    assert len(held_out) == len(split.validation) + len(split.test)
    assert (held_out["timestamp"] >= held_out["last"]).all()

    # Rewriting every held-out item changes nothing the models or baselines can see.
    is_held_out = pl.col("basket_id").is_in(held_out["basket_id"].unique().to_list())
    altered = split_by_user(
        events.with_columns(
            pl.when(is_held_out).then(49 - pl.col("item_id")).otherwise("item_id").alias("item_id")
        )
    )
    assert altered.train.equals(split.train)
    original_data = ev.retrieval_data(split.train, split.test)
    altered_data = ev.retrieval_data(altered.train, altered.test)
    assert original_data.item_ids.equals(altered_data.item_ids)
    np.testing.assert_array_equal(original_data.popularity, altered_data.popularity)
    np.testing.assert_array_equal(original_data.train_counts, altered_data.train_counts)
    assert not np.array_equal(original_data.held_out, altered_data.held_out)


def test_co_bought_precision() -> None:
    item_ids = pl.Series("item_id", ["a", "b", "c", "d"])
    baskets = pl.DataFrame({"basket_id": [1, 1, 2, 2], "item_id": ["a", "b", "c", "x"]})
    # a and b were bought together; c only with an unknown item, d never.
    neighbors = np.array([[1], [2], [0], [0]])
    assert ev.co_bought_precision(neighbors, item_ids, baskets) == 0.5
    # a and b were bought together but share a category, so they are not complements.
    categories = np.array(["x", "x", "y", "y"])
    assert ev.co_bought_precision(neighbors, item_ids, baskets, categories) == 0.0


def test_cart_hits() -> None:
    item_ids = pl.Series("item_id", ["a", "b", "c", "d"])
    # Basket 2 has one known item, so it cannot be a cart.
    baskets = pl.DataFrame({"basket_id": [1, 1, 1, 2, 2], "item_id": ["a", "b", "c", "d", "x"]})
    categories = np.array(["x", "x", "y", "y"])
    carts = ev.held_out_carts(baskets, item_ids, categories)
    assert len(carts.hidden) == 1
    hidden = carts.hidden[0]
    assert sorted([*carts.items.indices, hidden]) == [0, 1, 2]
    assert carts.new_category[0] == (hidden == 2)

    # Scores that rank the hidden item last of the items not in the cart.
    def score(rows: slice) -> np.ndarray:
        scores = np.ones((1, 4))
        scores[0, hidden] = 0
        return scores

    # Items in the cart never count, so with k = 1 the top item is d, and with k = 2 the
    # hidden item is found.
    assert ev.cart_hits(carts, score, k=1)["cart hits"] == 0.0
    assert ev.cart_hits(carts, score, k=2)["cart hits"] == 1.0
