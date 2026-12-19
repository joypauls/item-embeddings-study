from datetime import datetime

import polars as pl
import pytest

from item_embeddings.data import Dataset, filter_rare_items, item_sequences, split_by_user


@pytest.fixture
def events() -> pl.DataFrame:
    """User 1 has four baskets and user 2 has two. Rows are out of order."""
    rows = [
        # basket, user, item, day
        (3, 1, 30, 4),
        (0, 1, 20, 1),
        (0, 1, 10, 1),
        (1, 2, 10, 2),
        (4, 1, 10, 5),
        (2, 1, 40, 3),
        (5, 2, 20, 6),
    ]
    return pl.DataFrame(
        [(t, c, i, datetime(2024, 1, day)) for t, c, i, day in rows],
        schema=["basket_id", "user_id", "item_id", "timestamp"],
        orient="row",
    )


def test_baskets_has_one_sequence_per_basket(events: pl.DataFrame) -> None:
    assert item_sequences(events, "baskets") == [[10, 20], [10], [40], [30], [10], [20]]


def test_histories_are_chronological_per_user(events: pl.DataFrame) -> None:
    assert item_sequences(events, "histories") == [[10, 20, 40, 30, 10], [10, 20]]


def test_filter_rare_items(events: pl.DataFrame) -> None:
    assert set(filter_rare_items(events, 2)["item_id"]) == {10, 20}


def test_split_holds_out_latest_baskets(events: pl.DataFrame) -> None:
    split = split_by_user(events, n_validation=1, n_test=1)
    # User 2 has too few baskets to hold any out.
    assert set(split.train["basket_id"]) == {0, 1, 2, 5}
    assert set(split.validation["basket_id"]) == {3}
    assert set(split.test["basket_id"]) == {4}
    assert len(split.train) + len(split.validation) + len(split.test) == len(events)


def test_dataset_rejects_baskets_shared_by_users(events: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="shared by several users"):
        Dataset(events.with_columns(basket_id=pl.lit(0)))


def test_data_without_baskets(events: pl.DataFrame) -> None:
    events = Dataset(events.drop("basket_id")).events
    assert item_sequences(events, "histories") == [[10, 20, 40, 30, 10], [10, 20]]
    with pytest.raises(ValueError, match="histories"):
        item_sequences(events, "baskets")

    # User 1's last two events are held out one by one. User 2 has too few.
    split = split_by_user(events, n_validation=1, n_test=1)
    assert split.test.select("user_id", "item_id").rows() == [(1, 10)]
    assert split.validation.select("user_id", "item_id").rows() == [(1, 30)]
    assert split.train.columns == events.columns
    assert len(split.train) == 5
