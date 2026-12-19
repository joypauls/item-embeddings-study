from datetime import datetime

import polars as pl
import pytest

from item_embeddings.corpus import (
    basket_corpus,
    filter_rare_items,
    history_corpus,
    split_by_customer,
)


@pytest.fixture
def events() -> pl.DataFrame:
    """Customer 1 has four transactions and customer 2 has two. Rows are out of order."""
    rows = [
        # transaction, customer, item, day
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
        schema=["transaction_id", "customer_id", "item_id", "timestamp"],
        orient="row",
    )


def test_basket_corpus_has_one_sequence_per_transaction(events: pl.DataFrame) -> None:
    assert basket_corpus(events) == [[10, 20], [10], [40], [30], [10], [20]]


def test_history_corpus_is_chronological_per_customer(events: pl.DataFrame) -> None:
    assert history_corpus(events) == [[10, 20, 40, 30, 10], [10, 20]]


def test_filter_rare_items(events: pl.DataFrame) -> None:
    assert set(filter_rare_items(events, 2)["item_id"]) == {10, 20}


def test_split_holds_out_latest_transactions(events: pl.DataFrame) -> None:
    split = split_by_customer(events, n_validation=1, n_test=1)
    # Customer 2 has too few transactions to hold any out.
    assert set(split.train["transaction_id"]) == {0, 1, 2, 5}
    assert set(split.validation["transaction_id"]) == {3}
    assert set(split.test["transaction_id"]) == {4}
    assert len(split.train) + len(split.validation) + len(split.test) == len(events)
