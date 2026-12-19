"""Turn interaction events into training corpora.

All functions take an events frame with the columns `transaction_id`, `customer_id`,
`item_id`, and `timestamp`, as produced by `item_embeddings.synthetic`.
"""

from dataclasses import dataclass

import polars as pl

type Corpus = list[list[int]]
"""Sequences of item IDs."""


@dataclass(frozen=True)
class EventSplit:
    train: pl.DataFrame
    validation: pl.DataFrame
    test: pl.DataFrame


def split_by_customer(
    events: pl.DataFrame, *, n_validation: int = 1, n_test: int = 1
) -> EventSplit:
    """Hold out each customer's latest transactions, keeping baskets whole.

    The last `n_test` transactions go to test and the `n_validation` before them to
    validation. Customers with too few transactions to leave at least one for training
    are kept entirely in train. Timestamp ties are broken by transaction ID.

    Cutoffs are per customer, so one customer's training data can be later in calendar
    time than another's test data.
    """
    if n_validation < 0 or n_test < 0:
        raise ValueError("n_validation and n_test must be non-negative")
    n_held_out = n_validation + n_test

    # 0 is the customer's latest transaction.
    position_from_end = pl.int_range(pl.len()).reverse().over("customer_id")
    has_enough = pl.len().over("customer_id") > n_held_out
    transactions = (
        events.select("transaction_id", "customer_id", "timestamp")
        .unique()
        .sort("timestamp", "transaction_id")
        .select(
            "transaction_id",
            pl.when(~has_enough | (position_from_end >= n_held_out))
            .then(pl.lit("train"))
            .when(position_from_end >= n_test)
            .then(pl.lit("validation"))
            .otherwise(pl.lit("test"))
            .alias("split"),
        )
    )

    def select(name: str) -> pl.DataFrame:
        in_split = transactions.filter(pl.col("split") == name)
        return events.join(in_split, on="transaction_id", how="semi", maintain_order="left")

    return EventSplit(train=select("train"), validation=select("validation"), test=select("test"))


def filter_rare_items(events: pl.DataFrame, min_item_count: int) -> pl.DataFrame:
    """Drop events for items that occur fewer than `min_item_count` times."""
    return events.filter(pl.len().over("item_id") >= min_item_count)


def basket_corpus(events: pl.DataFrame) -> Corpus:
    """One sequence per transaction, in chronological order.

    Baskets are unordered. Items are listed by ID only to make the output deterministic.
    """
    return (
        events.sort("timestamp", "transaction_id", "item_id")
        .group_by("transaction_id", maintain_order=True)
        .agg("item_id")["item_id"]
        .to_list()
    )


def history_corpus(events: pl.DataFrame) -> Corpus:
    """One sequence per customer, in customer ID order, with purchases oldest first.

    Items bought in the same transaction have no real order and are listed by ID.
    """
    return (
        events.sort("customer_id", "timestamp", "transaction_id", "item_id")
        .group_by("customer_id", maintain_order=True)
        .agg("item_id")["item_id"]
        .to_list()
    )
