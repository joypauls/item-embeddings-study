"""The data format every model and study uses, and how to prepare it for training.

To use your own data, rename your columns to match `Dataset`. IDs can be any type that
Polars can sort, such as integers or strings.
"""

from dataclasses import dataclass
from typing import Literal

import polars as pl

REQUIRED_COLUMNS = ("user_id", "item_id", "timestamp")

type Sequences = list[list]
"""Lists of item IDs."""


@dataclass(frozen=True)
class GroundTruth:
    """True latent vectors, which only simulated data has. Never use these for training."""

    users: pl.DataFrame
    """user_id, latent (unit length)."""
    items: pl.DataFrame
    """item_id, latent (unit length)."""


@dataclass(frozen=True)
class Dataset:
    events: pl.DataFrame
    """One row per user-item interaction, with the columns:

    - user_id, item_id
    - timestamp: anything that sorts chronologically
    - basket_id (optional): groups items that occurred together, such as an order,
      session, or playlist. Must be unique across users.
    """
    items: pl.DataFrame | None = None
    """Optional. item_id, category. Any label that related items share. Only used to
    evaluate embeddings, never to train them."""
    ground_truth: GroundTruth | None = None
    """Optional. Only used for evaluation."""

    def __post_init__(self) -> None:
        """Catch the mistakes that would otherwise give wrong results silently."""
        has_baskets = "basket_id" in self.events.columns
        missing = set(REQUIRED_COLUMNS) - set(self.events.columns)
        if missing:
            raise ValueError(f"events is missing columns: {sorted(missing)}")
        used = [*REQUIRED_COLUMNS, "basket_id"] if has_baskets else REQUIRED_COLUMNS
        if sum(self.events.select(used).null_count().row(0)) > 0:
            raise ValueError(f"events has null values in one of {list(used)}")
        if has_baskets:
            users_per_basket = self.events.group_by("basket_id").agg(pl.col("user_id").n_unique())
            if (users_per_basket["user_id"] > 1).any():
                raise ValueError("some basket_ids are shared by several users; make them unique")
        if self.items is not None:
            if not {"item_id", "category"} <= set(self.items.columns):
                raise ValueError("items must have the columns item_id and category")
            if self.items["item_id"].is_duplicated().any():
                raise ValueError("items has duplicate item_ids")
            if self.items["category"].null_count() > 0:
                raise ValueError("items has null categories; fill them or leave items out")
            if not self.events.join(self.items, on="item_id", how="anti").is_empty():
                raise ValueError("some item_ids in events are missing from items")


@dataclass(frozen=True)
class EventSplit:
    train: pl.DataFrame
    validation: pl.DataFrame
    test: pl.DataFrame


def split_by_user(events: pl.DataFrame, *, n_validation: int = 1, n_test: int = 1) -> EventSplit:
    """Hold out each user's latest baskets, keeping baskets whole.

    Without a `basket_id` column, every event counts as its own basket.

    The last `n_test` baskets go to test and the `n_validation` before them to
    validation. Users with too few baskets to leave at least one for training are kept
    entirely in train. Baskets are ordered by their first event, then by ID.

    Cutoffs are per user, so one user's training data can be later in calendar time than
    another's test data.
    """
    if n_validation < 0 or n_test < 0:
        raise ValueError("n_validation and n_test must be non-negative")
    n_held_out = n_validation + n_test
    if "basket_id" not in events.columns:
        split = split_by_user(
            events.with_row_index("basket_id"), n_validation=n_validation, n_test=n_test
        )
        return EventSplit(
            train=split.train.drop("basket_id"),
            validation=split.validation.drop("basket_id"),
            test=split.test.drop("basket_id"),
        )

    # 0 is the user's latest basket.
    position_from_end = pl.int_range(pl.len()).reverse().over("user_id")
    has_enough = pl.len().over("user_id") > n_held_out
    baskets = (
        events.group_by("basket_id", "user_id")
        .agg(pl.col("timestamp").min())
        .sort("timestamp", "basket_id")
        .select(
            "basket_id",
            pl.when(~has_enough | (position_from_end >= n_held_out))
            .then(pl.lit("train"))
            .when(position_from_end >= n_test)
            .then(pl.lit("validation"))
            .otherwise(pl.lit("test"))
            .alias("split"),
        )
    )

    def select(name: str) -> pl.DataFrame:
        in_split = baskets.filter(pl.col("split") == name)
        return events.join(in_split, on="basket_id", how="semi", maintain_order="left")

    return EventSplit(train=select("train"), validation=select("validation"), test=select("test"))


def filter_rare_items(events: pl.DataFrame, min_item_count: int) -> pl.DataFrame:
    """Drop events for items that occur fewer than `min_item_count` times.

    Apply this to training events only. The items that remain are the vocabulary.
    """
    return events.filter(pl.len().over("item_id") >= min_item_count)


def item_sequences(events: pl.DataFrame, kind: Literal["baskets", "histories"]) -> Sequences:
    """Turn events into lists of item IDs for training.

    - "baskets": one list per basket, with repeated items listed once. Needs `basket_id`.
    - "histories": one list per user, oldest first, with repeated items kept.

    Events with the same timestamp have no real order and are listed by item ID.
    """
    has_baskets = "basket_id" in events.columns
    if kind == "baskets":
        if not has_baskets:
            raise ValueError('events has no basket_id; use sequences="histories" instead')
        group, order = "basket_id", ["timestamp", "basket_id", "item_id"]
    elif kind == "histories":
        group = "user_id"
        order = ["user_id", "timestamp", *(["basket_id"] if has_baskets else []), "item_id"]
    else:
        raise ValueError("kind must be 'baskets' or 'histories'")

    ordered = events.sort(order)
    if kind == "baskets":
        ordered = ordered.unique(["basket_id", "item_id"], keep="first", maintain_order=True)
    return ordered.group_by(group, maintain_order=True).agg("item_id")["item_id"].to_list()
