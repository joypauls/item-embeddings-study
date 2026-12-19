from dataclasses import replace
from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from item_embeddings.data import Dataset
from item_embeddings.synthetic import SyntheticConfig, generate

CONFIG = SyntheticConfig(n_users=300, n_items=100, n_categories=10, seed=7)


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return generate(CONFIG)


def mean_affinity(dataset: Dataset) -> float:
    """Mean user-item cosine similarity over all events."""
    users = dataset.ground_truth.users["latent"].to_numpy()
    items = dataset.ground_truth.items["latent"].to_numpy()
    bought_by = users[dataset.events["user_id"].to_numpy()]
    bought = items[dataset.events["item_id"].to_numpy()]
    return float((bought_by * bought).sum(axis=1).mean())


def top_decile_share(dataset: Dataset) -> float:
    """Share of events going to the 10 most frequent of the 100 items."""
    counts = dataset.events["item_id"].value_counts(sort=True)["count"]
    return counts.head(10).sum() / counts.sum()


def test_seed_determines_output(dataset: Dataset) -> None:
    same = generate(CONFIG)
    assert_frame_equal(dataset.events, same.events)
    assert_frame_equal(dataset.items, same.items)
    assert_frame_equal(dataset.ground_truth.users, same.ground_truth.users)
    assert_frame_equal(dataset.ground_truth.items, same.ground_truth.items)

    assert not dataset.events.equals(generate(replace(CONFIG, seed=8)).events)


def test_referential_integrity(dataset: Dataset) -> None:
    events, truth = dataset.events, dataset.ground_truth
    assert events["item_id"].is_in(dataset.items["item_id"].to_list()).all()
    assert events["user_id"].is_in(truth.users["user_id"].to_list()).all()
    assert dataset.items["item_id"].to_list() == truth.items["item_id"].to_list()
    assert dataset.items["item_id"].is_unique().all()
    assert dataset.items["category"].n_unique() == CONFIG.n_categories

    # A basket has one user, one time, and no repeated items.
    per_basket = events.group_by("basket_id").agg(pl.col("user_id", "timestamp").n_unique())
    assert (per_basket["user_id"] == 1).all()
    assert (per_basket["timestamp"] == 1).all()
    assert not events.select("basket_id", "item_id").is_duplicated().any()


def test_training_inputs_exclude_ground_truth(dataset: Dataset) -> None:
    assert dataset.events.columns == ["basket_id", "user_id", "item_id", "timestamp"]
    assert dataset.items.columns == ["item_id", "category"]


def test_baskets_are_sparse_and_within_period(dataset: Dataset) -> None:
    events = dataset.events
    n_baskets = events["basket_id"].n_unique()
    assert n_baskets / CONFIG.n_users == pytest.approx(CONFIG.mean_baskets, rel=0.25)
    assert len(events) / n_baskets == pytest.approx(CONFIG.mean_basket_size, rel=0.1)
    assert events["user_id"].n_unique() < CONFIG.n_users
    assert (
        events["timestamp"]
        .is_between(CONFIG.start, CONFIG.start + timedelta(days=CONFIG.n_days), closed="left")
        .all()
    )


def test_items_in_same_category_are_more_similar(dataset: Dataset) -> None:
    latents = dataset.ground_truth.items["latent"].to_numpy()
    categories = dataset.items["category"].to_numpy()
    similarity = latents @ latents.T
    same_category = categories[:, None] == categories[None, :]
    off_diagonal = ~np.eye(len(latents), dtype=bool)
    within = similarity[same_category & off_diagonal].mean()
    assert within > similarity[~same_category].mean() + 0.3


def test_interests_drive_events_and_noise_weakens_them(dataset: Dataset) -> None:
    all_noise = generate(replace(CONFIG, noise=1.0))
    assert mean_affinity(dataset) > mean_affinity(all_noise) + 0.2


def test_popularity_skew_concentrates_events() -> None:
    flat = generate(replace(CONFIG, popularity_skew=0.0))
    skewed = generate(replace(CONFIG, popularity_skew=1.5))
    assert top_decile_share(skewed) > top_decile_share(flat) + 0.2


def test_no_baskets_gives_empty_events(dataset: Dataset) -> None:
    empty = generate(replace(CONFIG, mean_baskets=0.0)).events
    assert empty.is_empty()
    assert empty.schema == dataset.events.schema


def test_invalid_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="noise"):
        SyntheticConfig(noise=1.5)
