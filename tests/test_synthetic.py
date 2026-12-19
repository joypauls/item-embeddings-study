from dataclasses import replace
from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from item_embeddings.synthetic import SyntheticConfig, SyntheticDataset, generate

CONFIG = SyntheticConfig(n_customers=300, n_items=100, n_categories=10, seed=7)


@pytest.fixture(scope="module")
def dataset() -> SyntheticDataset:
    return generate(CONFIG)


def mean_affinity(dataset: SyntheticDataset) -> float:
    """Mean customer-item cosine similarity over all purchases."""
    customers = dataset.ground_truth.customers["latent"].to_numpy()
    items = dataset.ground_truth.items["latent"].to_numpy()
    bought_by = customers[dataset.events["customer_id"].to_numpy()]
    bought = items[dataset.events["item_id"].to_numpy()]
    return float((bought_by * bought).sum(axis=1).mean())


def top_decile_share(dataset: SyntheticDataset) -> float:
    """Share of purchases going to the 10 most purchased of the 100 items."""
    counts = dataset.events["item_id"].value_counts(sort=True)["count"]
    return counts.head(10).sum() / counts.sum()


def test_seed_determines_output(dataset: SyntheticDataset) -> None:
    same = generate(CONFIG)
    assert_frame_equal(dataset.events, same.events)
    assert_frame_equal(dataset.items, same.items)
    assert_frame_equal(dataset.ground_truth.customers, same.ground_truth.customers)
    assert_frame_equal(dataset.ground_truth.items, same.ground_truth.items)

    assert not dataset.events.equals(generate(replace(CONFIG, seed=8)).events)


def test_referential_integrity(dataset: SyntheticDataset) -> None:
    events, truth = dataset.events, dataset.ground_truth
    assert events["item_id"].is_in(dataset.items["item_id"].to_list()).all()
    assert events["customer_id"].is_in(truth.customers["customer_id"].to_list()).all()
    assert dataset.items["item_id"].to_list() == truth.items["item_id"].to_list()
    assert dataset.items["item_id"].is_unique().all()
    assert dataset.items["category_id"].n_unique() == CONFIG.n_categories

    # A transaction has one customer, one time, and no repeated items.
    per_transaction = events.group_by("transaction_id").agg(
        pl.col("customer_id", "timestamp").n_unique()
    )
    assert (per_transaction["customer_id"] == 1).all()
    assert (per_transaction["timestamp"] == 1).all()
    assert not events.select("transaction_id", "item_id").is_duplicated().any()


def test_training_inputs_exclude_ground_truth(dataset: SyntheticDataset) -> None:
    assert dataset.events.columns == ["transaction_id", "customer_id", "item_id", "timestamp"]
    assert dataset.items.columns == ["item_id", "category_id"]


def test_transactions_are_sparse_and_within_period(dataset: SyntheticDataset) -> None:
    events = dataset.events
    n_transactions = events["transaction_id"].n_unique()
    assert n_transactions / CONFIG.n_customers == pytest.approx(CONFIG.mean_transactions, rel=0.25)
    assert len(events) / n_transactions == pytest.approx(CONFIG.mean_basket_size, rel=0.1)
    assert events["customer_id"].n_unique() < CONFIG.n_customers
    assert (
        events["timestamp"]
        .is_between(CONFIG.start, CONFIG.start + timedelta(days=CONFIG.n_days), closed="left")
        .all()
    )


def test_items_in_same_category_are_more_similar(dataset: SyntheticDataset) -> None:
    latents = dataset.ground_truth.items["latent"].to_numpy()
    categories = dataset.items["category_id"].to_numpy()
    similarity = latents @ latents.T
    same_category = categories[:, None] == categories[None, :]
    off_diagonal = ~np.eye(len(latents), dtype=bool)
    within = similarity[same_category & off_diagonal].mean()
    assert within > similarity[~same_category].mean() + 0.3


def test_interests_drive_purchases_and_noise_weakens_them(dataset: SyntheticDataset) -> None:
    all_noise = generate(replace(CONFIG, noise=1.0))
    assert mean_affinity(dataset) > mean_affinity(all_noise) + 0.2


def test_popularity_skew_concentrates_purchases() -> None:
    flat = generate(replace(CONFIG, popularity_skew=0.0))
    skewed = generate(replace(CONFIG, popularity_skew=1.5))
    assert top_decile_share(skewed) > top_decile_share(flat) + 0.2


def test_no_transactions_gives_empty_events(dataset: SyntheticDataset) -> None:
    empty = generate(replace(CONFIG, mean_transactions=0.0)).events
    assert empty.is_empty()
    assert empty.schema == dataset.events.schema


def test_invalid_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="noise"):
        SyntheticConfig(noise=1.5)
