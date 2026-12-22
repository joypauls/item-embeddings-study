from dataclasses import replace

import pytest
from polars.testing import assert_frame_equal

from item_embeddings.data import Dataset
from item_embeddings.synthetic import SyntheticConfig, generate

CONFIG = SyntheticConfig(n_users=300, n_items=100, n_categories=10, seed=7)


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return generate(CONFIG)


def test_seed_determines_output(dataset: Dataset) -> None:
    same = generate(CONFIG)
    assert_frame_equal(dataset.events, same.events)
    assert_frame_equal(dataset.items, same.items)
    assert_frame_equal(dataset.ground_truth.users, same.ground_truth.users)
    assert_frame_equal(dataset.ground_truth.items, same.ground_truth.items)

    assert not dataset.events.equals(generate(replace(CONFIG, seed=8)).events)


def test_training_inputs_exclude_ground_truth(dataset: Dataset) -> None:
    assert dataset.events.columns == ["basket_id", "user_id", "item_id", "timestamp"]
    assert dataset.items.columns == ["item_id", "category"]
