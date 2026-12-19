from dataclasses import replace

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from item_embeddings.corpus import split_by_customer
from item_embeddings.embeddings import nearest_neighbors
from item_embeddings.item2vec import Item2VecConfig, train_gensim
from item_embeddings.synthetic import SyntheticConfig, generate

CONFIG = Item2VecConfig(embedding_dim=8, min_item_count=10, epochs=2, seed=1)


@pytest.fixture(scope="module")
def train_events() -> pl.DataFrame:
    data = generate(SyntheticConfig(n_customers=300, n_items=100, n_categories=10))
    return split_by_customer(data.events).train


@pytest.mark.parametrize(
    "config", [CONFIG, replace(CONFIG, corpus="histories", window=3)], ids=["baskets", "histories"]
)
def test_embeddings_cover_vocabulary_and_are_reproducible(
    train_events: pl.DataFrame, config: Item2VecConfig
) -> None:
    embeddings = train_gensim(train_events, config)
    counts = train_events["item_id"].value_counts()
    expected = counts.filter(pl.col("count") >= config.min_item_count)["item_id"].sort()

    assert 0 < len(expected) < len(counts)
    assert embeddings["item_id"].to_list() == expected.to_list()
    assert embeddings.schema == {"item_id": pl.Int64, "embedding": pl.Array(pl.Float32, 8)}
    assert_frame_equal(embeddings, train_gensim(train_events, config), check_exact=True)


def test_nearest_neighbors() -> None:
    embeddings = pl.DataFrame(
        {"item_id": [1, 2, 3], "embedding": [[1.0, 0.0], [0.0, 1.0], [5.0, 1.0]]},
        schema={"item_id": pl.Int64, "embedding": pl.Array(pl.Float32, 2)},
    )
    assert nearest_neighbors(embeddings, 1, k=2)["item_id"].to_list() == [3, 2]
