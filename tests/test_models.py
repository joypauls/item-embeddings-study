"""Checks that every model follows the interface. Add new models to `MODELS`."""

from dataclasses import replace

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from item_embeddings.data import filter_rare_items
from item_embeddings.embeddings import UserAndItemEmbeddings
from item_embeddings.models import EmbeddingModel
from item_embeddings.models.complement_two_tower import ComplementTwoTower
from item_embeddings.models.ials import IALS
from item_embeddings.models.item2vec import Item2Vec
from item_embeddings.models.item2vec_enhanced import EnhancedItem2Vec
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.models.lightgcn import LightGCN
from item_embeddings.models.pure_svd import PureSVD
from item_embeddings.models.recent_two_tower import RecentTwoTower
from item_embeddings.models.sasrec import SASRec
from item_embeddings.models.two_tower import TwoTower
from item_embeddings.synthetic import SyntheticConfig, generate

MODELS = [
    Item2Vec(embedding_dim=8, epochs=1, sequences="baskets"),
    Item2Vec(embedding_dim=8, epochs=1, sequences="histories", window=3),
    EnhancedItem2Vec(embedding_dim=8, epochs=1, sequences="baskets"),
    EnhancedItem2Vec(embedding_dim=8, epochs=1, sequences="histories"),
    TwoTower(embedding_dim=8, epochs=1),
    SASRec(embedding_dim=8, epochs=1, min_steps=5),
    RecentTwoTower(embedding_dim=8, epochs=1),
    LightGCN(embedding_dim=8, epochs=1),
    PureSVD(embedding_dim=8),
    ComplementTwoTower(embedding_dim=8, epochs=1),
    IALS(embedding_dim=8, iterations=2),
    GensimItem2Vec(embedding_dim=8, epochs=1, sequences="baskets"),
    GensimItem2Vec(embedding_dim=8, epochs=1, sequences="histories", window=3),
]


@pytest.fixture(scope="module")
def events() -> pl.DataFrame:
    """Events with string item IDs, since real IDs are often not integers."""
    data = generate(SyntheticConfig(n_users=200, n_items=50, n_categories=5))
    return filter_rare_items(data.events, 5).with_columns(
        pl.format("item-{}", "item_id").alias("item_id")
    )


@pytest.mark.parametrize("model", MODELS, ids=lambda model: type(model).__name__)
def test_model_follows_interface(model: EmbeddingModel, events: pl.DataFrame) -> None:
    embeddings = model.fit(events)
    if isinstance(embeddings, UserAndItemEmbeddings):
        assert embeddings.users["user_id"].sort().equals(events["user_id"].unique().sort())
        embeddings = embeddings.items
    assert embeddings.schema["item_id"] == pl.String
    assert embeddings.schema["embedding"] == pl.Array(pl.Float32, 8)
    assert set(embeddings.columns) <= {"item_id", "embedding", "bias", "context", "cart"}
    assert embeddings["item_id"].to_list() == sorted(set(events["item_id"]))

    again, reseeded = model.fit(events), replace(model, seed=model.seed + 1).fit(events)
    items = lambda output: getattr(output, "items", output)  # noqa: E731
    assert_frame_equal(embeddings, items(again), check_exact=True)
    if not isinstance(model, PureSVD):  # An SVD has nothing random to seed.
        assert not embeddings.equals(items(reseeded))
