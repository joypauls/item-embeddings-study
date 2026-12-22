"""Compare models on Instacart grocery orders: real consumer baskets, for complements.

Run with: uv run python studies/instacart.py
Add --detailed for more measures of embedding quality, and --bias-sweep to also score
models that have a popularity bias with it scaled down.

The data must be downloaded by hand, because Kaggle requires an account and accepting the
competition rules:

1. Open https://www.kaggle.com/competitions/instacart-market-basket-analysis/data, sign in,
   and accept the rules.
2. Download the data, unzip everything, and put these files in `data/instacart/`:
   orders.csv, order_products__prior.csv, order_products__train.csv, products.csv,
   aisles.csv, departments.csv.

The data is for non-commercial use under the competition rules; don't redistribute it.

Each order is a basket, and an item's category is its aisle. "category prec" (neighbors in
the same aisle) reads as substitutes, and "complement prec" (neighbors bought in the same
held-out basket but from a different aisle) as complements. Orders have no dates, only the
days since the user's previous order, so timestamps are rebuilt from those. Only the
fast models are included, and users are sampled to keep runs short.
"""

import sys
from datetime import datetime
from pathlib import Path

import polars as pl

from item_embeddings.data import Dataset
from item_embeddings.models.ials import IALS
from item_embeddings.models.item2vec_enhanced import EnhancedItem2Vec
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.models.pure_svd import PureSVD
from item_embeddings.models.recent_two_tower import RecentTwoTower
from item_embeddings.models.two_tower import TwoTower
from item_embeddings.study import run_study

FOLDER = Path("data/instacart")
N_USERS = 20_000
"""Users sampled from about 200,000, to keep runs short."""
MIN_ITEM_COUNT = 20


def load_data() -> Dataset:
    missing = [
        name
        for name in ("orders.csv", "order_products__prior.csv", "order_products__train.csv")
        + ("products.csv", "aisles.csv")
        if not (FOLDER / name).exists()
    ]
    if missing:
        raise SystemExit(
            f"missing {', '.join(missing)} in {FOLDER}/: see this file's docstring to download"
        )

    orders = pl.read_csv(FOLDER / "orders.csv").filter(pl.col("eval_set") != "test")
    users = orders["user_id"].unique().sort().sample(N_USERS, seed=0)
    orders = (
        orders.filter(pl.col("user_id").is_in(users.implode()))
        .sort("user_id", "order_number")
        .with_columns(
            # Rebuild a timeline: days since the user's first order, with the order number as
            # seconds to keep orders on the same day in sequence.
            day=pl.col("days_since_prior_order").fill_null(0).cum_sum().over("user_id")
        )
        .with_columns(
            timestamp=pl.lit(datetime(2017, 1, 1))
            + pl.duration(days=pl.col("day"), seconds=pl.col("order_number"))
        )
    )
    lines = pl.concat(
        [
            pl.read_csv(FOLDER / "order_products__prior.csv"),
            pl.read_csv(FOLDER / "order_products__train.csv"),
        ]
    )
    events = lines.join(orders, on="order_id").select(
        "user_id", "timestamp", item_id="product_id", basket_id="order_id"
    )
    products = pl.read_csv(FOLDER / "products.csv").join(
        pl.read_csv(FOLDER / "aisles.csv"), on="aisle_id"
    )
    items = products.select(item_id="product_id", category="aisle").filter(
        pl.col("item_id").is_in(events["item_id"].unique().implode())
    )
    return Dataset(events, items)


if __name__ == "__main__":
    dataset = load_data()
    models = {
        "gensim baskets": GensimItem2Vec(sequences="baskets"),
        "gensim histories": GensimItem2Vec(sequences="histories", window=20),
        "enhanced baskets": EnhancedItem2Vec(sequences="baskets"),
        "two tower baskets": TwoTower(sequences="baskets"),
        "two tower histories": TwoTower(),
        "recent two tower": RecentTwoTower(),
        "pure svd": PureSVD(),
        "ials": IALS(),
    }
    run_study(
        "Instacart",
        dataset,
        models,
        seeds=[0],
        min_item_count=MIN_ITEM_COUNT,
        detailed="--detailed" in sys.argv,
        fast="--fast" in sys.argv,
        bias_scales=(0.5, 0.25, 0.0) if "--bias-sweep" in sys.argv else (),
    )
