"""Compare models on Amazon reviews of video games: real data with no repeat purchases.

Run with: uv run python studies/amazon_video_games.py
Add --detailed for more measures of embedding quality.

A review of 4 or 5 stars counts as a positive interaction. Category is the platform, such
as PC or PlayStation 4. The first run downloads two files (about 115 MB) to `data/`.
Source: Hou et al. (2024), "Bridging Language and Items for Retrieval and Recommendation",
https://amazon-reviews-2023.github.io/. Cite it if you use the data.
"""

import gzip
import json
import shutil
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi
import polars as pl

from item_embeddings.data import Dataset, filter_rare_items
from item_embeddings.embeddings import nearest_neighbors
from item_embeddings.models.item2vec import Item2Vec
from item_embeddings.models.item2vec_enhanced import EnhancedItem2Vec
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.models.lightgcn import LightGCN
from item_embeddings.models.pure_svd import PureSVD
from item_embeddings.models.recent_two_tower import RecentTwoTower
from item_embeddings.models.sasrec import SASRec
from item_embeddings.models.two_tower import TwoTower
from item_embeddings.study import run_study

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
# Users and items with at least five reviews, prepared by the dataset's authors.
REVIEWS = "benchmark/5core/rating_only/Video_Games.csv.gz"
METADATA = "raw/meta_categories/meta_Video_Games.jsonl.gz"
MIN_RATING = 4
MIN_ITEM_COUNT = 20
"""Higher than in other studies, to keep the catalog small enough for in-memory evaluation."""


def download(path: str) -> Path:
    """Download a file unless it is already there, and return where it is."""
    local = Path("data/amazon_2023") / Path(path).name
    if local.exists():
        return local
    print(f"Downloading {BASE_URL}/{path}")
    local.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary name so that an interrupted download is not reused.
    partial = local.with_suffix(".partial")
    context = ssl.create_default_context(cafile=certifi.where())
    with (
        urllib.request.urlopen(f"{BASE_URL}/{path}", context=context) as response,
        partial.open("wb") as file,
    ):
        shutil.copyfileobj(response, file)
    partial.rename(local)
    return local


def load_data() -> tuple[Dataset, dict[str, str]]:
    """Return the dataset and a title for each item ID."""
    reviews = pl.read_csv(download(REVIEWS))
    events = reviews.filter(pl.col("rating") >= MIN_RATING).select(
        user_id="user_id", item_id="parent_asin", timestamp="timestamp"
    )

    # The metadata has many nested fields, so read only the ones needed, line by line.
    platforms, titles = {}, {}
    with gzip.open(download(METADATA), "rt") as lines:
        for line in lines:
            item = json.loads(line)
            categories = item.get("categories") or []
            # Categories look like ["Video Games", "PC", "Games"]: the second is the platform.
            platforms[item["parent_asin"]] = categories[1] if len(categories) > 1 else "Unknown"
            titles[item["parent_asin"]] = item.get("title") or item["parent_asin"]

    item_ids = events["item_id"].unique()
    items = pl.DataFrame(
        {"item_id": item_ids, "category": [platforms.get(i, "Unknown") for i in item_ids]}
    )
    return Dataset(events, items), titles


if __name__ == "__main__":
    dataset, titles = load_data()
    unknown = (dataset.items["category"] == "Unknown").mean()
    print(f"{dataset.items['category'].n_unique()} platforms, {unknown:.1%} of items unknown")
    models = {
        "item2vec": Item2Vec(sequences="histories", window=5),
        "gensim": GensimItem2Vec(sequences="histories", window=5),
        "enhanced": EnhancedItem2Vec(sequences="histories"),
        "two tower": TwoTower(),
        "pure svd": PureSVD(),
        "sasrec": SASRec(),
        "recent two tower": RecentTwoTower(),
        "lightgcn": LightGCN(),
    }
    run_study(
        "Amazon Video Games",
        dataset,
        models,
        seeds=[0],
        min_item_count=MIN_ITEM_COUNT,
        detailed="--detailed" in sys.argv,
    )

    events = filter_rare_items(dataset.events, MIN_ITEM_COUNT)
    embeddings = models["two tower"].fit(events)
    popular = events["item_id"].value_counts().sort("count", "item_id", descending=True)
    print("\nNearest neighbors of popular items (two tower, trained on all events)")
    for item_id in popular["item_id"].head(5):
        neighbors = nearest_neighbors(embeddings, item_id, k=4)["item_id"]
        print(f"{titles[item_id][:70]}\n  " + "\n  ".join(titles[n][:70] for n in neighbors))
