"""Compare models on Amazon reviews: real data with no repeat purchases.

Run with: uv run python studies/amazon.py [video_games | sports | grocery]
Add --detailed for more measures of embedding quality, and --fast to skip the slowest models.
Add --bias-sweep to also score models that have a popularity bias with it scaled down.

A review of 4 or 5 stars counts as a positive interaction. Category is the second level of
Amazon's category tree: the platform for video games (PC, PlayStation 4), the kind of
activity for sports and outdoors (Exercise & Fitness, Hunting & Fishing), and the aisle for
grocery (Beverages, Snack Foods). The first run downloads two files to `data/`: about
115 MB for video games, 1.1 GB for sports and 390 MB for grocery, almost all of it item
metadata. Each review is one event, so a re-bought grocery item only counts once.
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
from item_embeddings.models.feature_two_tower import FeatureTwoTower
from item_embeddings.models.ials import IALS
from item_embeddings.models.item2vec import Item2Vec
from item_embeddings.models.item2vec_enhanced import EnhancedItem2Vec
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.models.pure_svd import PureSVD
from item_embeddings.models.recent_feature_two_tower import RecentFeatureTwoTower
from item_embeddings.models.recent_two_tower import RecentTwoTower
from item_embeddings.models.sasrec import SASRec
from item_embeddings.models.two_tower import TwoTower
from item_embeddings.study import run_study

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
# Each choice names the study and Amazon's file name for the category.
CATEGORIES = {
    "video_games": ("Video Games", "Video_Games"),
    "sports": ("Sports and Outdoors", "Sports_and_Outdoors"),
    "grocery": ("Grocery", "Grocery_and_Gourmet_Food"),
}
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


def load_data(category: str) -> tuple[Dataset, dict[str, str]]:
    """Return the dataset and a title for each item ID, for one of Amazon's categories."""
    # Users and items with at least five reviews, prepared by the dataset's authors.
    reviews = pl.read_csv(download(f"benchmark/5core/rating_only/{category}.csv.gz"))
    events = reviews.filter(pl.col("rating") >= MIN_RATING).select(
        user_id="user_id", item_id="parent_asin", timestamp="timestamp"
    )

    # The metadata has many nested fields, so read only the ones needed, line by line.
    groups, subgroups, brands, titles = {}, {}, {}, {}
    with gzip.open(download(f"raw/meta_categories/meta_{category}.jsonl.gz"), "rt") as lines:
        for line in lines:
            item = json.loads(line)
            categories = item.get("categories") or []
            # Categories look like ["Video Games", "PC", "Games"]: use the second.
            groups[item["parent_asin"]] = categories[1] if len(categories) > 1 else "Unknown"
            subgroups[item["parent_asin"]] = " > ".join(categories[1:3]) or "Unknown"
            titles[item["parent_asin"]] = item.get("title") or item["parent_asin"]
            brands[item["parent_asin"]] = item.get("store") or "Unknown"

    item_ids = events["item_id"].unique()
    items = pl.DataFrame(
        {
            "item_id": item_ids,
            "category": [groups.get(i, "Unknown") for i in item_ids],
            "subcategory": [subgroups.get(i, "Unknown") for i in item_ids],
            "brand": [brands.get(i, "Unknown") for i in item_ids],
        }
    )
    return Dataset(events, items), titles


if __name__ == "__main__":
    choice = next((arg for arg in sys.argv[1:] if arg in CATEGORIES), "video_games")
    name, category = CATEGORIES[choice]
    dataset, titles = load_data(category)
    unknown = (dataset.items["category"] == "Unknown").mean()
    print(f"{dataset.items['category'].n_unique()} categories, {unknown:.1%} of items unknown")
    # LightGCN is left out: it is slow on graphs this size and did not earn its place
    # elsewhere (see JOURNAL.md).
    models = {
        "item2vec": Item2Vec(sequences="histories", window=5),
        "gensim": GensimItem2Vec(sequences="histories", window=5),
        "enhanced": EnhancedItem2Vec(sequences="histories"),
        "two tower": TwoTower(),
        "feature two tower": FeatureTwoTower(),
        "recent feature two tower": RecentFeatureTwoTower(),
        "pure svd": PureSVD(),
        "ials": IALS(),
        "sasrec": SASRec(),
        "recent two tower": RecentTwoTower(),
    }
    run_study(
        f"Amazon {name}",
        dataset,
        models,
        seeds=[0],
        min_item_count=MIN_ITEM_COUNT,
        detailed="--detailed" in sys.argv,
        fast="--fast" in sys.argv,
        bias_scales=(0.5, 0.25, 0.0) if "--bias-sweep" in sys.argv else (),
    )

    events = filter_rare_items(dataset.events, MIN_ITEM_COUNT)
    embeddings = models["two tower"].fit(events)
    popular = events["item_id"].value_counts().sort("count", "item_id", descending=True)
    print("\nNearest neighbors of popular items (two tower, trained on all events)")
    for item_id in popular["item_id"].head(5):
        neighbors = nearest_neighbors(embeddings, item_id, k=4)["item_id"]
        print(f"{titles[item_id][:70]}\n  " + "\n  ".join(titles[n][:70] for n in neighbors))
