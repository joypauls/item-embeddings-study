"""Compare models on MovieLens, as an example of real data without baskets.

Run with: uv run python studies/movielens.py
Add --detailed for more measures of embedding quality, and --fast to skip the slowest models.
Add --bias-sweep to also score models that have a popularity bias with it scaled down.
or, for the larger MovieLens 1M (one seed, several minutes): add 1m.

The first run downloads the dataset (about 5 MB) to `data/`. See its terms of use at
https://files.grouplens.org/datasets/movielens/ (ml-100k-README.txt or
ml-1m-README.txt). In short: research use
only, no redistribution without permission, and cite the authors.
"""

import shutil
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

import certifi
import polars as pl

from item_embeddings.data import Dataset, filter_rare_items
from item_embeddings.embeddings import nearest_neighbors
from item_embeddings.models.ials import IALS
from item_embeddings.models.item2vec import Item2Vec
from item_embeddings.models.item2vec_enhanced import EnhancedItem2Vec
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.models.lightgcn import LightGCN
from item_embeddings.models.pure_svd import PureSVD
from item_embeddings.models.recent_two_tower import RecentTwoTower
from item_embeddings.models.sasrec import SASRec
from item_embeddings.models.two_tower import TwoTower
from item_embeddings.study import run_study

URL = "https://files.grouplens.org/datasets/movielens/{}.zip"
MIN_RATING = 4
"""Item2Vec learns from positive interactions, so lower ratings are dropped."""

# The genre columns of u.item in MovieLens 100K, in order.
GENRES = (
    "unknown Action Adventure Animation Children's Comedy Crime Documentary Drama Fantasy "
    "Film-Noir Horror Musical Mystery Romance Sci-Fi Thriller War Western"
).split()


def download(name: str) -> Path:
    """Download a dataset unless it is already there, and return the path to its archive."""
    archive = Path("data") / f"{name}.zip"
    if archive.exists():
        return archive
    url = URL.format(name)
    print(f"Downloading {url}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary name so that an interrupted download is not reused.
    partial = archive.with_suffix(".partial")
    # Python's own certificate list can be too old to recognize this server's issuer.
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    partial.rename(archive)
    return archive


def load_data(name: str = "ml-100k") -> tuple[Dataset, dict[int, str]]:
    """Return the dataset and a title for each item ID. `name` is "ml-100k" or "ml-1m"."""
    files = {
        "ml-100k": ("u.data", "\t", "u.item", "|"),
        "ml-1m": ("ratings.dat", "::", "movies.dat", "::"),
    }
    ratings_file, ratings_separator, movies_file, movies_separator = files[name]
    with zipfile.ZipFile(download(name)) as archive:
        # Polars only splits on single characters, so turn "::" into tabs first.
        ratings = pl.read_csv(
            archive.read(f"{name}/{ratings_file}").replace(ratings_separator.encode(), b"\t"),
            separator="\t",
            has_header=False,
            new_columns=["user_id", "item_id", "rating", "timestamp"],
        )
        movies = [
            line.split(movies_separator)
            for line in archive.read(f"{name}/{movies_file}").decode("latin-1").splitlines()
        ]

    events = ratings.filter(pl.col("rating") >= MIN_RATING).drop("rating")
    # Most movies have several genres and this keeps only the first, so category precision
    # understates how related neighbors are. In 100K, genres are 0/1 flags after five other
    # fields. In 1M, they are a list such as "Action|Crime".
    if name == "ml-100k":
        genres = [GENRES[movie[5:].index("1")] for movie in movies]
    else:
        genres = [movie[2].split("|")[0] for movie in movies]
    items = pl.DataFrame({"item_id": [int(movie[0]) for movie in movies], "category": genres})
    return Dataset(events, items), {int(movie[0]): movie[1] for movie in movies}


if __name__ == "__main__":
    large = "1m" in sys.argv
    dataset, titles = load_data("ml-1m" if large else "ml-100k")
    # Most users rated everything in one sitting, and most ratings share a timestamp with
    # another, so the order within a history means little. A wide window relies on it less.
    # It was chosen on the validation split, where 20 did much better than 5.
    models = {
        "item2vec": Item2Vec(sequences="histories", window=20, batch_size=1024),
        "gensim": GensimItem2Vec(sequences="histories", window=20),
        # The best Gensim settings found on the validation split of MovieLens 100K.
        "gensim tuned": GensimItem2Vec(sequences="histories", window=100),
        "enhanced": EnhancedItem2Vec(sequences="histories"),
        "two tower": TwoTower(),
        "pure svd": PureSVD(),
        "ials": IALS(),
        "sasrec": SASRec(),
        "recent two tower": RecentTwoTower(),
        "lightgcn": LightGCN(),
    }
    run_study(
        "MovieLens 1M" if large else "MovieLens 100K",
        dataset,
        models,
        seeds=[0] if large else [0, 1, 2],
        n_held_out=5,
        detailed="--detailed" in sys.argv,
        fast="--fast" in sys.argv,
        bias_scales=(0.5, 0.25, 0.0) if "--bias-sweep" in sys.argv else (),
    )

    events = filter_rare_items(dataset.events, 5)
    embeddings = models["two tower"].fit(events)
    popular = events["item_id"].value_counts().sort("count", "item_id", descending=True)
    print("\nNearest neighbors of popular movies (two tower, trained on all events)")
    for item_id in popular["item_id"].head(5):
        neighbors = nearest_neighbors(embeddings, item_id, k=4)["item_id"]
        print(f"{titles[item_id]}\n  " + "\n  ".join(titles[n] for n in neighbors))
