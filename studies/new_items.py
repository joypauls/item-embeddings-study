"""Recommend items that are new to the catalog, from their features alone.

Run with: uv run python studies/new_items.py [video_games | sports | grocery]

Items whose first review comes in the last `NEW_SHARE` of the data's time span are new: the
models train on earlier events only, so they have never seen them. For each user who
reviewed a new item later on, the new items are ranked and Recall@10 and NDCG@10 report
how well. Only new items are candidates.

- "feature two tower" embeds new items from category, subcategory and brand. A model of IDs
  alone, such as the plain two-tower, cannot score them at all.
- "attribute match" scores a new item by how many of the user's past items share each of
  its attributes. It is the simple baseline to beat.
"""

import sys

import numpy as np
import polars as pl
from amazon import CATEGORIES, MIN_ITEM_COUNT, load_data

from item_embeddings import evaluation as ev
from item_embeddings.data import filter_rare_items
from item_embeddings.models.feature_two_tower import FeatureTwoTower

NEW_SHARE = 0.1
"""Share of the time span, at the end, whose first-seen items count as new."""
MIN_NEW_COUNT = 5
"""New items need this many later events to be candidates."""
MAX_USERS = 5000
K = 10


if __name__ == "__main__":
    choice = next((arg for arg in sys.argv[1:] if arg in CATEGORIES), "sports")
    name, category = CATEGORIES[choice]
    dataset, _ = load_data(category)
    events, items = dataset.events, dataset.items

    start, end = events["timestamp"].min(), events["timestamp"].max()
    cutoff = end - (end - start) * NEW_SHARE
    first_seen = events.group_by("item_id").agg(pl.col("timestamp").min().alias("first"))
    new = (
        events.join(first_seen.filter(pl.col("first") >= cutoff), on="item_id")
        .group_by("item_id")
        .len()
        .filter(pl.col("len") >= MIN_NEW_COUNT)["item_id"]
        .sort()
    )
    train = filter_rare_items(events.filter(pl.col("timestamp") < cutoff), MIN_ITEM_COUNT)
    later = events.filter(
        pl.col("timestamp") >= cutoff,
        pl.col("item_id").is_in(new.implode()),
        pl.col("user_id").is_in(train["user_id"].unique().implode()),
    )
    users = (
        later["user_id"]
        .unique()
        .sort()
        .sample(min(MAX_USERS, later["user_id"].n_unique()), seed=0)
        .sort()
    )
    print(
        f"{name}: {train['item_id'].n_unique():,} training items, {len(new):,} new items, "
        f"{len(users):,} users who reviewed a new item later"
    )

    user_index = {u: i for i, u in enumerate(users.to_list())}
    new_index = {item: i for i, item in enumerate(new.to_list())}
    relevant = np.zeros((len(users), len(new)), dtype=bool)
    for user, item in (
        later.filter(pl.col("user_id").is_in(users.implode()))
        .select("user_id", "item_id")
        .iter_rows()
    ):
        relevant[user_index[user], new_index[item]] = True
    candidates = np.ones_like(relevant)
    history = train.filter(pl.col("user_id").is_in(users.implode()))
    new_items = new.to_frame().join(items, on="item_id", how="left", maintain_order="left")

    def user_matrix(item_ids: list[object], vectors: np.ndarray) -> np.ndarray:
        """Mean of the vectors of each user's training items, in the order of `users`."""
        lookup = {item: i for i, item in enumerate(item_ids)}
        result = np.zeros((len(users), vectors.shape[1]), dtype=np.float32)
        counts = np.zeros(len(users))
        for user, item in history.select("user_id", "item_id").iter_rows():
            result[user_index[user]] += vectors[lookup[item]]
            counts[user_index[user]] += 1
        return result / np.maximum(counts, 1)[:, None]

    scores = {}
    train_items = train["item_id"].unique().sort().to_frame()
    train_items = train_items.join(items, on="item_id", how="left", maintain_order="left")
    print("Training feature two tower...", file=sys.stderr, flush=True)
    fitted = FeatureTwoTower().fit_model(train, items)
    user_vectors = user_matrix(train_items["item_id"].to_list(), fitted.item_vectors(train_items))
    scores["feature two tower"] = user_vectors @ fitted.item_vectors(new_items).T

    # How many of the user's past items share each attribute of a new item.
    # Ties are broken at random, and unknown values never match.
    rng = np.random.default_rng(0)
    match = rng.random(relevant.shape) * 1e-3
    joined = history.join(items, on="item_id")
    for feature in ("category", "subcategory", "brand"):
        per_user = joined.filter(pl.col(feature) != "Unknown").group_by("user_id", feature).len()
        lookup = {(u, v): c for u, v, c in per_user.iter_rows()}
        values = new_items[feature].to_list()
        for user, row in user_index.items():
            match[row] += [lookup.get((user, v), 0) for v in values]
    scores["attribute match"] = match
    scores["random"] = rng.random(relevant.shape)

    print(f"\nNew items @{K}{'recall':>12}{'ndcg':>8}")
    for label, score in scores.items():
        recall, ndcg = ev.recall_and_ndcg(score, relevant, candidates, K)
        print(f"{label:22}{recall.mean():>8.3f}{ndcg.mean():>8.3f}")
