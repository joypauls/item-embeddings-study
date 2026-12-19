"""Generate a synthetic dataset and print descriptive statistics.

Run with: uv run python examples/synthetic_data.py
"""

import polars as pl

from item_embeddings.synthetic import SyntheticConfig, generate


def main() -> None:
    config = SyntheticConfig(n_users=2_000, n_items=500, n_categories=20, seed=42)
    dataset = generate(config)
    events = dataset.events

    print("Events:", events.head())
    print("Items:", dataset.items.head())

    basket_sizes = events.group_by("basket_id").agg(pl.len().alias("basket_size"))
    # Join from all users so that those without events count as zero.
    activity = dataset.ground_truth.users.select("user_id").join(
        events.group_by("user_id").agg(pl.col("basket_id").n_unique().alias("baskets")),
        on="user_id",
        how="left",
    )
    baskets = activity["baskets"].fill_null(0)
    item_counts = events["item_id"].value_counts(sort=True)["count"]
    n_pairs = events.select("user_id", "item_id").n_unique()

    print(f"Events:                           {len(events):,}")
    print(f"Baskets:                          {len(basket_sizes):,}")
    print(f"Mean basket size:                 {basket_sizes['basket_size'].mean():.2f}")
    print(f"Baskets per user:                 {baskets.mean():.2f} mean, ", end="")
    print(f"{baskets.median():.0f} median, {baskets.max()} max")
    print(f"Users without events:             {(baskets == 0).mean():.1%}")
    print(f"User-item pairs observed:         {n_pairs / (config.n_users * config.n_items):.2%}")
    top_items = item_counts.head(config.n_items // 10).sum()
    print(f"Events from top 10% of items:     {top_items / len(events):.1%}")

    # How concentrated are users in their favorite category?
    top_category_share = (
        events.join(dataset.items, on="item_id")
        .group_by("user_id", "category")
        .len()
        .group_by("user_id")
        .agg((pl.col("len").max() / pl.col("len").sum()).alias("share"), pl.col("len").sum())
        .filter(pl.col("len") >= 10)["share"]
        .mean()
    )
    print(f"Mean share in top category:       {top_category_share:.1%} (users with 10+ events)")


if __name__ == "__main__":
    main()
