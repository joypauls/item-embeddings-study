"""Generate a synthetic dataset and print descriptive statistics.

Run with: uv run python examples/synthetic_data.py
"""

import polars as pl

from item_embeddings.synthetic import SyntheticConfig, generate


def main() -> None:
    config = SyntheticConfig(n_customers=2_000, n_items=500, n_categories=20, seed=42)
    dataset = generate(config)
    events = dataset.events

    print("Events:", events.head())
    print("Items:", dataset.items.head())

    baskets = events.group_by("transaction_id").agg(pl.len().alias("basket_size"))
    # Join from all customers so that those without purchases count as zero.
    activity = dataset.ground_truth.customers.select("customer_id").join(
        events.group_by("customer_id").agg(
            pl.col("transaction_id").n_unique().alias("transactions")
        ),
        on="customer_id",
        how="left",
    )
    transactions = activity["transactions"].fill_null(0)
    item_counts = events["item_id"].value_counts(sort=True)["count"]
    n_pairs = events.select("customer_id", "item_id").n_unique()

    print(f"Events:                          {len(events):,}")
    print(f"Transactions:                    {len(baskets):,}")
    print(f"Mean basket size:                {baskets['basket_size'].mean():.2f}")
    print(f"Transactions per customer:       {transactions.mean():.2f} mean, ", end="")
    print(f"{transactions.median():.0f} median, {transactions.max()} max")
    print(f"Customers without purchases:     {(transactions == 0).mean():.1%}")
    print(f"Customer-item pairs observed:    {n_pairs / (config.n_customers * config.n_items):.2%}")
    top_items = item_counts.head(config.n_items // 10).sum()
    print(f"Purchases from top 10% of items: {top_items / len(events):.1%}")

    # How concentrated are customers in their favorite category?
    top_category_share = (
        events.join(dataset.items, on="item_id")
        .group_by("customer_id", "category_id")
        .len()
        .group_by("customer_id")
        .agg((pl.col("len").max() / pl.col("len").sum()).alias("share"), pl.col("len").sum())
        .filter(pl.col("len") >= 10)["share"]
        .mean()
    )
    print(f"Mean share in top category:      {top_category_share:.1%} (customers with 10+ events)")


if __name__ == "__main__":
    main()
