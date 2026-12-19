"""Train Gensim Item2Vec on synthetic data and print nearest neighbors.

Run with: uv run python examples/item2vec_gensim.py
"""

import polars as pl

from item_embeddings.corpus import split_by_customer
from item_embeddings.embeddings import nearest_neighbors
from item_embeddings.item2vec import Item2VecConfig, train_gensim
from item_embeddings.synthetic import SyntheticConfig, generate

K = 5


def main() -> None:
    dataset = generate(SyntheticConfig(n_customers=5_000, n_items=500, n_categories=20, seed=42))
    split = split_by_customer(dataset.events)
    print(
        f"Events: {len(split.train):,} train, {len(split.validation):,} validation, "
        f"{len(split.test):,} test"
    )

    category = dict(dataset.items.select("item_id", "category_id").iter_rows())
    popular = split.train["item_id"].value_counts().sort("count", "item_id", descending=True)

    for config in (
        Item2VecConfig(corpus="baskets", window=None, seed=42),
        Item2VecConfig(corpus="histories", window=5, seed=42),
    ):
        embeddings = train_gensim(split.train, config)
        print(f"\n{config.corpus}: {len(embeddings)} items embedded")

        for item_id in popular["item_id"].head(5):
            neighbors = nearest_neighbors(embeddings, item_id, K)
            described = ", ".join(
                f"{n} (cat {category[n]}, {similarity:.2f})"
                for n, similarity in neighbors.iter_rows()
            )
            print(f"  item {item_id} (cat {category[item_id]}): {described}")

        # Category is never shown to the model, so agreement reflects learned structure.
        same_category = [
            category[neighbor] == category[item_id]
            for item_id in embeddings["item_id"]
            for neighbor in nearest_neighbors(embeddings, item_id, K)["item_id"]
        ]
        share = pl.Series(same_category).mean()
        print(f"  Neighbors in the same category, all items: {share:.1%} (chance is about 5%)")


if __name__ == "__main__":
    main()
