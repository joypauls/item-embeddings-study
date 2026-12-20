"""Compare the canonical Item2Vec with Gensim's. Copy this file to start a new study.

Run with: uv run python studies/item2vec_baseline.py
Add --detailed for more measures of embedding quality.
"""

import sys

from item_embeddings.data import Dataset
from item_embeddings.models.item2vec import Item2Vec
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.study import run_study
from item_embeddings.synthetic import SyntheticConfig, generate


def load_data() -> Dataset:
    """Replace this with your own data. See "Use your own data" in the README."""
    return generate(SyntheticConfig(n_users=5_000, n_items=500, n_categories=20))


if __name__ == "__main__":
    run_study(
        "Item2Vec baseline",
        load_data(),
        # The first model is the reference for neighbor overlap.
        models={
            "baskets": Item2Vec(sequences="baskets"),
            "gensim baskets": GensimItem2Vec(sequences="baskets"),
            "histories": Item2Vec(sequences="histories", window=5),
            "gensim histories": GensimItem2Vec(sequences="histories", window=5),
        },
        detailed="--detailed" in sys.argv,
    )
