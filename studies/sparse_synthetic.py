"""Compare models on sparse synthetic data: a large catalog and few events per user.

This tests whether LightGCN helps where most items have only a handful of interactions, so
that reaching items through shared users (neighbors of neighbors) should matter more.

Run with: uv run python studies/sparse_synthetic.py
Add --detailed for more measures of embedding quality, and --fast to skip the slowest models.
Add --bias-sweep to also score models that have a popularity bias with it scaled down.
"""

import sys

from item_embeddings.models.ials import IALS
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.models.lightgcn import LightGCN
from item_embeddings.models.pure_svd import PureSVD
from item_embeddings.models.recent_two_tower import RecentTwoTower
from item_embeddings.models.two_tower import TwoTower
from item_embeddings.study import run_study
from item_embeddings.synthetic import SyntheticConfig, generate

if __name__ == "__main__":
    config = SyntheticConfig(
        n_users=20_000,
        n_items=5_000,
        n_categories=50,
        mean_baskets=3.0,
        mean_basket_size=2.0,
        popularity_skew=1.0,
    )
    run_study(
        "Sparse synthetic",
        generate(config),
        models={
            "gensim": GensimItem2Vec(sequences="histories", window=20),
            "two tower": TwoTower(),
            "pure svd": PureSVD(),
            "ials": IALS(),
            "recent two tower": RecentTwoTower(),
            "lightgcn bpr": LightGCN(),
            "lightgcn softmax": LightGCN(loss="softmax", epochs=100),
        },
        seeds=(0,),
        detailed="--detailed" in sys.argv,
        fast="--fast" in sys.argv,
        bias_scales=(0.5, 0.25, 0.0) if "--bias-sweep" in sys.argv else (),
    )
