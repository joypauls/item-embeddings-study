"""Compare all models on synthetic data.

"gensim tuned" uses the best settings from a small search on the validation split, so that
the other models are not just compared with weak defaults.

Run with: uv run python studies/all_models.py
Add --detailed for more measures of embedding quality, and --fast to skip the slowest models.
Add --bias-sweep to also score models that have a popularity bias with it scaled down.
"""

import sys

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
from item_embeddings.synthetic import SyntheticConfig, generate

if __name__ == "__main__":
    run_study(
        "All models",
        generate(SyntheticConfig(n_users=5_000, n_items=500, n_categories=20)),
        models={
            "item2vec": Item2Vec(sequences="histories"),
            "gensim": GensimItem2Vec(sequences="histories"),
            "gensim tuned": GensimItem2Vec(sequences="histories", window=20, epochs=60),
            "enhanced": EnhancedItem2Vec(sequences="histories"),
            "two tower": TwoTower(),
            "pure svd": PureSVD(),
            "ials": IALS(),
            "sasrec": SASRec(),
            "recent two tower": RecentTwoTower(),
            "lightgcn": LightGCN(),
        },
        detailed="--detailed" in sys.argv,
        fast="--fast" in sys.argv,
        bias_scales=(0.5, 0.25, 0.0) if "--bias-sweep" in sys.argv else (),
    )
