"""Compare the enhanced Item2Vec with the canonical one and with Gensim.

"gensim tuned" uses the best settings from a small search on the validation split, so that
the enhanced model is not just compared with weak defaults.

Run with: uv run python studies/item2vec_enhanced.py
"""

from item_embeddings.models.item2vec import Item2Vec
from item_embeddings.models.item2vec_enhanced import EnhancedItem2Vec
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.study import run_study
from item_embeddings.synthetic import SyntheticConfig, generate

if __name__ == "__main__":
    run_study(
        "Enhanced Item2Vec",
        generate(SyntheticConfig(n_users=5_000, n_items=500, n_categories=20)),
        models={
            "item2vec": Item2Vec(sequences="histories"),
            "gensim": GensimItem2Vec(sequences="histories"),
            "gensim tuned": GensimItem2Vec(sequences="histories", window=20, epochs=60),
            "enhanced": EnhancedItem2Vec(sequences="histories"),
            "gensim baskets": GensimItem2Vec(sequences="baskets", epochs=60),
            "enhanced baskets": EnhancedItem2Vec(sequences="baskets"),
        },
    )
