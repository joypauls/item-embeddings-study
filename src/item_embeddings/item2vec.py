"""Vanilla Item2Vec: skip-gram with negative sampling over item sequences.

The Gensim implementation is the reference. It disables frequent-item subsampling and
randomized context windows, so every pair of items within the window is a training pair.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl
from gensim.models import Word2Vec

from item_embeddings.corpus import basket_corpus, filter_rare_items, history_corpus
from item_embeddings.embeddings import embedding_frame


@dataclass(frozen=True, kw_only=True)
class Item2VecConfig:
    corpus: Literal["baskets", "histories"] = "baskets"
    embedding_dim: int = 32
    window: int | None = None
    """Context items on each side. None uses the whole sequence, as suits unordered baskets."""
    min_item_count: int = 5
    """Items with fewer training interactions are dropped before building sequences."""
    n_negatives: int = 5
    negative_exponent: float = 0.75
    """Negatives are drawn in proportion to item count raised to this power."""
    epochs: int = 20
    seed: int = 0

    def __post_init__(self) -> None:
        if self.corpus not in ("baskets", "histories"):
            raise ValueError("corpus must be 'baskets' or 'histories'")
        for name in ("embedding_dim", "min_item_count", "n_negatives", "epochs"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.window is not None and self.window < 1:
            raise ValueError("window must be at least 1, or None for the whole sequence")


def train_gensim(train_events: pl.DataFrame, config: Item2VecConfig) -> pl.DataFrame:
    """Train on `train_events` only and return an embeddings frame (see `embeddings`).

    Every item that meets `min_item_count` gets an embedding. One that never shares a
    context with another item keeps its random initial vector.

    Gensim may print "Exception ignored in: ...our_dot_float". Its Cython code mistakes a
    dot product of exactly -1.0 for an error and uses 0 for that single update. This is
    rare, deterministic, and harmless.
    """
    events = filter_rare_items(train_events, config.min_item_count)
    if events.is_empty():
        raise ValueError("no items meet min_item_count")
    corpus = basket_corpus(events) if config.corpus == "baskets" else history_corpus(events)

    model = Word2Vec(
        sentences=corpus,
        vector_size=config.embedding_dim,
        window=config.window or max(len(sequence) for sequence in corpus),
        min_count=1,  # Rare items are already filtered out.
        sg=1,
        hs=0,
        negative=config.n_negatives,
        ns_exponent=config.negative_exponent,
        sample=0,
        shrink_windows=False,
        epochs=config.epochs,
        seed=config.seed,
        workers=1,  # Multithreaded training is not reproducible.
    )
    return embedding_frame(np.array(model.wv.index_to_key), model.wv.vectors)
