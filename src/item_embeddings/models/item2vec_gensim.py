"""Item2Vec using Gensim's Word2Vec, as a benchmark for the canonical implementation.

Gensim may print "Exception ignored in: ...our_dot_float". It mistakes a dot product of
exactly -1.0 for an error and uses 0 for that single update. This is rare and harmless.
"""

from dataclasses import dataclass
from typing import Literal

import polars as pl
from gensim.models import Word2Vec

from item_embeddings.data import item_sequences
from item_embeddings.embeddings import embedding_frame


@dataclass(frozen=True, kw_only=True)
class GensimItem2Vec:
    """The settings have the same meaning and defaults as in `item2vec.Item2Vec`."""

    sequences: Literal["baskets", "histories"]
    window: int = 5
    embedding_dim: int = 32
    n_negatives: int = 5
    negative_exponent: float = 0.75
    epochs: int = 20
    learning_rate: float = 0.025
    min_learning_rate: float = 0.0001
    seed: int = 0

    def fit(self, events: pl.DataFrame) -> pl.DataFrame:
        sequences = item_sequences(events, self.sequences)
        # A window as long as the largest basket always covers the whole basket.
        largest = max(len(sequence) for sequence in sequences)
        model = Word2Vec(
            sentences=sequences,
            vector_size=self.embedding_dim,
            window=largest if self.sequences == "baskets" else self.window,
            min_count=1,  # Rare items are already filtered out.
            sg=1,
            hs=0,
            negative=self.n_negatives,
            ns_exponent=self.negative_exponent,
            sample=0,  # No subsampling of frequent items.
            shrink_windows=False,
            epochs=self.epochs,
            alpha=self.learning_rate,
            min_alpha=self.min_learning_rate,
            seed=self.seed,
            workers=1,  # Multithreaded training is not reproducible.
        )
        # syn1neg holds each item's vector as context, in the same order as wv.
        return embedding_frame(
            model.wv.index_to_key, model.wv.vectors, context=model.syn1neg.copy()
        )
