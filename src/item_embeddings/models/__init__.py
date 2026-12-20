"""One self-contained module per model.

A model is a frozen dataclass whose fields are its settings, with a `seed` field and a
`fit` method. To try a variation, copy `item2vec.py` to a new module, rename the class,
change what you like, and add it to a study. Modules deliberately do not import from each
other, so changing one never affects another.
"""

from typing import Protocol

import polars as pl

from item_embeddings.embeddings import UserAndItemEmbeddings


class EmbeddingModel(Protocol):
    @property
    def seed(self) -> int: ...

    def fit(self, events: pl.DataFrame) -> pl.DataFrame | UserAndItemEmbeddings:
        """Train on `events` and return an embeddings frame (see `embeddings`).

        `events` has the columns described in `data.Dataset`, already split and with rare
        items removed. Return one embedding for every item in it, and optionally a bias.
        The same events and settings must give the same result. A model that learns user
        vectors returns them together with the item embeddings in `UserAndItemEmbeddings`.
        """
        ...
