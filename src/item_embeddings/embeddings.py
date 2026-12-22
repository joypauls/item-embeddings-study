"""Operations on learned item embeddings, independent of the model that made them.

Embeddings are a frame with one row per item, sorted by `item_id`, and the columns
`item_id` and `embedding` (fixed-size Float32 array).

A model may add a `bias` column (Float32): a score per item, such as its popularity, to add
to the dot product when ranking items for a user. It plays no part in item similarity.

Models that learn their own user representations return `UserAndItemEmbeddings` instead.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class UserAndItemEmbeddings:
    """Item embeddings plus a learned vector per user, for models that have a user encoder.

    Studies then score items for a user by dot product with the user's vector, instead of
    with the mean of their items' vectors.
    """

    items: pl.DataFrame
    users: pl.DataFrame
    """user_id and embedding (fixed-size Float32 array), one row per training user."""


def embedding_frame(
    item_ids: Sequence,
    vectors: np.ndarray,
    bias: np.ndarray | None = None,
    context: np.ndarray | None = None,
    cart: np.ndarray | None = None,
) -> pl.DataFrame:
    """Build an embeddings frame. Row i of `vectors` belongs to `item_ids[i]`.

    `context` is optional: a second vector per item from models that learn one for items
    as context, such as skip-gram. Comparing an item's vector with others' context vectors
    finds items that occur with it, rather than items like it.

    `cart` is optional: the vector a model uses for an item when it is already in a cart
    or history. A cart is the mean of these vectors, scored against `embedding`. Without
    this column, a cart is the mean of the items' `embedding` vectors.
    """
    columns = {"item_id": item_ids, "embedding": vectors.astype(np.float32)}
    if bias is not None:
        columns["bias"] = bias.astype(np.float32)
    if context is not None:
        columns["context"] = context.astype(np.float32)
    if cart is not None:
        columns["cart"] = cart.astype(np.float32)
    return pl.DataFrame(columns).sort("item_id")


def normalized_vectors(embeddings: pl.DataFrame) -> np.ndarray:
    """Return the vectors scaled to unit length, in row order."""
    vectors = embeddings["embedding"].to_numpy()
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def nearest_neighbors(embeddings: pl.DataFrame, item_id: object, k: int = 5) -> pl.DataFrame:
    """Return the `k` items most cosine-similar to `item_id`, best first, excluding itself."""
    row = embeddings["item_id"].index_of(item_id)
    if row is None:
        raise KeyError(f"item {item_id} has no embedding")

    vectors = normalized_vectors(embeddings)
    similarity = vectors @ vectors[row]
    return (
        pl.DataFrame({"item_id": embeddings["item_id"], "similarity": similarity})
        .filter(pl.col("item_id") != item_id)
        .sort("similarity", descending=True, maintain_order=True)
        .head(k)
    )
