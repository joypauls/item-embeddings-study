"""Operations on learned item embeddings, independent of the model that made them.

Embeddings are a frame with one row per item, sorted by `item_id`, and the columns
`item_id` (Int64) and `embedding` (fixed-size Float32 array).
"""

import numpy as np
import polars as pl


def embedding_frame(item_ids: np.ndarray, vectors: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {"item_id": item_ids.astype(np.int64), "embedding": vectors.astype(np.float32)}
    ).sort("item_id")


def normalized_vectors(embeddings: pl.DataFrame) -> np.ndarray:
    """Return the vectors scaled to unit length, in row order."""
    vectors = embeddings["embedding"].to_numpy()
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def nearest_neighbors(embeddings: pl.DataFrame, item_id: int, k: int = 5) -> pl.DataFrame:
    """Return the `k` items most cosine-similar to `item_id`, best first, excluding itself."""
    item_ids = embeddings["item_id"].to_numpy()
    matches = np.flatnonzero(item_ids == item_id)
    if len(matches) == 0:
        raise KeyError(f"item {item_id} has no embedding")

    vectors = normalized_vectors(embeddings)
    similarity = vectors @ vectors[matches[0]]
    return (
        pl.DataFrame({"item_id": item_ids, "similarity": similarity})
        .filter(pl.col("item_id") != item_id)
        .sort("similarity", descending=True, maintain_order=True)
        .head(k)
    )
