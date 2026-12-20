"""PureSVD: item vectors from a truncated SVD of the user-item matrix.

The matrix has a 1 for every user-item pair that interacted. Its top singular vectors give
each item a vector, and a user is the sum of their items' vectors. A user's score for an
item is then their row of the matrix projected onto the top singular directions and back,
the best low-rank approximation of what they interacted with.

There is no training loop, no sampling and no loss: one sparse SVD, in seconds. It is here
to show how far a plain linear method gets, as EASE does, but as embeddings.

Cremonesi et al., "Performance of Recommender Algorithms on Top-N Recommendation Tasks",
RecSys 2010.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from item_embeddings.embeddings import UserAndItemEmbeddings, embedding_frame


@dataclass(frozen=True, kw_only=True)
class PureSVD:
    embedding_dim: int = 32
    """How many singular vectors to keep."""
    seed: int = 0

    def fit(self, events: pl.DataFrame) -> UserAndItemEmbeddings:
        pairs = events.select("user_id", "item_id").unique()
        user_ids = pairs["user_id"].unique().sort()
        item_ids = pairs["item_id"].unique().sort()
        # A dense rank numbers IDs 0, 1, ... in sorted order, matching `user_ids` and `item_ids`.
        users = pairs["user_id"].rank("dense").to_numpy() - 1
        items = pairs["item_id"].rank("dense").to_numpy() - 1
        matrix = csr_matrix(
            (np.ones(len(pairs)), (users, items)), shape=(len(user_ids), len(item_ids))
        )

        k = min(self.embedding_dim, min(matrix.shape) - 1)
        # The starting vector fixes the result, which otherwise depends on a random one.
        start = np.random.default_rng(self.seed).standard_normal(min(matrix.shape))
        _, _, vt = svds(matrix, k=k, v0=start, random_state=self.seed)
        item_vectors = vt.T.astype(np.float32)
        # Each singular vector's sign is arbitrary. Fix it so that results are repeatable.
        item_vectors *= np.sign(item_vectors.sum(axis=0) + 1e-12)
        user_vectors = np.asarray(matrix @ item_vectors, dtype=np.float32)
        return UserAndItemEmbeddings(
            items=embedding_frame(item_ids.to_list(), item_vectors),
            users=pl.DataFrame({"user_id": user_ids, "embedding": user_vectors}),
        )
