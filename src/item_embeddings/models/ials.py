"""iALS: implicit alternating least squares, the classic factorization for implicit feedback.

Every user and item gets a vector. Their dot product should be 1 for pairs that interacted,
and close to 0 for all the others, which get a small weight `unobserved_weight` instead
of being sampled. That weight is what PureSVD lacks: it pushes scores down for everything
a user didn't touch, popular items included, so popularity is modeled rather than ignored.

Training alternates: fix the item vectors and solve every user exactly (a small linear system
each), then fix the users and solve every item. The term for unobserved pairs uses one Gram
matrix for all, so it costs no more than the observed pairs. There is no learning rate.

Hu et al., "Collaborative Filtering for Implicit Feedback Datasets", ICDM 2008; the
weighting and regularization follow Rendle et al., "Revisiting the Performance of iALS on
Item Recommendation Benchmarks", RecSys 2022.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import Tensor

from item_embeddings.embeddings import UserAndItemEmbeddings, embedding_frame


@dataclass(frozen=True, kw_only=True)
class IALS:
    embedding_dim: int = 32
    unobserved_weight: float = 0.1
    """Weight of each pair that did not interact, relative to 1 for pairs that did."""
    regularization: float = 0.01
    """Scaled for each user and item by its number of interactions plus its unobserved
    weight, so that heavy users and popular items are not under-regularized."""
    iterations: int = 15
    """Rounds of solving all users, then all items."""
    seed: int = 0

    def fit(self, events: pl.DataFrame) -> UserAndItemEmbeddings:
        pairs = events.select("user_id", "item_id").unique().sort("user_id", "item_id")
        user_ids = pairs["user_id"].unique().sort()
        item_ids = pairs["item_id"].unique().sort()
        # A dense rank numbers IDs 0, 1, ... in sorted order, matching `user_ids` and `item_ids`.
        users = torch.from_numpy(pairs["user_id"].rank("dense").to_numpy().astype(np.int64) - 1)
        items = torch.from_numpy(pairs["item_id"].rank("dense").to_numpy().astype(np.int64) - 1)

        generator = torch.Generator().manual_seed(self.seed)
        scale = 0.1 / self.embedding_dim**0.5
        user_vectors = torch.randn(len(user_ids), self.embedding_dim, generator=generator) * scale
        item_vectors = torch.randn(len(item_ids), self.embedding_dim, generator=generator) * scale
        for _ in range(self.iterations):
            user_vectors = solve(users, items, len(user_ids), item_vectors, self)
            item_vectors = solve(items, users, len(item_ids), user_vectors, self)

        return UserAndItemEmbeddings(
            items=embedding_frame(item_ids.to_list(), item_vectors.numpy()),
            users=pl.DataFrame({"user_id": user_ids, "embedding": user_vectors.numpy()}),
        )


def solve(
    rows: Tensor, cols: Tensor, n_rows: int, fixed: Tensor, settings: IALS, chunk: int = 4096
) -> Tensor:
    """Return the best vector for each of `n_rows` rows, given the vectors of the other side.

    Each row r solves (sum of v v^T over its observed v + w G + reg I) x = sum of its v,
    where G is the Gram matrix of all fixed vectors and w the unobserved weight.
    `rows` and `cols` list the observed pairs, in any order.
    """
    # Group pairs by row, so that each chunk of rows is one contiguous slice.
    order = torch.argsort(rows, stable=True)
    rows, cols = rows[order], cols[order]
    dim = fixed.shape[1]
    gram = settings.unobserved_weight * fixed.T @ fixed
    counts = torch.bincount(rows, minlength=n_rows)
    ends = counts.cumsum(0)
    reg = settings.regularization * (counts + settings.unobserved_weight * len(fixed))
    solved = torch.empty(n_rows, dim)
    # Chunks of rows keep the per-pair outer products small.
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        first = 0 if start == 0 else int(ends[start - 1])
        last = int(ends[stop - 1])
        local = rows[first:last] - start
        v = fixed[cols[first:last]]
        lhs = torch.zeros(stop - start, dim, dim).index_add_(
            0, local, v.unsqueeze(2) * v.unsqueeze(1)
        )
        lhs += gram + reg[start:stop, None, None] * torch.eye(dim)
        rhs = torch.zeros(stop - start, dim).index_add_(0, local, v)
        solved[start:stop] = torch.linalg.solve(lhs, rhs)
    return solved
