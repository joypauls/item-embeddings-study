"""LightGCN: smooth user and item vectors over the graph of who interacted with what.

Users and items are nodes of a bipartite graph, with an edge for every pair that interacted.
Each node starts with a learned vector. A layer replaces every vector with the normalized
sum of its neighbors' vectors, so after a few layers an item's vector mixes in its users,
the other items those users touched, and so on. The final vector is the mean over layers.

This spreads signal from popular items to rare ones through shared users, which is why it is
here: two-tower and EASE are weak on rare items. There are no other weights or nonlinearities.

Training uses the BPR loss from the paper: a user's item should score above a random item.
The model returns user vectors too, and scores are plain dot products.

He et al., "LightGCN: Simplifying and Powering Graph Convolution Network for
Recommendation", SIGIR 2020.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from item_embeddings.embeddings import UserAndItemEmbeddings, embedding_frame


@dataclass(frozen=True, kw_only=True)
class LightGCN:
    embedding_dim: int = 32
    n_layers: int = 3
    """How many steps through the graph each vector mixes in."""
    l2: float = 1e-4
    """Weight decay on the starting vectors of the users and items in each batch."""

    epochs: int = 50
    batch_size: int = 2048
    learning_rate: float = 0.005
    """Initial learning rate for Adam. It decays linearly to 1% of this."""
    seed: int = 0

    def fit(self, events: pl.DataFrame) -> UserAndItemEmbeddings:
        pairs = events.select("user_id", "item_id").unique().sort("user_id", "item_id")
        user_ids = pairs["user_id"].unique().sort()
        item_ids = pairs["item_id"].unique().sort()
        # A dense rank numbers IDs 0, 1, ... in sorted order, matching `user_ids` and `item_ids`.
        users = torch.from_numpy(pairs["user_id"].rank("dense").to_numpy().astype(np.int64) - 1)
        items = torch.from_numpy(pairs["item_id"].rank("dense").to_numpy().astype(np.int64) - 1)

        generator = torch.Generator().manual_seed(self.seed)
        network = LightGCNNetwork(users, items, len(user_ids), len(item_ids), self, generator)
        train(network, users, items, self, generator)

        with torch.no_grad():
            user_vectors, item_vectors = network()
        return UserAndItemEmbeddings(
            items=embedding_frame(item_ids.to_list(), item_vectors.numpy()),
            users=pl.DataFrame({"user_id": user_ids, "embedding": user_vectors.numpy()}),
        )


class LightGCNNetwork(nn.Module):
    def __init__(
        self,
        users: Tensor,
        items: Tensor,
        n_users: int,
        n_items: int,
        settings: LightGCN,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        self.n_users, self.n_layers = n_users, settings.n_layers
        self.embeddings = nn.Embedding(n_users + n_items, settings.embedding_dim)
        nn.init.normal_(self.embeddings.weight, std=0.1, generator=generator)
        # The symmetric normalized adjacency matrix: each edge weighs 1 / sqrt(d_u * d_i).
        rows = torch.cat([users, items + n_users])
        cols = torch.cat([items + n_users, users])
        degree = torch.bincount(rows, minlength=n_users + n_items).float()
        values = (degree[rows] * degree[cols]).rsqrt()
        size = (n_users + n_items, n_users + n_items)
        self.adjacency = torch.sparse_coo_tensor(
            torch.stack([rows, cols]), values, size, check_invariants=True
        ).coalesce()

    def forward(self) -> tuple[Tensor, Tensor]:
        """Return the final vectors of all users and all items."""
        layer = self.embeddings.weight
        total = layer
        for _ in range(self.n_layers):
            layer = self.adjacency @ layer
            total = total + layer
        final = total / (self.n_layers + 1)
        return final[: self.n_users], final[self.n_users :]


def train(
    network: LightGCNNetwork,
    users: Tensor,
    items: Tensor,
    settings: LightGCN,
    generator: torch.Generator,
) -> list[float]:
    """Train `network` in place and return the mean loss per pair for each epoch."""
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.01, total_iters=settings.epochs
    )
    n_items = network.embeddings.num_embeddings - network.n_users

    epoch_losses = []
    for _ in range(settings.epochs):
        total_loss, n_pairs = 0.0, 0
        for batch in torch.randperm(len(users), generator=generator).split(settings.batch_size):
            # Negatives are uniform over items; an occasional positive among them is noise.
            negatives = torch.randint(n_items, (len(batch),), generator=generator)
            # The graph changes every vector, so propagate everything for every batch.
            user_vectors, item_vectors = network()
            u, positive, negative = (
                user_vectors[users[batch]],
                item_vectors[items[batch]],
                item_vectors[negatives],
            )
            margin = (u * positive).sum(dim=-1) - (u * negative).sum(dim=-1)
            loss = F.softplus(-margin)  # -log sigmoid(margin)

            start = network.embeddings.weight
            l2 = (
                start[users[batch]].square().sum()
                + start[items[batch] + network.n_users].square().sum()
                + start[negatives + network.n_users].square().sum()
            ) / (2 * len(batch))

            optimizer.zero_grad()
            (loss.mean() + settings.l2 * l2).backward()
            optimizer.step()
            total_loss += loss.detach().sum().item()
            n_pairs += len(batch)
        scheduler.step()
        epoch_losses.append(total_loss / n_pairs)
    return epoch_losses
