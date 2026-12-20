"""Two-tower with a recency-weighted user: predict a user's next item from their last few.

This is the two-tower model with one change, to test how much of SASRec's advantage comes
from knowing what the user did recently rather than from its transformer:

- The user is a weighted mean of the unit vectors of their most recent `n_recent` items.
  The weights halve every `half_life` items back in time. There are still no user
  parameters, so new users work without retraining.
- Training predicts each item from the items before it, as SASRec does, instead of from
  random other items in the history.

The item tower and the loss are the same as in `two_tower.py`.
"""

from collections import Counter
from dataclasses import dataclass

import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from item_embeddings.data import item_sequences
from item_embeddings.embeddings import UserAndItemEmbeddings, embedding_frame


@dataclass(frozen=True, kw_only=True)
class RecentTwoTower:
    n_recent: int = 20
    """How many of the user's latest items make up the user vector."""
    half_life: float = 5.0
    """How many items back an item's weight halves."""
    embedding_dim: int = 32
    temperature: float = 0.1
    """Lower values focus training on the negatives most similar to the user."""
    n_negatives: int = 512
    """Negatives per batch, shared by all of its examples."""

    epochs: int = 30
    batch_size: int = 1024
    learning_rate: float = 0.01
    """Initial learning rate for Adam. It decays linearly to 1% of this."""
    device: str = "cpu"
    seed: int = 0

    def fit(self, events: pl.DataFrame) -> UserAndItemEmbeddings:
        histories = item_sequences(events, "histories")  # Ordered by user ID.
        user_ids = events["user_id"].unique().sort()
        counts = Counter(item for history in histories for item in history)
        item_ids = sorted(counts)
        index = {item: i for i, item in enumerate(item_ids)}
        histories = [[index[item] for item in history] for history in histories]
        item_counts = torch.tensor([counts[item] for item in item_ids])

        generator = torch.Generator().manual_seed(self.seed)
        network = RecentTwoTowerNetwork(item_counts, self, generator)
        train(network, histories, item_counts, self, generator)

        with torch.no_grad():
            # Each user's vector comes from their latest items, as at the end of training.
            history = History(histories)
            last = torch.tensor([len(h) for h in histories]).cumsum(0)
            context, weights = history.recent(last, self.n_recent, self.half_life)
            users = network.users(context, weights)
        bias = network.bias.detach().numpy() * self.temperature
        return UserAndItemEmbeddings(
            items=embedding_frame(
                item_ids, network.embeddings.weight.detach().numpy(), bias - bias.mean()
            ),
            users=pl.DataFrame({"user_id": user_ids, "embedding": users.numpy()}),
        )


class History:
    """All histories laid end to end, for looking up the items before any position."""

    def __init__(self, histories: list[list[int]]) -> None:
        lengths = torch.tensor([len(h) for h in histories])
        self.items = torch.tensor([item for h in histories for item in h])
        # For each event, where its history starts.
        self.starts = (lengths.cumsum(0) - lengths).repeat_interleave(lengths)
        # Every event that has an item before it, which is what training predicts.
        self.targets = torch.nonzero(torch.arange(len(self.items)) > self.starts).squeeze(1)

    def recent(self, ends: Tensor, n: int, half_life: float) -> tuple[Tensor, Tensor]:
        """Return the (up to) `n` items before each position in `ends`, newest first, with
        their weights. Positions outside the history get weight 0. `ends` may be one past
        the end of a history, to get the user's latest items."""
        # Look up the item before each end, so that one past the end of a history belongs
        # to that history and not the next one.
        starts = self.starts[ends - 1]
        back = torch.arange(1, n + 1)
        positions = ends.unsqueeze(1) - back
        valid = positions >= starts.unsqueeze(1)
        weights = 0.5 ** ((back - 1) / half_life) * valid
        return self.items[positions.clamp(min=0)], weights


class RecentTwoTowerNetwork(nn.Module):
    def __init__(
        self, item_counts: Tensor, settings: RecentTwoTower, generator: torch.Generator
    ) -> None:
        super().__init__()
        dim = settings.embedding_dim
        self.embeddings = nn.Embedding(len(item_counts), dim)
        nn.init.normal_(self.embeddings.weight, std=dim**-0.5, generator=generator)
        # Start from actual popularity, so that the vectors need not learn it first.
        self.bias = nn.Parameter((item_counts / item_counts.sum()).log())

    def users(self, context: Tensor, weights: Tensor) -> Tensor:
        """Return the weighted mean of the unit vectors of (batch, n) context items."""
        vectors = F.normalize(self.embeddings(context), dim=-1)
        weights = weights / weights.sum(dim=1, keepdim=True)
        return (vectors * weights.unsqueeze(-1)).sum(dim=1)

    def items(self, items: Tensor) -> tuple[Tensor, Tensor]:
        """Return the unit vector and bias of each item."""
        return F.normalize(self.embeddings(items), dim=-1), self.bias[items]


def sampled_softmax_loss(
    positive_logits: Tensor, negative_logits: Tensor, negative_mask: Tensor
) -> Tensor:
    """Return the cross-entropy of picking the positive over the negatives, per example."""
    negative_logits = negative_logits.masked_fill(~negative_mask, -torch.inf)
    logits = torch.cat([positive_logits.unsqueeze(1), negative_logits], dim=1)
    return torch.logsumexp(logits, dim=1) - positive_logits


def train(
    network: RecentTwoTowerNetwork,
    histories: list[list[int]],
    item_counts: Tensor,
    settings: RecentTwoTower,
    generator: torch.Generator,
) -> list[float]:
    """Train `network` in place and return the mean loss per example for each epoch."""
    history = History(histories)
    if len(history.targets) == 0:
        raise ValueError("no training examples: every history has a single item")
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.01, total_iters=settings.epochs
    )
    # Draw negatives by the square root of popularity, to see both common and rare items.
    sampling = item_counts.double().sqrt()
    sampling /= sampling.sum()
    # Expected draws per batch. Subtracting the log undoes the effect of uneven sampling.
    log_expected = (sampling * settings.n_negatives).log().float()

    epoch_losses = []
    for _ in range(settings.epochs):
        total_loss, n_examples = 0.0, 0
        order = torch.randperm(len(history.targets), generator=generator)
        for batch in history.targets[order].split(settings.batch_size):
            targets = history.items[batch]
            context, weights = history.recent(batch, settings.n_recent, settings.half_life)
            negatives = torch.multinomial(
                sampling, settings.n_negatives, replacement=True, generator=generator
            )

            users = network.users(context, weights)
            target_vectors, target_bias = network.items(targets)
            negative_vectors, negative_bias = network.items(negatives)
            positive_logits = (users * target_vectors).sum(dim=-1) / settings.temperature
            negative_logits = users @ negative_vectors.T / settings.temperature
            loss = sampled_softmax_loss(
                positive_logits + target_bias,
                negative_logits + negative_bias - log_expected[negatives],
                negatives != targets.unsqueeze(1),
            )

            optimizer.zero_grad()
            loss.mean().backward()
            optimizer.step()
            total_loss += loss.detach().sum().item()
            n_examples += len(targets)
        scheduler.step()
        epoch_losses.append(total_loss / n_examples)
    return epoch_losses
