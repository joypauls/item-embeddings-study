"""Two-tower with feature-based items and a recency-weighted user.

This combines the two best variations of two-tower so far:

- Items, as in `feature_two_tower.py`: the sum of a vector for the item's ID and a vector for
  each of its features (such as category and brand), then normalized. Training drops the ID
  vector at random, so that the features learn to stand alone. Each item has a popularity
  bias.
- Users, as in `recent_two_tower.py`: a weighted mean of the unit vectors of their latest
  `n_recent` items, with weights halving every `half_life` items back. Training predicts each
  item from the items before it.

The loss is the sampled softmax used by the other two-tower models.
"""

from collections import Counter
from dataclasses import dataclass
from typing import ClassVar

import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from item_embeddings.data import item_sequences
from item_embeddings.embeddings import UserAndItemEmbeddings, embedding_frame

UNKNOWN = 0
"""Index of the shared vector for rare feature values."""


@dataclass(frozen=True, kw_only=True)
class RecentFeatureTwoTower:
    features: tuple[str, ...] = ("category", "subcategory", "brand")
    """Columns of the items frame to build item vectors from."""
    min_feature_count: int = 5
    """Feature values on fewer training items share one "unknown" vector."""
    id_dropout: float = 0.5
    """Chance of dropping an item's ID vector in training, so features learn to stand alone."""
    n_recent: int = 20
    """How many of the user's latest items make up the user vector."""
    half_life: float = 5.0
    """How many items back an item's weight halves."""
    embedding_dim: int = 32
    temperature: float = 0.1
    n_negatives: int = 512

    epochs: int = 30
    batch_size: int = 1024
    learning_rate: float = 0.01
    """Initial learning rate for Adam. It decays linearly to 1% of this."""
    seed: int = 0

    uses_item_features: ClassVar[bool] = True

    def fit(self, events: pl.DataFrame, items: pl.DataFrame) -> UserAndItemEmbeddings:
        histories = item_sequences(events, "histories")  # Ordered by user ID.
        user_ids = events["user_id"].unique().sort()
        counts = Counter(item for history in histories for item in history)
        item_ids = sorted(counts)
        index = {item: i for i, item in enumerate(item_ids)}
        histories = [[index[item] for item in history] for history in histories]
        item_counts = torch.tensor([counts[item] for item in item_ids])

        known = pl.DataFrame({"item_id": item_ids}).join(
            items, on="item_id", how="left", maintain_order="left"
        )
        columns = []
        n_values = []
        for feature in self.features:
            values = known[feature].fill_null("Unknown")
            frequent = values.value_counts().filter(pl.col("count") >= self.min_feature_count)
            vocabulary = {v: i + 1 for i, v in enumerate(sorted(frequent[feature]))}
            columns.append([vocabulary.get(v, UNKNOWN) for v in values.to_list()])
            n_values.append(len(vocabulary) + 1)
        codes = torch.tensor(columns, dtype=torch.long).T.reshape(len(item_ids), len(columns))

        generator = torch.Generator().manual_seed(self.seed)
        network = Network(item_counts, codes, n_values, self, generator)
        train(network, histories, item_counts, self, generator)

        with torch.no_grad():
            history = History(histories)
            last = torch.tensor([len(h) for h in histories]).cumsum(0)
            context, weights = history.recent(last, self.n_recent, self.half_life)
            users = network.users(context, weights)
            item_vectors = network.items(torch.arange(len(item_ids)))
        bias = network.bias.detach().numpy() * self.temperature
        return UserAndItemEmbeddings(
            items=embedding_frame(item_ids, item_vectors.numpy(), bias - bias.mean()),
            users=pl.DataFrame({"user_id": user_ids, "embedding": users.numpy()}),
        )


class History:
    """All histories laid end to end, for looking up the items before any position."""

    def __init__(self, histories: list[list[int]]) -> None:
        lengths = torch.tensor([len(h) for h in histories])
        self.items = torch.tensor([item for h in histories for item in h])
        self.starts = (lengths.cumsum(0) - lengths).repeat_interleave(lengths)
        # Every event that has an item before it, which is what training predicts.
        self.targets = torch.nonzero(torch.arange(len(self.items)) > self.starts).squeeze(1)

    def recent(self, ends: Tensor, n: int, half_life: float) -> tuple[Tensor, Tensor]:
        """Return the (up to) `n` items before each position in `ends`, newest first, with
        their weights. Positions outside the history get weight 0."""
        # Look up the item before each end, so that one past the end of a history belongs
        # to that history and not the next one.
        starts = self.starts[ends - 1]
        back = torch.arange(1, n + 1)
        positions = ends.unsqueeze(1) - back
        valid = positions >= starts.unsqueeze(1)
        weights = 0.5 ** ((back - 1) / half_life) * valid
        return self.items[positions.clamp(min=0)], weights


class Network(nn.Module):
    def __init__(
        self,
        item_counts: Tensor,
        codes: Tensor,
        n_values: list[int],
        settings: RecentFeatureTwoTower,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        dim = settings.embedding_dim
        self.codes = codes
        self.ids = nn.Embedding(len(item_counts), dim)
        self.features = nn.ModuleList(nn.Embedding(n, dim) for n in n_values)
        for table in [self.ids, *self.features]:
            nn.init.normal_(table.weight, std=dim**-0.5, generator=generator)
        # Start from actual popularity, so that the vectors need not learn it first.
        self.bias = nn.Parameter((item_counts / item_counts.sum()).log())

    def items(self, items: Tensor, keep_id: Tensor | None = None) -> Tensor:
        """Unit vectors of `items`, dropping the ID vector where `keep_id` is False."""
        vector = self.ids(items)
        if keep_id is not None:
            vector = vector * keep_id.unsqueeze(-1)
        codes = self.codes[items]
        for i, table in enumerate(self.features):
            vector = vector + table(codes[..., i])
        return F.normalize(vector, dim=-1)

    def users(self, context: Tensor, weights: Tensor) -> Tensor:
        """Return the weighted mean of the unit vectors of (batch, n) context items."""
        weights = weights / weights.sum(dim=1, keepdim=True)
        return (self.items(context) * weights.unsqueeze(-1)).sum(dim=1)


def train(
    network: Network,
    histories: list[list[int]],
    item_counts: Tensor,
    settings: RecentFeatureTwoTower,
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
    sampling = item_counts.double().sqrt()
    sampling /= sampling.sum()
    log_expected = (sampling * settings.n_negatives).log().float()

    def embed(items: Tensor) -> Tensor:
        keep = torch.rand(items.shape, generator=generator) >= settings.id_dropout
        return network.items(items, keep)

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

            # Users always see their items' ID vectors, as when they are scored.
            users = network.users(context, weights)
            positive_logits = (users * embed(targets)).sum(dim=-1) / settings.temperature
            positive_logits = positive_logits + network.bias[targets]
            negative_logits = users @ embed(negatives).T / settings.temperature
            negative_logits = negative_logits + network.bias[negatives] - log_expected[negatives]
            negative_logits = negative_logits.masked_fill(
                negatives == targets.unsqueeze(1), -torch.inf
            )
            logits = torch.cat([positive_logits.unsqueeze(1), negative_logits], dim=1)
            loss = torch.logsumexp(logits, dim=1) - positive_logits

            optimizer.zero_grad()
            loss.mean().backward()
            optimizer.step()
            total_loss += loss.detach().sum().item()
            n_examples += len(targets)
        scheduler.step()
        epoch_losses.append(total_loss / n_examples)
    return epoch_losses
