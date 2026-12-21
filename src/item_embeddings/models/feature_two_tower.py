"""Two-tower whose item vectors are built from item features, so that new items get one too.

An item's vector is the sum of a vector for its ID and a vector for each of its features
(such as category and brand), then normalized. A new item has no ID vector yet, so it is
the sum of its feature vectors alone. To make that work, training drops the ID vector at
random (`id_dropout`), so the features learn to stand in for it.

The rest is the two-tower model: a user is the mean of the unit vectors of their items, each
item has a popularity bias, and training is a sampled softmax that picks out one of the
user's items from many negatives.

`fit` needs the item features as well as the events. Studies pass them because the class
sets `uses_item_features`. `fit` returns embeddings for the training items, as other models
do. To embed items it has never seen, use `fit_model`, which returns a
`FittedFeatureTwoTower`; see `studies/new_items.py`.
"""

from collections import Counter
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from item_embeddings.data import item_sequences
from item_embeddings.embeddings import embedding_frame

UNKNOWN = 0
"""Index of the shared vector for unseen IDs and rare feature values."""


@dataclass(frozen=True, kw_only=True)
class FeatureTwoTower:
    features: tuple[str, ...] = ("category", "subcategory", "brand")
    """Columns of the items frame to build item vectors from."""
    min_feature_count: int = 5
    """Feature values on fewer training items share one "unknown" vector."""
    id_dropout: float = 0.5
    """Chance of dropping an item's ID vector in training, so features learn to stand alone."""
    n_context_items: int = 10
    """How many of the user's other items to sample, with replacement, per example."""
    embedding_dim: int = 32
    temperature: float = 0.1
    n_negatives: int = 512

    epochs: int = 30
    batch_size: int = 1024
    learning_rate: float = 0.01
    """Initial learning rate for Adam. It decays linearly to 1% of this."""
    seed: int = 0

    uses_item_features: ClassVar[bool] = True

    def fit(self, events: pl.DataFrame, items: pl.DataFrame) -> pl.DataFrame:
        """Train on `events`, and return embeddings and a bias for every item in them."""
        fitted = self.fit_model(events, items)
        item_ids = sorted(fitted.index, key=fitted.index.__getitem__)
        known = pl.DataFrame({"item_id": item_ids}).join(
            items, on="item_id", how="left", maintain_order="left"
        )
        bias = fitted.network.bias.detach()[1:].numpy() * self.temperature
        return embedding_frame(item_ids, fitted.item_vectors(known), bias - bias.mean())

    def fit_model(self, events: pl.DataFrame, items: pl.DataFrame) -> "FittedFeatureTwoTower":
        """Train on `events`. `items` must have item_id and the feature columns for every
        item in `events`."""
        sequences = item_sequences(events, "histories")
        counts = Counter(item for sequence in sequences for item in sequence)
        item_ids = sorted(counts)
        # Index 0 is the unknown ID, so known items start at 1.
        index = {item: i + 1 for i, item in enumerate(item_ids)}
        known = pl.DataFrame({"item_id": item_ids}).join(
            items, on="item_id", how="left", maintain_order="left"
        )
        vocabularies = {}
        for feature in self.features:
            values = known[feature].fill_null("Unknown").value_counts()
            common = values.filter(pl.col("count") >= self.min_feature_count)[feature]
            vocabularies[feature] = {v: i + 1 for i, v in enumerate(sorted(common))}
        fitted = FittedFeatureTwoTower(self, index, vocabularies, None)
        codes = fitted.feature_codes(known)

        generator = torch.Generator().manual_seed(self.seed)
        sampler = ExampleSampler([[index[i] for i in s] for s in sequences if len(set(s)) > 1])
        item_counts = torch.tensor([0] + [counts[item] for item in item_ids])
        network = FeatureNetwork(
            item_counts, [len(v) + 1 for v in vocabularies.values()], self, generator
        )
        train(network, sampler, codes, item_counts, self, generator)
        fitted.network = network.eval()
        return fitted


class FittedFeatureTwoTower:
    def __init__(
        self,
        settings: FeatureTwoTower,
        index: dict[object, int],
        vocabularies: dict[str, dict[object, int]],
        network: "FeatureNetwork | None",
    ) -> None:
        self.settings, self.index, self.vocabularies = settings, index, vocabularies
        self.network = network

    def feature_codes(self, items: pl.DataFrame) -> Tensor:
        """Return (items, features) indices, with 0 for unknown values."""
        columns = [
            [self.vocabularies[f].get(v, UNKNOWN) for v in items[f].to_list()]
            for f in self.settings.features
        ]
        return torch.tensor(columns, dtype=torch.long).T.reshape(len(items), len(columns))

    @torch.no_grad()
    def item_vectors(self, items: pl.DataFrame) -> np.ndarray:
        """Unit vectors for the items in `items` (item_id and features). Items unseen in
        training get vectors from their features alone."""
        ids = torch.tensor([self.index.get(i, UNKNOWN) for i in items["item_id"].to_list()])
        vectors = self.network.items(ids, self.feature_codes(items), keep_id=ids != UNKNOWN)
        return vectors.numpy()


class FeatureNetwork(nn.Module):
    def __init__(
        self,
        item_counts: Tensor,
        n_values: list[int],
        settings: FeatureTwoTower,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        dim = settings.embedding_dim
        self.ids = nn.Embedding(len(item_counts), dim)
        self.features = nn.ModuleList(nn.Embedding(n, dim) for n in n_values)
        for table in [self.ids, *self.features]:
            nn.init.normal_(table.weight, std=dim**-0.5, generator=generator)
        with torch.no_grad():
            self.ids.weight[UNKNOWN] = 0
        # Start from actual popularity, so that the vectors need not learn it first. The
        # unknown item never occurs, so give it the smallest count instead of zero.
        counts = item_counts.clone().float()
        counts[UNKNOWN] = counts[1:].min()
        self.bias = nn.Parameter((counts / counts.sum()).log())

    def items(self, ids: Tensor, codes: Tensor, keep_id: Tensor) -> Tensor:
        """Unit vectors from IDs, (..., features) codes, and whether to use each ID."""
        vector = self.ids(ids) * keep_id.unsqueeze(-1)
        for i, table in enumerate(self.features):
            vector = vector + table(codes[..., i])
        return F.normalize(vector, dim=-1)


class ExampleSampler:
    """For any event, samples other items from the same history."""

    def __init__(self, sequences: list[list[int]]) -> None:
        if not sequences:
            raise ValueError("no training examples: no history has two different items")
        lengths = torch.tensor([len(sequence) for sequence in sequences])
        self.items = torch.tensor([item for sequence in sequences for item in sequence])
        self.starts = (lengths.cumsum(0) - lengths).repeat_interleave(lengths)
        self.lengths = lengths.repeat_interleave(lengths)

    def __len__(self) -> int:
        return len(self.items)

    def context(self, events: Tensor, n_items: int, generator: torch.Generator) -> Tensor:
        """Return item indices of shape (events, n_items), never from the event itself."""
        starts = self.starts[events].unsqueeze(1)
        lengths = self.lengths[events].unsqueeze(1)
        offsets = torch.rand(len(events), n_items, generator=generator) * (lengths - 1)
        positions = starts + offsets.long()
        positions += positions >= events.unsqueeze(1)
        return self.items[positions]


def train(
    network: FeatureNetwork,
    sampler: ExampleSampler,
    codes: Tensor,
    item_counts: Tensor,
    settings: FeatureTwoTower,
    generator: torch.Generator,
) -> list[float]:
    """Train `network` in place and return the mean loss per example for each epoch."""
    # Row 0 of `codes` is the unknown item, which is never sampled.
    codes = torch.cat([torch.zeros(1, codes.shape[1], dtype=torch.long), codes])
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.01, total_iters=settings.epochs
    )
    sampling = item_counts.double().sqrt()
    sampling /= sampling.sum()
    log_expected = (sampling * settings.n_negatives).log().float()

    def embed(ids: Tensor) -> Tensor:
        keep = torch.rand(ids.shape, generator=generator) >= settings.id_dropout
        return network.items(ids, codes[ids], keep)

    epoch_losses = []
    for _ in range(settings.epochs):
        total_loss, n_examples = 0.0, 0
        for events in torch.randperm(len(sampler), generator=generator).split(settings.batch_size):
            targets = sampler.items[events]
            context = sampler.context(events, settings.n_context_items, generator)
            mask = context != targets.unsqueeze(1)
            usable = mask.any(dim=1)
            targets, context, mask = targets[usable], context[usable], mask[usable]
            negatives = torch.multinomial(
                sampling, settings.n_negatives, replacement=True, generator=generator
            )

            # Users always see their items' ID vectors, as when they are scored.
            context_vectors = network.items(context, codes[context], torch.ones_like(mask))
            users = (context_vectors * mask.unsqueeze(-1)).sum(dim=1)
            users = users / mask.sum(dim=1, keepdim=True)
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
