"""Two-tower retrieval: learn item vectors by predicting what a user interacts with.

This leaves Item2Vec behind. Instead of asking which items occur near each other, it trains
on the task itself: given some of a user's items, pick out another one of theirs.

- The user tower is the mean of the unit vectors of the user's items. That is also how
  studies represent users, so training matches use. Because it has no parameters of its
  own, it works for new users without retraining.
- The item tower is the item's unit vector plus a bias. The bias learns how popular the item
  is, so that the vectors are free to describe what it is like.
- The loss is a sampled softmax, as in contrastive learning: the right item has to beat many
  negatives at once. Correcting for how often each negative is drawn keeps the bias honest.

To go further, replace the mean with a learned encoder such as attention, or build the item
vector from features so that new items work too.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Literal

import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from item_embeddings.data import item_sequences
from item_embeddings.embeddings import embedding_frame


@dataclass(frozen=True, kw_only=True)
class TwoTower:
    sequences: Literal["baskets", "histories"] = "histories"
    """Which items describe a user: their whole history, or only one basket at a time."""
    n_context_items: int = 10
    """How many of the user's other items to sample, with replacement, per example."""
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

    def fit(self, events: pl.DataFrame) -> pl.DataFrame:
        sequences = item_sequences(events, self.sequences)
        counts = Counter(item for sequence in sequences for item in sequence)
        item_ids = sorted(counts)
        index = {item: i for i, item in enumerate(item_ids)}

        # An example needs a target and at least one different item to predict it from.
        sampler = ExampleSampler([[index[i] for i in s] for s in sequences if len(set(s)) > 1])
        item_counts = torch.tensor([counts[item] for item in item_ids])
        generator = torch.Generator().manual_seed(self.seed)
        network = TwoTowerNetwork(item_counts, self.embedding_dim, self.temperature, generator)
        train(network, sampler, item_counts, self, generator)

        # Training scores are cosine / temperature + bias. Users of the embeddings add the
        # bias to the cosine itself, so put it on that scale.
        bias = network.bias.detach().cpu().numpy() * self.temperature
        return embedding_frame(
            item_ids, network.embeddings.weight.detach().cpu().numpy(), bias - bias.mean()
        )


class ExampleSampler:
    """For any event, samples other items from the same sequence."""

    def __init__(self, sequences: list[list[int]]) -> None:
        if not sequences:
            raise ValueError("no training examples: no sequence has two different items")
        lengths = torch.tensor([len(sequence) for sequence in sequences])
        self.items = torch.tensor([item for sequence in sequences for item in sequence])
        # For each event, where its sequence starts in `items` and how long it is.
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


class TwoTowerNetwork(nn.Module):
    def __init__(
        self,
        item_counts: Tensor,
        embedding_dim: int,
        temperature: float,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.embeddings = nn.Embedding(len(item_counts), embedding_dim)
        nn.init.normal_(self.embeddings.weight, std=embedding_dim**-0.5, generator=generator)
        # Start from actual popularity, so that the vectors need not learn it first.
        self.bias = nn.Parameter((item_counts / item_counts.sum()).log())

    def users(self, context: Tensor, mask: Tensor) -> Tensor:
        """Average the unit vectors of (batch, n) context items where the mask is True."""
        vectors = F.normalize(self.embeddings(context), dim=-1) * mask.unsqueeze(-1)
        return vectors.sum(dim=1) / mask.sum(dim=1, keepdim=True)

    def items(self, items: Tensor) -> tuple[Tensor, Tensor]:
        """Return the unit vector and bias of each item."""
        return F.normalize(self.embeddings(items), dim=-1), self.bias[items]


def sampled_softmax_loss(
    positive_logits: Tensor, negative_logits: Tensor, negative_mask: Tensor
) -> Tensor:
    """Return the cross-entropy of picking the positive over the negatives, per example.

    `positive_logits` has shape (batch,). `negative_logits` and `negative_mask` have shape
    (batch, n_negatives), and negatives where the mask is False are ignored.
    """
    negative_logits = negative_logits.masked_fill(~negative_mask, -torch.inf)
    logits = torch.cat([positive_logits.unsqueeze(1), negative_logits], dim=1)
    return torch.logsumexp(logits, dim=1) - positive_logits


def train(
    network: TwoTowerNetwork,
    sampler: ExampleSampler,
    item_counts: Tensor,
    settings: TwoTower,
    generator: torch.Generator,
) -> list[float]:
    """Train `network` in place and return the mean loss per example for each epoch.

    All sampling uses `generator` on the CPU, so every device sees the same batches.
    """
    device = torch.device(settings.device)
    network.to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.01, total_iters=settings.epochs
    )
    # Draw negatives by the square root of popularity, to see both common and rare items.
    sampling = item_counts.double().sqrt()
    sampling /= sampling.sum()
    # Expected draws per batch. Subtracting the log undoes the effect of uneven sampling.
    log_expected = (sampling * settings.n_negatives).log().float().to(device)

    epoch_losses = []
    for _ in range(settings.epochs):
        total_loss, n_examples = torch.zeros((), device=device), 0
        for events in torch.randperm(len(sampler), generator=generator).split(settings.batch_size):
            targets = sampler.items[events]
            context = sampler.context(events, settings.n_context_items, generator)
            # Never predict an item from itself, and drop examples with nothing else left.
            mask = context != targets.unsqueeze(1)
            usable = mask.any(dim=1)
            targets, context, mask = (x[usable].to(device) for x in (targets, context, mask))
            negatives = torch.multinomial(
                sampling, settings.n_negatives, replacement=True, generator=generator
            ).to(device)

            users = network.users(context, mask)
            target_vectors, target_bias = network.items(targets)
            negative_vectors, negative_bias = network.items(negatives)
            positive_logits = (users * target_vectors).sum(dim=-1) / network.temperature
            negative_logits = users @ negative_vectors.T / network.temperature
            loss = sampled_softmax_loss(
                positive_logits + target_bias,
                negative_logits + negative_bias - log_expected[negatives],
                negatives != targets.unsqueeze(1),
            )

            optimizer.zero_grad()
            loss.mean().backward()
            optimizer.step()
            total_loss += loss.detach().sum()
            n_examples += len(targets)
        scheduler.step()
        epoch_losses.append(total_loss.item() / n_examples)
    return epoch_losses
