"""Two-tower for complements: separate vectors for an item in a cart and as a suggestion.

Two-tower gives each item one vector, used both to describe a cart and to score the item as
a candidate. That pulls items bought together toward each other, so neighbors end up alike
(three yogurts) more than complementary (chips and salsa). Here each item has two vectors:

- a cart vector, used when the item is in the cart or history that describes the user;
- a "goes with" vector, used when the item is a candidate to suggest.

Chips can then point toward salsa without the two looking alike. Everything else matches
`two_tower.py`: a user is the mean of their items' cart vectors, each item has a popularity
bias, and the loss is a sampled softmax. It trains on baskets by default.

`fit` returns the "goes with" vectors as the embeddings, with the bias, and the cart vectors
in the `context` column. It also returns user vectors, built from cart vectors.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from item_embeddings.data import item_sequences
from item_embeddings.embeddings import UserAndItemEmbeddings, embedding_frame


@dataclass(frozen=True, kw_only=True)
class ComplementTwoTower:
    sequences: Literal["baskets", "histories"] = "baskets"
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

    def fit(self, events: pl.DataFrame) -> UserAndItemEmbeddings:
        sequences = item_sequences(events, self.sequences)
        counts = Counter(item for sequence in sequences for item in sequence)
        item_ids = sorted(counts)
        index = {item: i for i, item in enumerate(item_ids)}

        # An example needs a target and at least one different item to predict it from.
        sampler = ExampleSampler([[index[i] for i in s] for s in sequences if len(set(s)) > 1])
        item_counts = torch.tensor([counts[item] for item in item_ids])
        generator = torch.Generator().manual_seed(self.seed)
        network = ComplementNetwork(item_counts, self.embedding_dim, self.temperature, generator)
        train(network, sampler, item_counts, self, generator)

        # Training scores are cosine / temperature + bias. Users of the embeddings add the
        # bias to the cosine itself, so put it on that scale.
        bias = network.bias.detach().cpu().numpy() * self.temperature
        cart = F.normalize(network.embeddings.weight.detach().cpu(), dim=-1).numpy()
        # Each user is the mean cart vector of their events, repeats included.
        rows = events["item_id"].replace_strict(item_ids, range(len(item_ids))).to_numpy()
        users = (
            pl.DataFrame({"user_id": events["user_id"], "row": rows})
            .group_by("user_id")
            .agg(pl.col("row"))
            .sort("user_id")
        )
        user_vectors = np.stack([cart[r].mean(axis=0) for r in users["row"].to_list()])
        return UserAndItemEmbeddings(
            items=embedding_frame(
                item_ids,
                network.targets.weight.detach().cpu().numpy(),
                bias - bias.mean(),
                context=network.embeddings.weight.detach().cpu().numpy(),
            ),
            users=pl.DataFrame({"user_id": users["user_id"], "embedding": user_vectors}),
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


class ComplementNetwork(nn.Module):
    def __init__(
        self,
        item_counts: Tensor,
        embedding_dim: int,
        temperature: float,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        # Cart vectors describe the user; "goes with" vectors score candidates.
        self.embeddings = nn.Embedding(len(item_counts), embedding_dim)
        self.targets = nn.Embedding(len(item_counts), embedding_dim)
        for table in (self.embeddings, self.targets):
            nn.init.normal_(table.weight, std=embedding_dim**-0.5, generator=generator)
        # Start from actual popularity, so that the vectors need not learn it first.
        self.bias = nn.Parameter((item_counts / item_counts.sum()).log())

    def users(self, context: Tensor, mask: Tensor) -> Tensor:
        """Average the unit vectors of (batch, n) context items where the mask is True."""
        vectors = F.normalize(self.embeddings(context), dim=-1) * mask.unsqueeze(-1)
        return vectors.sum(dim=1) / mask.sum(dim=1, keepdim=True)

    def items(self, items: Tensor) -> tuple[Tensor, Tensor]:
        """Return the unit "goes with" vector and bias of each item, as a candidate."""
        return F.normalize(self.targets(items), dim=-1), self.bias[items]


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
    network: ComplementNetwork,
    sampler: ExampleSampler,
    item_counts: Tensor,
    settings: ComplementTwoTower,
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
