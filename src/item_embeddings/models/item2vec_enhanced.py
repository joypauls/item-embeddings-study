"""Enhanced Item2Vec: still skip-gram with negative sampling, with better choices.

The training signal is the same as in `item2vec`: for each pair of items, tell the true
context from random negatives, using dot products. It differs in five ways:

1. One embedding matrix. Items that occur together are pulled towards each other directly,
   rather than through a second set of context vectors that is thrown away.
2. A bias per context item. Most random pairs must score below zero, and the bias takes care
   of that and of popularity. With a single matrix, the vectors would otherwise be distorted
   to do it. The bias is only used in training.
3. Contexts are sampled from anywhere in the sequence, ignoring order. Long sequences then
   cost no more per event than short ones, so histories need no window.
4. More negatives, with a flatter distribution (exponent 0.5 rather than 0.75). Very popular
   items are then pushed away less often.
5. Adam instead of plain SGD, which needs fewer epochs and handles rare items better.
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
class EnhancedItem2Vec:
    sequences: Literal["baskets", "histories"]
    """What counts as context: items in the same basket, or in the same user's history."""
    contexts_per_event: int = 5
    """How many contexts to sample for each event in each epoch."""
    embedding_dim: int = 32
    n_negatives: int = 20
    """Negatives per pair."""
    negative_exponent: float = 0.5
    """Negatives are drawn in proportion to item count raised to this power. Higher values
    push popular items away from everything, and so recommend them less."""

    epochs: int = 10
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

        # Dropping single-item sequences leaves every remaining event with a context.
        sampler = PairSampler([[index[i] for i in s] for s in sequences if len(s) > 1])
        item_counts = torch.tensor([counts[item] for item in item_ids])
        generator = torch.Generator().manual_seed(self.seed)
        network = SharedSkipGram(len(item_ids), self.embedding_dim, generator)
        train(network, sampler, item_counts, self, generator)
        return embedding_frame(item_ids, network.embeddings.weight.detach().cpu().numpy())


class PairSampler:
    """Samples target and context items that occur in the same sequence."""

    def __init__(self, sequences: list[list[int]]) -> None:
        if not sequences:
            raise ValueError("no training pairs: every sequence has a single item")
        lengths = torch.tensor([len(sequence) for sequence in sequences])
        self.items = torch.tensor([item for sequence in sequences for item in sequence])
        # For each event, where its sequence starts in `items` and how long it is.
        self.starts = (lengths.cumsum(0) - lengths).repeat_interleave(lengths)
        self.lengths = lengths.repeat_interleave(lengths)

    def sample(self, per_event: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        """Pair each event with `per_event` random other events from its sequence.

        Pairs of an item with itself, from repeats within a sequence, are dropped.
        """
        targets = torch.arange(len(self.items)).repeat(per_event)
        starts, lengths = self.starts[targets], self.lengths[targets]
        # Pick one of the other positions, then skip over the target's own.
        offsets = (torch.rand(len(targets), generator=generator) * (lengths - 1)).long()
        contexts = starts + offsets
        contexts += contexts >= targets
        target_items, context_items = self.items[targets], self.items[contexts]
        different = target_items != context_items
        return target_items[different], context_items[different]


class SharedSkipGram(nn.Module):
    """Skip-gram with one embedding matrix for both targets and contexts, and a bias."""

    def __init__(self, n_items: int, embedding_dim: int, generator: torch.Generator) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(n_items, embedding_dim)
        bound = 0.5 / embedding_dim
        nn.init.uniform_(self.embeddings.weight, -bound, bound, generator=generator)
        self.context_bias = nn.Parameter(torch.zeros(n_items))

    def forward(self, targets: Tensor, contexts: Tensor) -> Tensor:
        """Score targets of shape (batch,) against contexts of shape (batch, n)."""
        target_vectors = self.embeddings(targets).unsqueeze(1)
        similarity = (target_vectors * self.embeddings(contexts)).sum(dim=-1)
        return similarity + self.context_bias[contexts]


def negative_sampling_loss(
    positive_logits: Tensor, negative_logits: Tensor, negative_mask: Tensor
) -> Tensor:
    """Return the loss of each pair, without reduction.

    `positive_logits` has shape (batch,). `negative_logits` and `negative_mask` have shape
    (batch, n_negatives), and negatives where the mask is False are ignored.
    """
    positive_loss = -F.logsigmoid(positive_logits)
    negative_loss = -(F.logsigmoid(-negative_logits) * negative_mask).sum(dim=1)
    return positive_loss + negative_loss


def train(
    network: SharedSkipGram,
    sampler: PairSampler,
    item_counts: Tensor,
    settings: EnhancedItem2Vec,
    generator: torch.Generator,
) -> list[float]:
    """Train `network` in place and return the mean loss per pair for each epoch.

    All sampling uses `generator` on the CPU, so every device sees the same batches.
    """
    device = torch.device(settings.device)
    network.to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.01, total_iters=settings.epochs
    )
    negative_weights = item_counts.double() ** settings.negative_exponent

    epoch_losses = []
    for _ in range(settings.epochs):
        targets, contexts = sampler.sample(settings.contexts_per_event, generator)
        total_loss = torch.zeros((), device=device)
        for batch in torch.randperm(len(targets), generator=generator).split(settings.batch_size):
            batch_targets = targets[batch].to(device)
            batch_contexts = contexts[batch].to(device).unsqueeze(1)
            negatives = (
                torch.multinomial(
                    negative_weights,
                    len(batch) * settings.n_negatives,
                    replacement=True,
                    generator=generator,
                )
                .view(len(batch), settings.n_negatives)
                .to(device)
            )
            loss = negative_sampling_loss(
                positive_logits=network(batch_targets, batch_contexts).squeeze(1),
                negative_logits=network(batch_targets, negatives),
                # Ignore negatives that are the pair's own target or context.
                negative_mask=(negatives != batch_targets.unsqueeze(1))
                & (negatives != batch_contexts),
            )

            optimizer.zero_grad()
            loss.mean().backward()
            optimizer.step()
            total_loss += loss.detach().sum()
        scheduler.step()
        epoch_losses.append(total_loss.item() / len(targets))
    return epoch_losses
