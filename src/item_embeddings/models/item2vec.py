"""Item2Vec: skip-gram with negative sampling over item sequences.

This is the canonical implementation and the starting point for variations. Read it from
top to bottom: settings, pair generation, negative sampling, network, loss, training loop.
Everything after `fit` works with item indices (0 to n_items - 1) rather than item IDs.

Training follows word2vec: plain SGD with a linearly decaying learning rate that applies
per pair. Unlike word2vec, pairs are shuffled and updated in batches, frequent items are
not subsampled, and windows have a fixed size.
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
from item_embeddings.embeddings import embedding_frame


@dataclass(frozen=True, kw_only=True)
class Item2Vec:
    sequences: Literal["baskets", "histories"]
    """What counts as context, which depends on your data, so there is no default:

    - "baskets": every other item in the same basket. Needs `basket_id`.
    - "histories": nearby items in the user's history, up to `window` away. Works for any
      data.
    """
    window: int = 5
    """Context items on each side. Only used for histories."""
    embedding_dim: int = 32
    n_negatives: int = 5
    negative_exponent: float = 0.75
    """Negatives are drawn in proportion to item count raised to this power."""

    epochs: int = 20
    batch_size: int = 256
    """Pairs per update. Gradients are summed, so batches that are large relative to the
    vocabulary take large steps and can diverge. With 500 items and the default learning
    rate, 1024 trained well and 4096 did not."""
    learning_rate: float = 0.025
    """Initial learning rate per pair."""
    min_learning_rate: float = 0.0001
    """Learning rate reached at the end of training."""
    device: str = "cpu"
    seed: int = 0

    def fit(self, events: pl.DataFrame) -> pl.DataFrame:
        sequences = item_sequences(events, self.sequences)
        counts = Counter(item for sequence in sequences for item in sequence)
        item_ids = sorted(counts)
        index = {item: i for i, item in enumerate(item_ids)}

        targets, contexts = positive_pairs(
            [[index[item] for item in sequence] for sequence in sequences],
            window=None if self.sequences == "baskets" else self.window,
        )
        sampler = NegativeSampler(
            torch.tensor([counts[item] for item in item_ids]), self.negative_exponent
        )
        generator = torch.Generator().manual_seed(self.seed)
        network = SkipGram(len(item_ids), self.embedding_dim, generator)
        train(network, targets, contexts, sampler, self, generator)
        return embedding_frame(item_ids, network.target_embeddings.weight.detach().cpu().numpy())


def positive_pairs(sequences: list[list[int]], window: int | None) -> tuple[Tensor, Tensor]:
    """Return aligned tensors of target and context items.

    Each position is paired with every other position at most `window` away in the same
    sequence, or with all others if `window` is None. Pairs appear in both directions. An
    item that repeats within a sequence can be paired with itself.
    """
    targets = [np.empty(0, dtype=np.int64)]
    contexts = [np.empty(0, dtype=np.int64)]
    for sequence in sequences:
        items = np.array(sequence, dtype=np.int64)
        positions = np.arange(len(items))
        distance = np.abs(positions[:, None] - positions[None, :])
        in_context = distance > 0
        if window is not None:
            in_context &= distance <= window
        target_positions, context_positions = np.nonzero(in_context)
        targets.append(items[target_positions])
        contexts.append(items[context_positions])
    return torch.from_numpy(np.concatenate(targets)), torch.from_numpy(np.concatenate(contexts))


class NegativeSampler:
    """Draws items with probability proportional to count ** exponent."""

    def __init__(self, item_counts: Tensor, exponent: float) -> None:
        weights = item_counts.double() ** exponent
        self.probabilities = weights / weights.sum()

    def sample(self, n_pairs: int, n_negatives: int, generator: torch.Generator) -> Tensor:
        """Return item indices of shape (n_pairs, n_negatives), drawn with replacement."""
        draws = torch.multinomial(
            self.probabilities, n_pairs * n_negatives, replacement=True, generator=generator
        )
        return draws.view(n_pairs, n_negatives)


class SkipGram(nn.Module):
    """Separate target and context embeddings, scored by dot product."""

    def __init__(self, n_items: int, embedding_dim: int, generator: torch.Generator) -> None:
        super().__init__()
        self.target_embeddings = nn.Embedding(n_items, embedding_dim)
        self.context_embeddings = nn.Embedding(n_items, embedding_dim)
        # Standard word2vec initialization.
        bound = 0.5 / embedding_dim
        nn.init.uniform_(self.target_embeddings.weight, -bound, bound, generator=generator)
        nn.init.zeros_(self.context_embeddings.weight)

    def forward(self, targets: Tensor, contexts: Tensor) -> Tensor:
        """Score targets of shape (batch,) against contexts of shape (batch, n).

        Returns logits of shape (batch, n).
        """
        target_vectors = self.target_embeddings(targets).unsqueeze(1)
        return (target_vectors * self.context_embeddings(contexts)).sum(dim=-1)


def negative_sampling_loss(
    positive_logits: Tensor, negative_logits: Tensor, negative_mask: Tensor
) -> Tensor:
    """Return the loss of each pair, without reduction, so that pairs can be weighted.

    `positive_logits` has shape (batch,). `negative_logits` and `negative_mask` have shape
    (batch, n_negatives), and negatives where the mask is False are ignored.
    """
    # logsigmoid stays finite where log(sigmoid(x)) would underflow to log(0).
    positive_loss = -F.logsigmoid(positive_logits)
    negative_loss = -(F.logsigmoid(-negative_logits) * negative_mask).sum(dim=1)
    return positive_loss + negative_loss


def train(
    network: SkipGram,
    targets: Tensor,
    contexts: Tensor,
    sampler: NegativeSampler,
    settings: Item2Vec,
    generator: torch.Generator,
) -> list[float]:
    """Train `network` in place and return the mean loss per pair for each epoch.

    Shuffling and sampling use `generator` on the CPU, so every device sees the same
    batches. Only the batches and the network are moved to the device.
    """
    n_pairs = len(targets)
    if n_pairs == 0:
        raise ValueError("no training pairs: every sequence has a single item")
    device = torch.device(settings.device)
    network.to(device)
    optimizer = torch.optim.SGD(network.parameters(), lr=settings.learning_rate)
    steps_per_epoch = -(-n_pairs // settings.batch_size)  # Ceiling division.
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=settings.min_learning_rate / settings.learning_rate,
        total_iters=settings.epochs * steps_per_epoch,
    )

    epoch_losses = []
    for _ in range(settings.epochs):
        total_loss = torch.zeros((), device=device)
        for batch in torch.randperm(n_pairs, generator=generator).split(settings.batch_size):
            negatives = sampler.sample(len(batch), settings.n_negatives, generator).to(device)
            batch_targets = targets[batch].to(device)
            batch_contexts = contexts[batch].to(device).unsqueeze(1)

            loss = negative_sampling_loss(
                positive_logits=network(batch_targets, batch_contexts).squeeze(1),
                negative_logits=network(batch_targets, negatives),
                # Skip negatives that are the true context item, as word2vec does.
                negative_mask=negatives != batch_contexts,
            ).sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.detach()
        epoch_losses.append(total_loss.item() / n_pairs)
    return epoch_losses
