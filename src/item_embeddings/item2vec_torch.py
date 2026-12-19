"""PyTorch implementation of vanilla Item2Vec.

Pair generation, negative sampling, the model, the loss, and the training loop are
independent pieces, and `train_torch` wires them together. Everything except
`train_torch` works with item indices (0 to n_items - 1) rather than item IDs.

Training follows word2vec, and so Gensim: plain SGD with a linearly decaying learning
rate that applies per pair. The difference is that the pairs in a batch are updated
together rather than one at a time, and are shuffled across sequences.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from item_embeddings.corpus import Corpus
from item_embeddings.embeddings import embedding_frame
from item_embeddings.item2vec import Item2VecConfig, build_corpus


@dataclass(frozen=True, kw_only=True)
class TorchTrainingConfig:
    """Training settings specific to the PyTorch implementation."""

    batch_size: int = 256
    """Pairs per update. Gradients are summed, so batches that are large relative to the
    vocabulary take large steps and can diverge. With 500 items and the default learning
    rate, 1024 trained well and 4096 did not."""
    learning_rate: float = 0.025
    """Initial learning rate per pair."""
    min_learning_rate: float = 0.0001
    """Learning rate reached at the end of training."""
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not 0 < self.min_learning_rate <= self.learning_rate:
            raise ValueError("learning rates must satisfy 0 < min_learning_rate <= learning_rate")


def positive_pairs(corpus: Corpus, window: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned arrays of target and context items.

    Each position is paired with every other position at most `window` away in the same
    sequence, or with all others if `window` is None. Pairs appear in both directions. An
    item that repeats within a sequence can be paired with itself, as in Gensim.
    """
    targets = [np.empty(0, dtype=np.int64)]
    contexts = [np.empty(0, dtype=np.int64)]
    for sequence in corpus:
        items = np.array(sequence, dtype=np.int64)
        positions = np.arange(len(items))
        distance = np.abs(positions[:, None] - positions[None, :])
        in_context = distance > 0
        if window is not None:
            in_context &= distance <= window
        target_positions, context_positions = np.nonzero(in_context)
        targets.append(items[target_positions])
        contexts.append(items[context_positions])
    return np.concatenate(targets), np.concatenate(contexts)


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
    """Return the loss of each pair, without reduction.

    `positive_logits` has shape (batch,). `negative_logits` and `negative_mask` have shape
    (batch, n_negatives), and negatives where the mask is False are ignored.
    """
    # logsigmoid stays finite where log(sigmoid(x)) would underflow to log(0).
    positive_loss = -F.logsigmoid(positive_logits)
    negative_loss = -(F.logsigmoid(-negative_logits) * negative_mask).sum(dim=1)
    return positive_loss + negative_loss


def train(
    model: SkipGram,
    targets: Tensor,
    contexts: Tensor,
    sampler: NegativeSampler,
    *,
    n_negatives: int,
    epochs: int,
    training: TorchTrainingConfig,
    generator: torch.Generator,
) -> list[float]:
    """Train `model` in place and return the mean loss per pair for each epoch.

    Shuffling and sampling use `generator` on the CPU, so every device sees the same
    batches. Only the batches and the model are moved to `training.device`.
    """
    n_pairs = len(targets)
    if n_pairs == 0:
        raise ValueError("no positive pairs to train on")
    device = torch.device(training.device)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=training.learning_rate)
    n_steps = epochs * -(-n_pairs // training.batch_size)  # Ceiling division.
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=training.min_learning_rate / training.learning_rate,
        total_iters=n_steps,
    )

    epoch_losses = []
    for _ in range(epochs):
        total_loss = torch.zeros((), device=device)
        for batch in torch.randperm(n_pairs, generator=generator).split(training.batch_size):
            negatives = sampler.sample(len(batch), n_negatives, generator).to(device)
            batch_targets = targets[batch].to(device)
            batch_contexts = contexts[batch].to(device).unsqueeze(1)

            loss = negative_sampling_loss(
                positive_logits=model(batch_targets, batch_contexts).squeeze(1),
                negative_logits=model(batch_targets, negatives),
                # As in Gensim, skip negatives that are the true context item.
                negative_mask=negatives != batch_contexts,
            ).sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.detach()
        epoch_losses.append(total_loss.item() / n_pairs)
    return epoch_losses


def extract_embeddings(model: SkipGram, item_ids: np.ndarray) -> pl.DataFrame:
    """Return the target embeddings as an embeddings frame. Row i belongs to `item_ids[i]`."""
    return embedding_frame(item_ids, model.target_embeddings.weight.detach().cpu().numpy())


def train_torch(
    train_events: pl.DataFrame,
    config: Item2VecConfig,
    training: TorchTrainingConfig | None = None,
) -> pl.DataFrame:
    """Train on `train_events` only and return an embeddings frame (see `embeddings`).

    The PyTorch counterpart of `item2vec.train_gensim`, with the same corpus and vocabulary.
    """
    corpus = build_corpus(train_events, config)
    item_ids, item_counts = np.unique(np.concatenate(corpus), return_counts=True)
    target_ids, context_ids = positive_pairs(corpus, config.window)

    generator = torch.Generator().manual_seed(config.seed)
    model = SkipGram(len(item_ids), config.embedding_dim, generator)
    train(
        model,
        # item_ids is sorted, so this maps each ID to its index.
        torch.from_numpy(np.searchsorted(item_ids, target_ids)),
        torch.from_numpy(np.searchsorted(item_ids, context_ids)),
        NegativeSampler(torch.from_numpy(item_counts), config.negative_exponent),
        n_negatives=config.n_negatives,
        epochs=config.epochs,
        training=training or TorchTrainingConfig(),
        generator=generator,
    )
    return extract_embeddings(model, item_ids)
