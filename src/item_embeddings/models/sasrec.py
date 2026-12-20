"""SASRec: a transformer reads a user's recent items, in order, to predict the next one.

Based on Kang and McAuley (2018), "Self-Attentive Sequential Recommendation". The item side
matches `two_tower`: unit vectors plus a popularity bias, trained with a sampled softmax. The
difference is the user side. Instead of averaging the user's items, a small causal
transformer reads them in order, so it can learn which past items and how recent ones matter.

Because the user encoder is learned, `fit` returns a vector for every training user as well
as the item embeddings. A user's vector comes from their last `max_length` training items.

Training predicts every item in a history from the items before it. Each step takes random
windows of up to `max_length` items from random users, with longer histories picked more
often. Training runs for `epochs` passes over the windows, but never fewer than `min_steps`
steps: small datasets otherwise get too few updates and the model only learns popularity.
Positions count back from the most recent item, so "last" always means the same.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from item_embeddings.data import item_sequences
from item_embeddings.embeddings import UserAndItemEmbeddings, embedding_frame

PADDING = 0
"""Item index 0 marks empty positions. Real items are numbered from 1."""


@dataclass(frozen=True, kw_only=True)
class SASRec:
    max_length: int = 50
    """How many of a user's most recent items the transformer reads."""
    embedding_dim: int = 32
    n_layers: int = 2
    n_heads: int = 2
    dropout: float = 0.2
    temperature: float = 0.1
    """Lower values focus training on the negatives most similar to the user."""
    n_negatives: int = 512
    """Negatives per batch, shared by all of its predictions."""

    epochs: int = 30
    """Passes over the training windows, about one window per `max_length` events."""
    min_steps: int = 10_000
    """Fewest optimizer steps, whatever the size of the data."""
    batch_size: int = 64
    """Windows per step."""
    learning_rate: float = 0.003
    """Initial learning rate for Adam. It decays linearly to 1% of this over training."""
    device: str = "cpu"
    seed: int = 0

    def fit(self, events: pl.DataFrame) -> UserAndItemEmbeddings:
        histories = item_sequences(events, "histories")  # Ordered by user ID.
        user_ids = events["user_id"].unique().sort()
        counts = Counter(item for history in histories for item in history)
        item_ids = sorted(counts)
        index = {item: i + 1 for i, item in enumerate(item_ids)}
        histories = [[index[item] for item in history] for history in histories]
        item_counts = torch.tensor([counts[item] for item in item_ids])

        device = torch.device(self.device)
        # Seed PyTorch's global generator too, which layer initialization and dropout use,
        # without changing it for the caller.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            generator = torch.Generator().manual_seed(self.seed)
            network = SASRecNetwork(item_counts, self).to(device)
            train(network, histories, item_counts, self, generator)
            users = encode_users(network, histories, self)

        item_vectors, bias = network.item_vectors(torch.arange(1, len(item_ids) + 1, device=device))
        # Training scores are cosine / temperature + bias. Users of the embeddings add the
        # bias to the cosine itself, so put it on that scale.
        bias = bias.detach().cpu().numpy() * self.temperature
        return UserAndItemEmbeddings(
            items=embedding_frame(
                item_ids, item_vectors.detach().cpu().numpy(), bias - bias.mean()
            ),
            users=pl.DataFrame({"user_id": user_ids, "embedding": users}),
        )


class SASRecNetwork(nn.Module):
    def __init__(self, item_counts: Tensor, settings: SASRec) -> None:
        super().__init__()
        dim = settings.embedding_dim
        self.temperature = settings.temperature
        self.items = nn.Embedding(len(item_counts) + 1, dim, padding_idx=PADDING)
        nn.init.normal_(self.items.weight, std=dim**-0.5)
        with torch.no_grad():
            self.items.weight[PADDING] = 0
        self.positions = nn.Embedding(settings.max_length, dim)
        layer = nn.TransformerEncoderLayer(
            dim,
            settings.n_heads,
            dim_feedforward=4 * dim,
            dropout=settings.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, settings.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        # Start from actual popularity, so that the vectors need not learn it first.
        log_frequency = (item_counts / item_counts.sum()).log()
        self.bias = nn.Parameter(torch.cat([torch.zeros(1), log_frequency]))

    def forward(self, sequences: Tensor) -> Tensor:
        """Encode left-padded sequences of shape (batch, length).

        Returns a unit vector per position, shape (batch, length, dim). Each position only
        sees the items up to and including itself.
        """
        length = sequences.shape[1]
        # Distance from the most recent position: 0 for the last item.
        distance = torch.arange(length - 1, -1, -1, device=sequences.device)
        hidden = self.items(sequences) + self.positions(distance)
        causal = nn.Transformer.generate_square_subsequent_mask(length, device=sequences.device)
        # Padding is not masked out: it holds no information, and masking it would leave the
        # first positions of short sequences with nothing to attend to.
        hidden = self.encoder(hidden, mask=causal, is_causal=True)
        return F.normalize(self.norm(hidden), dim=-1)

    def item_vectors(self, items: Tensor) -> tuple[Tensor, Tensor]:
        """Return the unit vector and bias of each item."""
        return F.normalize(self.items(items), dim=-1), self.bias[items]


class WindowSampler:
    """Samples windows of consecutive items from histories, for next-item prediction."""

    def __init__(self, histories: list[list[int]], max_length: int) -> None:
        # A window predicts its items 2 to n from the items before them, so it needs two.
        self.histories = [history for history in histories if len(history) > 1]
        if not self.histories:
            raise ValueError("no training examples: every history has a single item")
        self.max_length = max_length
        # Longer histories are picked more often: about once per `max_length` predictions.
        lengths = torch.tensor([len(history) - 1 for history in self.histories])
        self.weights = (lengths + max_length - 1).div(max_length, rounding_mode="floor").double()
        self.n_windows = int(self.weights.sum())

    def sample(self, n: int, generator: torch.Generator) -> list[list[int]]:
        """Return `n` windows of 2 to `max_length + 1` items."""
        picks = torch.multinomial(self.weights, n, replacement=True, generator=generator)
        windows = []
        for pick in picks.tolist():
            history = self.histories[pick]
            end = int(torch.randint(2, len(history) + 1, (1,), generator=generator))
            windows.append(history[max(0, end - self.max_length - 1) : end])
        return windows


def left_pad(sequences: list[list[int]], device: torch.device) -> Tensor:
    """Stack sequences into one tensor, padding them on the left to the longest."""
    length = max(len(sequence) for sequence in sequences)
    padded = torch.full((len(sequences), length), PADDING, dtype=torch.long)
    for row, sequence in enumerate(sequences):
        padded[row, length - len(sequence) :] = torch.tensor(sequence)
    return padded.to(device)


def sampled_softmax_loss(
    positive_logits: Tensor, negative_logits: Tensor, negative_mask: Tensor
) -> Tensor:
    """Return the cross-entropy of picking the positive over the negatives, per prediction.

    `positive_logits` has shape (n,). `negative_logits` and `negative_mask` have shape
    (n, n_negatives), and negatives where the mask is False are ignored.
    """
    negative_logits = negative_logits.masked_fill(~negative_mask, -torch.inf)
    logits = torch.cat([positive_logits.unsqueeze(1), negative_logits], dim=1)
    return torch.logsumexp(logits, dim=1) - positive_logits


def train(
    network: SASRecNetwork,
    histories: list[list[int]],
    item_counts: Tensor,
    settings: SASRec,
    generator: torch.Generator,
) -> list[float]:
    """Train `network` in place. Returns the mean loss per prediction for each tenth of
    training."""
    device = next(network.parameters()).device
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    windows = WindowSampler(histories, settings.max_length)
    n_steps = max(settings.min_steps, settings.epochs * windows.n_windows // settings.batch_size)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.01, total_iters=n_steps
    )
    # Draw negatives by the square root of popularity, to see both common and rare items.
    sampling = item_counts.double().sqrt()
    sampling /= sampling.sum()
    # Expected draws per batch. Subtracting the log undoes the effect of uneven sampling.
    log_expected = (sampling * settings.n_negatives).log().float().to(device)

    network.train()
    losses, total_loss, n_predictions = [], torch.zeros((), device=device), 0
    for step in range(n_steps):
        sequences = left_pad(windows.sample(settings.batch_size, generator), device)
        inputs, targets = sequences[:, :-1], sequences[:, 1:]
        predicts = targets != PADDING
        users = network(inputs)[predicts]
        targets = targets[predicts]
        # Sample indices 0 to n_items - 1, then shift past the padding index.
        negatives = (
            torch.multinomial(sampling, settings.n_negatives, replacement=True, generator=generator)
            + 1
        ).to(device)

        target_vectors, target_bias = network.item_vectors(targets)
        negative_vectors, negative_bias = network.item_vectors(negatives)
        positive_logits = (users * target_vectors).sum(dim=-1) / settings.temperature
        negative_logits = users @ negative_vectors.T / settings.temperature
        loss = sampled_softmax_loss(
            positive_logits + target_bias,
            negative_logits + negative_bias - log_expected[negatives - 1],
            negatives != targets.unsqueeze(1),
        )

        optimizer.zero_grad()
        loss.mean().backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.detach().sum()
        n_predictions += len(targets)
        if (step + 1) % max(1, n_steps // 10) == 0:
            losses.append(total_loss.item() / n_predictions)
            total_loss, n_predictions = torch.zeros((), device=device), 0
    return losses


@torch.no_grad()
def encode_users(
    network: SASRecNetwork, histories: list[list[int]], settings: SASRec
) -> np.ndarray:
    """Return each user's vector: the encoding of the last position of their recent items."""
    device = next(network.parameters()).device
    network.eval()
    vectors = []
    for start in range(0, len(histories), 1024):
        recent = [history[-settings.max_length :] for history in histories[start : start + 1024]]
        vectors.append(network(left_pad(recent, device))[:, -1].cpu().numpy())
    return np.concatenate(vectors)
