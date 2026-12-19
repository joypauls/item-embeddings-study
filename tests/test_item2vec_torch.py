import math

import numpy as np
import polars as pl
import pytest
import torch
from polars.testing import assert_frame_equal

from item_embeddings.item2vec import Item2VecConfig, train_gensim
from item_embeddings.item2vec_torch import (
    NegativeSampler,
    SkipGram,
    TorchTrainingConfig,
    extract_embeddings,
    negative_sampling_loss,
    positive_pairs,
    train,
    train_torch,
)
from item_embeddings.synthetic import SyntheticConfig, generate


@pytest.fixture
def generator() -> torch.Generator:
    return torch.Generator().manual_seed(0)


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (1, [(1, 2), (2, 1), (2, 3), (3, 2)]),
        (None, [(1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2)]),
    ],
)
def test_positive_pairs(window: int | None, expected: list[tuple[int, int]]) -> None:
    # The single-item sequence contributes nothing, and pairs never cross sequences.
    targets, contexts = positive_pairs([[1, 2, 3], [4]], window)
    assert list(zip(targets.tolist(), contexts.tolist(), strict=True)) == expected


def test_negative_sampler_follows_smoothed_counts(generator: torch.Generator) -> None:
    sampler = NegativeSampler(torch.tensor([1, 16, 81]), exponent=0.75)
    samples = sampler.sample(20_000, 5, generator)
    assert samples.shape == (20_000, 5)

    observed = torch.bincount(samples.flatten(), minlength=3) / samples.numel()
    expected = torch.tensor([1, 8, 27]) / 36
    torch.testing.assert_close(observed, expected, atol=0.01, rtol=0, check_dtype=False)


def test_loss_matches_hand_calculation_and_ignores_masked_negatives() -> None:
    loss = negative_sampling_loss(
        positive_logits=torch.tensor([0.0, 2.0]),
        negative_logits=torch.tensor([[0.0, 0.0], [1.0, 50.0]]),
        negative_mask=torch.tensor([[True, True], [True, False]]),
    )
    expected = [3 * math.log(2), math.log1p(math.exp(-2)) + math.log1p(math.exp(1))]
    torch.testing.assert_close(loss, torch.tensor(expected))


def test_loss_is_stable_for_extreme_logits() -> None:
    positive = torch.tensor([-1000.0], requires_grad=True)
    negative = torch.tensor([[1000.0]], requires_grad=True)
    loss = negative_sampling_loss(positive, negative, torch.tensor([[True]]))
    loss.sum().backward()
    assert loss.item() == pytest.approx(2000)
    assert positive.grad is not None and positive.grad.item() == pytest.approx(-1)
    assert negative.grad is not None and negative.grad.item() == pytest.approx(1)


def test_gradients_reach_only_the_items_involved(generator: torch.Generator) -> None:
    model = SkipGram(5, 4, generator)
    torch.nn.init.normal_(model.context_embeddings.weight, generator=generator)
    target, context, negatives = torch.tensor([0]), torch.tensor([[1]]), torch.tensor([[2, 3]])
    negative_sampling_loss(
        model(target, context).squeeze(1),
        model(target, negatives),
        torch.ones(1, 2, dtype=torch.bool),
    ).sum().backward()

    def items_with_gradient(embedding: torch.nn.Embedding) -> list[int]:
        assert embedding.weight.grad is not None
        return embedding.weight.grad.abs().sum(dim=1).nonzero().flatten().tolist()

    assert items_with_gradient(model.target_embeddings) == [0]
    assert items_with_gradient(model.context_embeddings) == [1, 2, 3]


def test_extract_embeddings_uses_target_vectors(generator: torch.Generator) -> None:
    model = SkipGram(3, 4, generator)
    embeddings = extract_embeddings(model, np.array([10, 20, 30]))
    assert embeddings["item_id"].to_list() == [10, 20, 30]
    np.testing.assert_array_equal(
        embeddings["embedding"].to_numpy(), model.target_embeddings.weight.detach().numpy()
    )


def test_training_separates_unrelated_items(generator: torch.Generator) -> None:
    # Items 0-2 are only ever bought together, and so are items 3-5.
    targets, contexts = positive_pairs([[0, 1, 2], [3, 4, 5]] * 50, window=None)
    model = SkipGram(6, 8, generator)
    losses = train(
        model,
        torch.from_numpy(targets),
        torch.from_numpy(contexts),
        NegativeSampler(torch.ones(6), exponent=0.75),
        n_negatives=3,
        epochs=20,
        training=TorchTrainingConfig(batch_size=16),
        generator=generator,
    )
    assert losses[-1] < losses[0]

    vectors = torch.nn.functional.normalize(model.target_embeddings.weight.detach())
    similarity = vectors @ vectors.T
    assert similarity[:3, :3].min() > similarity[:3, 3:].max()


def test_train_torch_is_reproducible_and_matches_gensim_format() -> None:
    events: pl.DataFrame = generate(
        SyntheticConfig(n_customers=200, n_items=50, n_categories=5)
    ).events
    config = Item2VecConfig(embedding_dim=8, min_item_count=10, epochs=1)
    embeddings = train_torch(events, config)
    reference = train_gensim(events, config)

    assert embeddings.schema == reference.schema
    assert embeddings["item_id"].equals(reference["item_id"])
    assert_frame_equal(embeddings, train_torch(events, config), check_exact=True)
