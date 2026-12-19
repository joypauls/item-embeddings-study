import math

import torch

from item_embeddings.models.two_tower import ExampleSampler, sampled_softmax_loss


def test_context_comes_from_the_other_events_in_the_sequence() -> None:
    sampler = ExampleSampler([[0, 1, 2], [3, 4]])
    context = sampler.context(torch.arange(5), 200, torch.Generator().manual_seed(0))
    assert [set(row) for row in context.tolist()] == [{1, 2}, {0, 2}, {0, 1}, {4}, {3}]


def test_loss_matches_hand_calculation_and_ignores_masked_negatives() -> None:
    loss = sampled_softmax_loss(
        positive_logits=torch.tensor([1.0, 0.0]),
        negative_logits=torch.tensor([[1.0, 1.0], [0.0, 50.0]]),
        negative_mask=torch.tensor([[True, True], [True, False]]),
    )
    torch.testing.assert_close(loss, torch.tensor([math.log(3), math.log(2)]))
