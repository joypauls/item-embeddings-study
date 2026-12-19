import math

import torch

from item_embeddings.models.item2vec_enhanced import PairSampler, softmax_loss


def test_pairs_are_different_items_from_the_same_sequence() -> None:
    sampler = PairSampler([[0, 1, 2], [3, 4, 3]])
    targets, contexts = sampler.sample(200, torch.Generator().manual_seed(0))
    expected = {(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (3, 4), (4, 3)}
    assert set(zip(targets.tolist(), contexts.tolist(), strict=True)) == expected


def test_softmax_loss_matches_hand_calculation_and_ignores_masked_negatives() -> None:
    loss = softmax_loss(
        positive_logits=torch.tensor([1.0, 0.0]),
        negative_logits=torch.tensor([[1.0, 1.0], [0.0, 50.0]]),
        negative_mask=torch.tensor([[True, True], [True, False]]),
    )
    torch.testing.assert_close(loss, torch.tensor([math.log(3), math.log(2)]))
