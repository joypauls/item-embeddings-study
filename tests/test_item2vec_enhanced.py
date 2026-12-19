import torch

from item_embeddings.models.item2vec_enhanced import PairSampler


def test_pairs_are_different_items_from_the_same_sequence() -> None:
    sampler = PairSampler([[0, 1, 2], [3, 4, 3]])
    targets, contexts = sampler.sample(200, torch.Generator().manual_seed(0))
    expected = {(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (3, 4), (4, 3)}
    assert set(zip(targets.tolist(), contexts.tolist(), strict=True)) == expected
