import torch

from item_embeddings.models.two_tower import ExampleSampler


def test_context_comes_from_the_other_events_in_the_sequence() -> None:
    sampler = ExampleSampler([[0, 1, 2], [3, 4]])
    context = sampler.context(torch.arange(5), 200, torch.Generator().manual_seed(0))
    assert [set(row) for row in context.tolist()] == [{1, 2}, {0, 2}, {0, 1}, {4}, {3}]
