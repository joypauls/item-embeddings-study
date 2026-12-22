import pytest

from item_embeddings.models.item2vec import (
    positive_pairs,
)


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
