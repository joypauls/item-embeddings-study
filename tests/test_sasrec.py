import torch

from item_embeddings.models.sasrec import SASRec, SASRecNetwork, left_pad, training_windows


def test_windows_and_padding() -> None:
    generator = torch.Generator().manual_seed(0)
    windows = training_windows([[1], [1, 2, 3, 4, 5, 6, 7]], max_length=3, generator=generator)
    # The single item is dropped. The long history gives two windows of 2 to 4 items, each a
    # run of consecutive items.
    assert len(windows) == 2
    for window in windows:
        assert 2 <= len(window) <= 4
        assert window == list(range(window[0], window[0] + len(window)))
    assert left_pad([[5], [1, 2]], torch.device("cpu")).tolist() == [[0, 5], [1, 2]]


def test_positions_only_see_the_past() -> None:
    torch.manual_seed(0)
    network = SASRecNetwork(torch.ones(9), SASRec(embedding_dim=8, dropout=0.0)).eval()
    before = network(torch.tensor([[1, 2, 3, 4]]))
    after = network(torch.tensor([[1, 2, 3, 8]]))
    # Changing the last item changes only the last position.
    torch.testing.assert_close(before[:, :3], after[:, :3])
    assert not torch.allclose(before[:, 3], after[:, 3])
