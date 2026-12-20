import torch

from item_embeddings.models.sasrec import SASRec, SASRecNetwork, WindowSampler, left_pad


def test_windows_and_padding() -> None:
    generator = torch.Generator().manual_seed(0)
    windows = WindowSampler([[1], [1, 2, 3, 4, 5, 6, 7]], max_length=3).sample(20, generator)
    # The single item is dropped, so every window comes from the long history: 2 to 4
    # consecutive items.
    assert len(windows) == 20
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
