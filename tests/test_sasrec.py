import torch

from item_embeddings.models.sasrec import SASRec, SASRecNetwork


def test_positions_only_see_the_past() -> None:
    torch.manual_seed(0)
    network = SASRecNetwork(torch.ones(9), SASRec(embedding_dim=8, dropout=0.0)).eval()
    before = network(torch.tensor([[1, 2, 3, 4]]))
    after = network(torch.tensor([[1, 2, 3, 8]]))
    # Changing the last item changes only the last position.
    torch.testing.assert_close(before[:, :3], after[:, :3])
    assert not torch.allclose(before[:, 3], after[:, 3])
