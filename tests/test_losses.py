import torch
import torch.nn.functional as F

from spherune.losses import ranking_loss


def test_binary_equals_pair_loss():
    torch.manual_seed(0)
    S = torch.randn(3, 5)
    y = torch.tensor([[1, 0, 0, 0, 0]] * 3, dtype=torch.float32)
    tau = 0.1
    expected = -F.logsigmoid((S[:, :1] - S[:, 1:]) / tau).mean()
    assert torch.allclose(ranking_loss(S, y, tau), expected, atol=1e-6)


def test_better_ranking_has_lower_loss():
    y = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
    good = torch.tensor([[0.5, 0.1, 0.0, -0.1, -0.2]])
    bad = torch.tensor([[-0.2, 0.1, 0.0, 0.3, 0.5]])
    assert ranking_loss(good, y) < ranking_loss(bad, y)


def test_graded_labels_weight_pairs():
    # The pair with the larger label gap should count more.
    S = torch.zeros(1, 3)
    y = torch.tensor([[2.0, 1.0, 0.0]])
    # pairs: (0,1) w=1, (0,2) w=2, (1,2) w=1 -> mean weight = 4/3, softplus(0)=log 2
    expected = (4.0 / 3.0) * torch.log(torch.tensor(2.0))
    assert torch.allclose(ranking_loss(S, y, tau=1.0), expected, atol=1e-6)


def test_no_positive_pairs_gives_zero():
    S = torch.randn(2, 4)
    y = torch.zeros(2, 4)
    assert ranking_loss(S, y).item() == 0.0


def test_gradient_flows():
    S = torch.randn(2, 5, requires_grad=True)
    y = torch.tensor([[1, 0, 0, 0, 0]] * 2, dtype=torch.float32)
    ranking_loss(S, y).backward()
    assert S.grad is not None and S.grad.abs().sum() > 0