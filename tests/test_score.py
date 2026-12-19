import mpmath as mp
import pytest
import torch

from spherune.score import vmf_score


def _unit(*shape):
    return torch.nn.functional.normalize(torch.randn(*shape), dim=-1)


@pytest.mark.parametrize("kappa", [1.0, 100.0, 768.0, 1500.0, 3000.0, 1e4, 1e5])
def test_kappa_gradient_matches_exact(kappa):
    # With mu_q = mu_d, S = A(kq) * A(kd), so dS/dkq = A'(kq) * A(kd).
    D = 768
    mu = _unit(1, D)
    kq = torch.tensor([kappa], requires_grad=True)
    kd = torch.tensor([[float(D)]])
    vmf_score(mu, kq, mu[:, None], kd).sum().backward()

    def a(k):
        return mp.besseli(D / 2, k) / mp.besseli(D / 2 - 1, k)

    with mp.workdps(40):
        k = mp.mpf(kappa)
        exact = float((1 - a(k) ** 2 - (D - 1) / k * a(k)) * a(mp.mpf(D)))
    assert kq.grad.item() == pytest.approx(exact, rel=0.005)


def test_score_bounds_and_shapes():
    B, N, D = 3, 5, 768
    S = vmf_score(
        _unit(B, D), torch.full((B,), 768.0),
        _unit(B, N, D), torch.full((B, N), 768.0),
    )
    assert S.shape == (B, N)
    assert S.abs().max() <= 1.0


def test_large_kappa_equals_cosine():
    D = 768
    mu_q, mu_d = _unit(2, D), _unit(2, 4, D)
    S = vmf_score(mu_q, torch.full((2,), 1e5), mu_d, torch.full((2, 4), 1e5))
    cos = torch.einsum("bd,bnd->bn", mu_q, mu_d)
    assert torch.allclose(S, cos, atol=1e-2)


def test_kappa_gets_gradient():
    D = 768
    mu_q, mu_d = _unit(2, D), _unit(2, 4, D)
    kq = torch.full((2,), 768.0, requires_grad=True)
    kd = torch.full((2, 4), 768.0, requires_grad=True)
    vmf_score(mu_q, kq, mu_d, kd).sum().backward()
    assert kq.grad is not None and kd.grad is not None
    assert kq.grad.abs().sum() > 0
