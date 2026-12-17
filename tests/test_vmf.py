"""Run with: python -m pytest"""
import mpmath as mp
import pytest
import torch
import torch.nn.functional as F

from spherune.vmf import (
    log_bessel_i,
    vmf_log_prob,
    vmf_mean_length,
    vmf_mean_length_inverse,
    vmf_sample,
)

DIMS = [8, 128, 384, 768]
RATIOS = [0.01, 0.1, 1.0, 2.0, 10.0]  # kappa / D


def exact_mean_length(d, kappa):
    return float(mp.besseli(d / 2, kappa) / mp.besseli(d / 2 - 1, kappa))


@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("ratio", RATIOS)
def test_log_bessel_matches_mpmath(d, ratio):
    kappa = ratio * d
    exact = float(mp.log(mp.besseli(d / 2 - 1, kappa)))
    ours = log_bessel_i(d / 2 - 1, torch.tensor([kappa], dtype=torch.float64))
    assert ours.item() == pytest.approx(exact, rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("ratio", RATIOS)
def test_mean_length_and_inverse(d, ratio):
    kappa = ratio * d
    exact = exact_mean_length(d, kappa)
    tol = 0.03 if d < 100 else 0.002
    assert vmf_mean_length(d, torch.tensor(kappa)).item() == pytest.approx(exact, rel=tol)
    r = torch.tensor(exact, dtype=torch.float64)
    assert vmf_mean_length_inverse(d, r).item() == pytest.approx(kappa, rel=tol)


def test_edge_values_stay_finite():
    kappa = torch.tensor([0.0, 1e-6, 1e6], requires_grad=True)
    a = vmf_mean_length(384, kappa)
    a.sum().backward()
    assert a[0] == 0 and (a <= 1).all()
    assert torch.isfinite(kappa.grad).all()
    assert torch.isfinite(vmf_mean_length_inverse(384, torch.tensor([0.0, 1.0]))).all()


def test_density_integrates_to_one():
    # Mean density over uniform points * sphere area = 1. D=3: area = 4*pi.
    torch.manual_seed(0)
    x = F.normalize(torch.randn(200_000, 3, dtype=torch.float64), dim=-1)
    mu = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    p = vmf_log_prob(x, mu, torch.tensor([5.0], dtype=torch.float64)).exp()
    assert p.mean().item() * 4 * torch.pi == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("d", [3, 128, 384])
@pytest.mark.parametrize("ratio", [0.1, 1.0, 5.0])
def test_samples_have_right_mean_and_spread(d, ratio):
    torch.manual_seed(0)
    kappa, n = ratio * d, 20_000
    mu = F.normalize(torch.randn(d), dim=-1)
    z = vmf_sample(mu, torch.tensor([kappa]), n)
    assert torch.allclose(z.norm(dim=-1), torch.ones(n), atol=1e-5)

    a = exact_mean_length(d, kappa)
    cos = (z @ mu).double()
    var = 1 - a * a - (d - 1) * a / kappa  # exact Var(mu^T z)
    assert cos.mean().item() == pytest.approx(a, abs=5 * (var / n) ** 0.5)
    assert cos.var().item() == pytest.approx(var, rel=0.06)


def test_sampled_dot_product_matches_score_formula():
    # The sheet's S(q,d) = A(kq) A(kd) mu_q^T mu_d, batched with different kappas.
    torch.manual_seed(0)
    d, n = 128, 20_000
    mu_q = F.normalize(torch.randn(4, d), dim=-1)
    mu_d = F.normalize(mu_q + 0.05 * torch.randn(4, d), dim=-1)
    k_q = torch.tensor([[30.0], [128.0], [300.0], [1000.0]])
    k_d = torch.tensor([[500.0], [128.0], [50.0], [1000.0]])
    s = (vmf_sample(mu_q, k_q, n) * vmf_sample(mu_d, k_d, n)).sum(-1)
    expected = (
        vmf_mean_length(d, k_q) * vmf_mean_length(d, k_d)
        * (mu_q * mu_d).sum(-1, keepdim=True)
    ).squeeze(-1)
    stderr = s.std(0) / n ** 0.5
    assert ((s.mean(0) - expected).abs() < 5 * stderr + 1e-3).all()
