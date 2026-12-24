"""Run with: python -m pytest"""
import pytest
import torch
import torch.nn.functional as F

from spherune.score import vmf_score
from spherune.uncertainty import alignment, score_variance, score_variance_mc
from spherune.vmf import vmf_log_prob


def pair(cos, kappa_q, kappa_d, d=768):
    """One query and one document with the given cosine."""
    mu_q, mu_d = torch.zeros(1, d), torch.zeros(1, 1, d)
    mu_q[0, 0] = 1.0
    mu_d[0, 0, 0], mu_d[0, 0, 1] = cos, (1 - cos ** 2) ** 0.5
    return mu_q, torch.tensor([float(kappa_q)]), mu_d, torch.tensor([[float(kappa_d)]])


# ---------- alignment distribution ----------

def test_alignment_same_and_opposite_direction():
    mu_a, kappa_a = alignment(*pair(1.0, 300, 200))
    assert kappa_a.item() == pytest.approx(500)
    assert mu_a[0, 0, 0].item() == pytest.approx(1.0)
    assert alignment(*pair(-1.0, 300, 200))[1].item() == pytest.approx(100)


def test_alignment_kappa_matches_cosine_rule():
    kappa_a = alignment(*pair(0.6, 300, 200))[1].item()
    assert kappa_a == pytest.approx((300 ** 2 + 200 ** 2 + 2 * 300 * 200 * 0.6) ** 0.5)


def test_alignment_is_the_product_of_the_two_vmfs():
    # log q(z) + log p(z) - log p_a(z) must be the same constant for every z.
    mu_q, k_q, mu_d, k_d = pair(0.3, 40, 25, d=8)
    mu_a, k_a = alignment(mu_q, k_q, mu_d, k_d)
    z = F.normalize(torch.randn(50, 8), dim=-1)
    gap = (
        vmf_log_prob(z, mu_q[0], k_q)
        + vmf_log_prob(z, mu_d[0, 0], k_d[0])
        - vmf_log_prob(z, mu_a[0, 0], k_a[0])
    )
    assert gap.std().item() < 1e-3


# ---------- uncertainty ----------

# From 40-digit Bessel functions (mpmath), D = 768 and kappa_q = kappa_d.
@pytest.mark.parametrize("kappa, cos, expected", [
    (768, 0.5, 1.0273e-3),
    (5000, 0.5, 2.7076e-4),
    (5000, 0.8, 1.5629e-4),
    (5000, 1.0, 5.0633e-5),
])
def test_formula_matches_high_precision_reference(kappa, cos, expected):
    U = score_variance(*pair(cos, kappa, kappa)).item()
    assert U == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("cos, kappa_q, kappa_d", [(0.8, 5000, 3000), (0.3, 768, 5000), (1.0, 5000, 5000)])
def test_sampling_agrees_with_formula(cos, kappa_q, kappa_d):
    torch.manual_seed(0)
    p = pair(cos, kappa_q, kappa_d)
    assert score_variance_mc(*p, m=5000).item() == pytest.approx(score_variance(*p).item(), rel=0.1)


def test_higher_kappa_means_less_uncertainty():
    U = [score_variance(*pair(0.7, k, k)).item() for k in (100, 1000, 5000, 20000)]
    assert U == sorted(U, reverse=True) and U[-1] > 0


def test_batch_shapes_match_the_score():
    mu_q = F.normalize(torch.randn(3, 16), dim=-1)
    mu_d = F.normalize(torch.randn(3, 5, 16), dim=-1)
    k_q, k_d = torch.rand(3) * 100 + 1, torch.rand(3, 5) * 100 + 1
    args = (mu_q, k_q, mu_d, k_d)
    shape = vmf_score(*args).shape
    U = score_variance(*args)
    mu_a, k_a = alignment(*args)
    assert U.shape == k_a.shape == score_variance_mc(*args, m=4).shape == shape
    assert mu_a.shape == mu_d.shape
    # Each entry equals the same pair computed alone.
    alone = score_variance(mu_q[1:2], k_q[1:2], mu_d[1:2, 3:4], k_d[1:2, 3:4])
    assert U[1, 3].item() == pytest.approx(alone.item())


def test_sampling_needs_two_samples():
    with pytest.raises(ValueError):
        score_variance_mc(*pair(0.5, 100, 100), m=1)
