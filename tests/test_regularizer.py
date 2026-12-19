"""Run with: python -m pytest. No downloads: the model is a tiny stand-in with dropout."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from spherune.model import VMFProjectionHead
from spherune.regularizer import augmented_mu, kappa_loss, kappa_target
from spherune.vmf import vmf_sample

D = 768


def noisy_versions(kappa, m, n_texts=200):
    """m directions per text, spread around its mu like a vMF with this kappa."""
    mu = F.normalize(torch.randn(n_texts, D), dim=-1)
    return vmf_sample(mu, torch.full((n_texts, 1), float(kappa)), m)


class TinyModel(nn.Module):
    def __init__(self, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.Dropout(p))
        self.head = VMFProjectionHead(32, 32)

    def encode(self, x):
        return self.head(self.net(x))


@pytest.mark.parametrize("m", [2, 4, 16])
@pytest.mark.parametrize("kappa", [768, 5000])
def test_target_recovers_the_true_spread(m, kappa):
    torch.manual_seed(0)
    khat, _ = kappa_target(noisy_versions(kappa, m))
    assert khat.median().item() == pytest.approx(kappa, rel=0.05)


def test_sheet_formula_is_too_high_with_few_versions():
    torch.manual_seed(0)
    khat, _ = kappa_target(noisy_versions(768, 4), correct_bias=False)
    assert khat.median().item() == pytest.approx(1213, rel=0.05)


def test_sheet_formula_is_followed_exactly():
    mus = noisy_versions(768, 4, n_texts=3).double()
    r = mus.mean(0).norm(dim=-1)
    khat, r_out = kappa_target(mus, correct_bias=False)
    assert torch.allclose(r_out.double(), r, atol=1e-6)
    assert torch.allclose(khat.double(), r * (D - r**2) / (1 - r**2), rtol=1e-5)


def test_less_agreement_gives_lower_target():
    torch.manual_seed(0)
    tight, _ = kappa_target(noisy_versions(5000, 4))
    loose, _ = kappa_target(noisy_versions(500, 4))
    assert loose.max() < tight.min()


def test_extreme_versions_stay_finite():
    same = F.normalize(torch.randn(1, 3, D), dim=-1).expand(4, 3, D)
    opposite = torch.stack([same[0], -same[0]])
    for mus in (same, opposite):
        khat, _ = kappa_target(mus)
        assert torch.isfinite(khat.log()).all()


def test_loss_is_zero_on_target_and_pulls_from_both_sides():
    khat = torch.tensor([1000.0, 1000.0])
    assert kappa_loss(khat.clone(), khat).item() == 0.0
    kappa = torch.tensor([[500.0], [2000.0]], requires_grad=True)
    kappa_loss(kappa, khat).backward()
    assert kappa.grad[0] < 0 < kappa.grad[1]  # descent raises the first, lowers the second


def test_loss_rejects_mismatched_sizes():
    with pytest.raises(ValueError):
        kappa_loss(torch.ones(3, 1), torch.ones(4))


def test_dropout_versions_differ_and_need_training_mode():
    torch.manual_seed(0)
    model, x = TinyModel(), torch.randn(5, 16)
    mus = augmented_mu(model.train(), model.encode, x, m=4)
    assert mus.shape == (4, 5, 32) and not mus.requires_grad
    assert not torch.allclose(mus[0], mus[1])
    with pytest.raises(RuntimeError):
        augmented_mu(model.eval(), model.encode, x, m=4)
    with pytest.raises(ValueError):
        augmented_mu(model.train(), model.encode, x, m=1)


def test_training_moves_kappa_to_the_target():
    torch.manual_seed(0)
    model, x = TinyModel().train(), torch.randn(8, 16)
    khat, _ = kappa_target(augmented_mu(model, model.encode, x, m=8))
    optimizer = torch.optim.Adam(model.head.kappa.parameters(), lr=1e-2)
    first = kappa_loss(model.encode(x)[1], khat).item()
    for _ in range(300):
        loss = kappa_loss(model.encode(x)[1], khat)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1 * first
    assert model.head.mean.weight.grad is None or model.head.mean.weight.grad.abs().sum() == 0
