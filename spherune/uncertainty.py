"""
Uncertainty of the match between a query and a document.

Shapes follow vmf_score: B queries with N documents each.
    mu_q: (B, D)       kappa_q: (B,)
    mu_d: (B, N, D)    kappa_d: (B, N)
"""

import torch

from spherune.vmf import vmf_mean_length, vmf_sample


def alignment(mu_q, kappa_q, mu_d, kappa_d):
    """
    Alignment distribution p(z_a | q, d), proportional to q(z_a | q) p(z_a | d).

    The product of two vMFs is a vMF with eta = kappa_q mu_q + kappa_d mu_d.
    Returns mu_a = eta / |eta| (B, N, D) and kappa_a = |eta| (B, N).
    """
    eta = kappa_q[:, None, None] * mu_q[:, None] + kappa_d[..., None] * mu_d
    kappa_a = eta.norm(dim=-1)
    return eta / kappa_a.clamp_min(1e-12)[..., None], kappa_a


def _moments(d, kappa):
    """
    Mean length A of a vMF and its variances along mu and in each direction
    across mu: A, A'(kappa), A / kappa.

    A' = 1 - A^2 - (D-1) A / kappa, but that subtraction loses all accuracy at
    large kappa, so this differentiates the formula in vmf_mean_length instead.
    """
    v = 0.5 * d - 1
    along = across = 0.0
    for p, e in ((v + 0.5, v + 1.5), (v, v + 2)):
        root = torch.sqrt(kappa ** 2 + e ** 2)
        along = along + 0.5 * (p + e ** 2 / root) / (p + root) ** 2
        across = across + 0.5 / (p + root)
    return vmf_mean_length(d, kappa), along, across


def score_variance(mu_q, kappa_q, mu_d, kappa_d):
    """
    U = Var(s), s = z_q . z_d, with z_q and z_d drawn independently. (B, N)

    By formula, no sampling (relative error about 1e-4). Equal to E[s^2] - E[s]^2, rearranged into a sum of
    positive terms because U is far smaller than the two parts subtracted.
    """
    d = mu_q.shape[-1]
    A_q, along_q, across_q = _moments(d, kappa_q.double()[:, None])
    A_d, along_d, across_d = _moments(d, kappa_d.double())
    cos2 = torch.einsum("bd,bnd->bn", mu_q.double(), mu_d.double()).pow(2).clamp(max=1.0)
    sin2 = 1 - cos2

    U = (
        across_q * across_d * (d - 2 + cos2)
        + (across_q * along_d + along_q * across_d) * sin2
        + along_q * along_d * cos2
        + A_q ** 2 * (across_d * sin2 + along_d * cos2)
        + A_d ** 2 * (across_q * sin2 + along_q * cos2)
    )
    return U.to(mu_q.dtype)


def score_variance_mc(mu_q, kappa_q, mu_d, kappa_d, m=16):
    """
    Monte Carlo estimate of U from m sampled scores: (B, N)

        U_hat = 1/(m-1) * sum (s_m - mean(s))^2

    Its relative error is about sqrt(2 / (m-1)): 37% at m=16. No gradient.
    """
    if m < 2:
        raise ValueError("need m >= 2 samples to estimate a variance")
    # Each (q, d) pair gets its own query samples.
    mu_q = mu_q[:, None].expand_as(mu_d)
    kappa_q = kappa_q[:, None].expand_as(kappa_d)
    z_q = vmf_sample(mu_q.double(), kappa_q[..., None], m)
    z_d = vmf_sample(mu_d.double(), kappa_d[..., None], m)
    return (z_q * z_d).sum(-1).var(dim=0, correction=1).to(mu_d.dtype)
