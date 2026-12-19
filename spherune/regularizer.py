"""
Second objective: concentration regularization.

Keeps kappa honest by comparing it with how much mu moves when the same text
is encoded M times with dropout (R^aug on the sheet).

R is deliberately not computed from samples z ~ vMF(mu, kappa): that would
only give back the model's own kappa, plus noise.
"""

import torch
import torch.nn.functional as F

from spherune.vmf import vmf_mean_length_inverse


@torch.no_grad()
def augmented_mu(model, encode, texts, m):
    """
    Directions of m dropout versions of each text, (m, B, D).

    encode: model.encode_queries or model.encode_docs
    No gradient is kept, so this costs time but little GPU memory.
    """
    if m < 2:
        raise ValueError("m must be at least 2")
    if not model.training:
        raise RuntimeError("call model.train() first: without dropout all versions are equal")
    return torch.stack([encode(texts)[0] for _ in range(m)])


@torch.no_grad()
def kappa_target(mus, correct_bias=True):
    """
    kappa_hat = A_D^-1(R) with R = || mean of the m directions ||.

    mus: (m, B, D) unit vectors
    returns: kappa_hat (B,), R (B,)

    With few versions, R comes out too large, and so does kappa_hat.
    correct_bias=True removes this: R^2 -> (m R^2 - 1) / (m - 1).
    correct_bias=False is the sheet's formula.
    """
    m, _, d = mus.shape
    mus = F.normalize(mus.double(), dim=-1)  # 1 - R^2 is small, so use float64
    r2 = mus.mean(dim=0).pow(2).sum(dim=-1)
    if correct_bias:
        r2 = (m * r2 - 1) / (m - 1)
    r = r2.clamp(1e-4, 1.0).sqrt()  # the correction can go below 0
    return vmf_mean_length_inverse(d, r).float(), r.float()


def kappa_loss(kappa, kappa_hat):
    """
    L_kappa = (log kappa - log kappa_hat)^2, averaged over the texts.

    kappa:     (B,) or (B, 1), from the model
    kappa_hat: (B,), a fixed target from kappa_target
    """
    kappa = kappa.reshape(-1)
    if kappa.shape != kappa_hat.shape:
        raise ValueError(f"{kappa.numel()} kappas but {kappa_hat.numel()} targets")
    gap = kappa.clamp_min(1e-6).log() - kappa_hat.detach().log()
    return gap.pow(2).mean()
