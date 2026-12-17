"""von Mises-Fisher maths: density, A_D and its inverse, sampling."""

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# 1. Modified Bessel function approximation
# ============================================================

def log_bessel_i(v, x, terms=None):
    """
    log(I_v(x)) from its power series, summed in log space.

    Adapted from XLearning-SCU/2025-IJCAI-PML (MIT), which always sums 50
    terms. That is only enough for small x, so by default the number of
    terms is now chosen from x.
    """
    x = torch.as_tensor(x)
    dtype = x.dtype if x.is_floating_point() else torch.get_default_dtype()
    x = x.double().clamp_min(1e-7)  # float32 loses too many digits here
    v = float(v)

    if terms is None:
        # The largest term is near k = peak; terms fade out ~sqrt(peak) around it.
        x_max = x.max().item()
        peak = 0.5 * x_max ** 2 / (v + (v ** 2 + x_max ** 2) ** 0.5)
        terms = int(peak + 10 * peak ** 0.5) + 50

    k = torch.arange(terms, dtype=torch.float64, device=x.device)
    log_terms = (
        (2 * k + v) * torch.log(x.unsqueeze(-1) / 2)
        - torch.lgamma(k + 1)
        - torch.lgamma(k + v + 1)
    )

    return torch.logsumexp(log_terms, dim=-1).to(dtype)


# ============================================================
# 2. vMF log-normalization constant
# ============================================================

def vmf_logpartition(d, kappa):
    """
    Computes log C_d(kappa).

    d: embedding dimension
    kappa: concentration parameter
    """
    s = 0.5 * d - 1

    log_I = log_bessel_i(s, kappa)

    if torch.isnan(log_I).any():
        raise ValueError("NaN detected in log Bessel function")

    log_C = (
        -0.5 * d * np.log(2 * np.pi)
        + s * kappa.clamp_min(1e-7).log()
        - log_I
    )

    return log_C


# ============================================================
# 3. vMF log probability density
# ============================================================

def vmf_log_prob(x, mu, kappa):
    """
    Computes log p(x | mu, kappa).

    x:     (..., D), unit vectors
    mu:    (..., D), unit mean directions
    kappa: (..., 1), concentration parameters
    """
    d = x.shape[-1]

    cosine = (x * mu).sum(dim=-1, keepdim=True)
    cosine = cosine.clamp(-1.0, 1.0)

    return (
        vmf_logpartition(d, kappa)
        + kappa * cosine
    )


# ============================================================
# 4. Mean resultant length A_D(kappa) and its inverse
# ============================================================

def vmf_mean_length(d, kappa):
    """
    A_D(kappa) = I_{D/2}(kappa) / I_{D/2-1}(kappa), between 0 and 1.

    Average of a tight lower and upper bound on the ratio (Amos, 1974), so no
    Bessel functions are needed. Relative error is about 1e-4 at D=384.
    """
    v = 0.5 * d - 1
    lower = kappa / (v + 0.5 + torch.sqrt(kappa ** 2 + (v + 1.5) ** 2))
    upper = kappa / (v + torch.sqrt(kappa ** 2 + (v + 2) ** 2))
    return 0.5 * (lower + upper)


def vmf_mean_length_inverse(d, r):
    """
    Approximate kappa such that A_D(kappa) = r (Banerjee et al., 2005).

    r is kept just below 1, where kappa would be infinite.
    """
    r = r.clamp(0.0, 1.0 - 1e-6)
    return r * (d - r ** 2) / (1 - r ** 2)


# ============================================================
# 5. Sampling
# ============================================================

@torch.no_grad()
def vmf_sample(mu, kappa, n):
    """
    Draw n points per distribution with Wood's (1994) rejection sampler.
    No gradient flows through the samples.

    mu:      (..., D), unit mean directions, D >= 2
    kappa:   (..., 1), concentration parameters
    returns: (n, ..., D), unit vectors
    """
    d = mu.shape[-1]
    mu64 = mu.double()
    kappa = kappa.double().expand(n, *mu.shape[:-1], 1)

    # w = cosine between the sample and mu, drawn by rejection
    b = (d - 1) / (2 * kappa + torch.sqrt(4 * kappa ** 2 + (d - 1) ** 2))
    x0 = (1 - b) / (1 + b)
    c = kappa * x0 + (d - 1) * torch.log(1 - x0 ** 2)
    half = torch.full_like(kappa, (d - 1) / 2)
    beta = torch.distributions.Beta(half, half, validate_args=False)

    w = torch.zeros_like(kappa)
    todo = torch.ones_like(kappa, dtype=torch.bool)
    while todo.any():
        e = beta.sample()
        proposal = (1 - (1 + b) * e) / (1 - (1 - b) * e)
        log_accept = kappa * proposal + (d - 1) * torch.log(1 - x0 * proposal) - c
        accept = todo & (log_accept >= torch.rand_like(e).log())
        w = torch.where(accept, proposal, w)
        todo = todo & ~accept

    # uniform direction perpendicular to mu
    tangent = torch.randn(n, *mu.shape, dtype=torch.float64, device=mu.device)
    tangent = tangent - (tangent * mu64).sum(-1, keepdim=True) * mu64
    tangent = F.normalize(tangent, dim=-1)

    z = w * mu64 + torch.sqrt((1 - w ** 2).clamp_min(0)) * tangent
    return F.normalize(z, dim=-1).to(mu.dtype)
