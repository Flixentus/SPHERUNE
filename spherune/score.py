import torch

from spherune.vmf import vmf_mean_length


def vmf_score(mu_q, kappa_q, mu_d, kappa_d):
    """
    mu_q:    (B, D)       kappa_q: (B,)
    mu_d:    (B, N, D)    kappa_d: (B, N)     N = 1 positive + K negatives
    returns  S: (B, N)    S = A(kq) * A(kd) * (mu_q . mu_d)
    """
    D = mu_q.shape[-1]
    a_q = vmf_mean_length(D, kappa_q)               # (B,)
    a_d = vmf_mean_length(D, kappa_d)               # (B, N)
    cos = torch.einsum("bd,bnd->bn", mu_q, mu_d)    # (B, N)
    return a_q[:, None] * a_d * cos
