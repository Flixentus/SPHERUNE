import torch

from spherune import vmf


def _ad_fn(kappa, D):
    return vmf.vmf_mean_length(D, kappa)


class AD(torch.autograd.Function):
    """A_D(kappa) with an exact gradient: A'(k) = 1 - A^2 - (D-1)/k * A."""

    @staticmethod
    def forward(ctx, kappa, D):
        with torch.no_grad():
            a = _ad_fn(kappa, D)
        a = torch.as_tensor(a, dtype=kappa.dtype, device=kappa.device)
        ctx.save_for_backward(kappa, a)
        ctx.D = D
        return a

    @staticmethod
    def backward(ctx, grad_out):
        kappa, a = ctx.saved_tensors
        k = kappa.clamp(min=1e-6)
        da = 1.0 - a**2 - (ctx.D - 1.0) / k * a
        return grad_out * da, None


def vmf_score(mu_q, kappa_q, mu_d, kappa_d):
    """
    mu_q:    (B, D)       kappa_q: (B,)
    mu_d:    (B, N, D)    kappa_d: (B, N)     N = 1 positive + K negatives
    returns  S: (B, N)    S = A(kq) * A(kd) * (mu_q . mu_d)
    """
    D = mu_q.shape[-1]
    a_q = AD.apply(kappa_q, D)                      # (B,)
    a_d = AD.apply(kappa_d, D)                      # (B, N)
    cos = torch.einsum("bd,bnd->bn", mu_q, mu_d)    # (B, N)
    return a_q[:, None] * a_d * cos