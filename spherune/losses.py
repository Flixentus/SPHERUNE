import torch
import torch.nn.functional as F


def ranking_loss(S, y, tau=0.05):
    """
    S:   (B, N) scores
    y:   (B, N) labels (0/1 or graded)
    tau: temperature

    L_ord = |yi - yj| * log(1 + exp(-(Si - Sj) / tau)),
    summed over pairs with yi > yj, averaged over those pairs.
    With 0/1 labels this equals L_pair.
    """
    diff = S.unsqueeze(2) - S.unsqueeze(1)    # (B, N, N): Si - Sj
    dy = y.unsqueeze(2) - y.unsqueeze(1)      # (B, N, N): yi - yj
    mask = (dy > 0).to(S.dtype)
    loss = dy.abs() * F.softplus(-diff / tau) * mask
    return loss.sum() / mask.sum().clamp(min=1.0)