import torch


def mrr_at_k(S, y, k=10):
    """
    S: (B, N) scores, y: (B, N) labels (relevant if > 0).
    Mean reciprocal rank of the first relevant item, 0 if it is below rank k.
    """
    order = torch.argsort(S, dim=1, descending=True)        # (B, N)
    rel = torch.gather(y > 0, 1, order)[:, :k]              # (B, k)
    has_rel = rel.any(dim=1)
    first = rel.float().argmax(dim=1)                       # index of first True
    rr = torch.where(
        has_rel,
        1.0 / (first.float() + 1.0),
        torch.zeros_like(first, dtype=torch.float),
    )
    return rr.mean().item()


def ndcg_at_k(S, y, k=10):
    """nDCG@k with gain 2^y - 1."""
    order = torch.argsort(S, dim=1, descending=True)[:, :k]
    gains = 2.0 ** y.float() - 1.0
    discounts = 1.0 / torch.log2(torch.arange(2, k + 2, device=S.device).float())
    n = order.shape[1]
    dcg = (torch.gather(gains, 1, order) * discounts[:n]).sum(dim=1)
    ideal = torch.sort(gains, dim=1, descending=True).values[:, :n]
    idcg = (ideal * discounts[:n]).sum(dim=1)
    return torch.where(idcg > 0, dcg / idcg, torch.zeros_like(dcg)).mean().item()