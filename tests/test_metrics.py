import torch

from spherune.metrics import mrr_at_k, ndcg_at_k


def test_perfect_ranking():
    S = torch.tensor([[0.9, 0.1, 0.0, -0.2]])
    y = torch.tensor([[1, 0, 0, 0]])
    assert mrr_at_k(S, y) == 1.0
    assert abs(ndcg_at_k(S, y) - 1.0) < 1e-6


def test_second_place():
    S = torch.tensor([[0.1, 0.9, 0.0, -0.2]])
    y = torch.tensor([[1, 0, 0, 0]])
    assert abs(mrr_at_k(S, y) - 0.5) < 1e-6


def test_cutoff_gives_zero():
    S = torch.tensor([[0.0, 0.9, 0.8, 0.7]])
    y = torch.tensor([[1, 0, 0, 0]])
    assert mrr_at_k(S, y, k=2) == 0.0


def test_ndcg_lower_when_worse():
    y = torch.tensor([[1, 0, 0, 0]])
    good = torch.tensor([[0.9, 0.1, 0.0, -0.2]])
    bad = torch.tensor([[0.0, 0.9, 0.8, 0.7]])
    assert ndcg_at_k(good, y) > ndcg_at_k(bad, y)