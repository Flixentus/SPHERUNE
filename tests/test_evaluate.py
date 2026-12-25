"""Run with: python -m pytest. Uses the tiny random encoder from test_model."""
import json

import pytest
import torch
from test_model import encoder_dir  # noqa: F401  (pytest fixture)
from test_train import questions

from spherune import evaluate, train
from spherune.model import VMFRetriever

ONCE = torch.ones(1, 4, dtype=torch.float64)  # the original data, no resampling
FAILED = torch.tensor([True, True, False, False])


def test_auroc_known_values():
    def value(u):
        return evaluate.auroc(torch.tensor(u), FAILED, ONCE).item()

    assert value([4.0, 3.0, 2.0, 1.0]) == 1.0   # failures are the least sure
    assert value([1.0, 2.0, 3.0, 4.0]) == 0.0
    assert value([5.0, 5.0, 5.0, 5.0]) == 0.5   # the same for every question
    assert value([4.0, 1.0, 2.0, 0.0]) == 0.75  # 3 of the 4 pairs are right


def test_auroc_counts_equal_repeating_the_questions():
    u = torch.tensor([4.0, 1.0, 2.0, 0.0])
    counts = torch.tensor([[1.0, 3.0, 2.0, 1.0]], dtype=torch.float64)
    repeat = counts[0].long()
    again = evaluate.auroc(u.repeat_interleave(repeat), FAILED.repeat_interleave(repeat),
                           torch.ones(1, 7, dtype=torch.float64))
    assert evaluate.auroc(u, FAILED, counts).item() == pytest.approx(again.item())


def test_ranks_and_spearman():
    assert evaluate.ranks(torch.tensor([10.0, 30.0, 10.0, 20.0])).tolist() == [0.5, 3.0, 0.5, 2.0]
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert evaluate.spearman(x, x ** 3, ONCE).item() == pytest.approx(1.0)
    assert evaluate.spearman(x, -x, ONCE).item() == pytest.approx(-1.0)
    assert evaluate.spearman(torch.ones(4), x, ONCE).item() == 0.0


def rows(n, useful, seed=1):
    """U knows the failures only if useful; the baselines never do."""
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(n, 4, generator=g).tolist()
    return [
        {"failed": i % 3 == 0, "ndcg": 0.2 if i % 3 == 0 else 1.0, "uncertainty": {
            "top score": a, "gap 1st-2nd": b, "mean score top 10": d, "U top passage": c + (3.0 if useful and i % 3 == 0 else 0.0),
        }}
        for i, (a, b, c, d) in enumerate(noise)
    ]


def test_compare_tells_a_useful_uncertainty_from_noise():
    s = evaluate.compare(rows(300, useful=True), resamples=300)
    value, low, high = s["U top passage"]["auroc"]
    assert 0.9 < low < value < high
    assert s["U top passage"]["vs baseline"][1] > 0  # clearly better
    assert s["U top passage"]["spearman"][2] < 0
    assert s["U top passage"]["sure half ndcg"] > s["top score"]["sure half ndcg"]
    assert s["top score"]["vs baseline"] is None


def test_noise_rarely_looks_useful():
    # A 95% range should miss 0.5 for about 2 of 40 useless uncertainties.
    misses = 0
    for seed in range(40):
        _, low, high = evaluate.compare(rows(300, False, seed), resamples=300)["U top passage"]["auroc"]
        misses += not low < 0.5 < high
    assert misses <= 6


def test_compare_without_failures_does_not_crash():
    data = [{**r, "failed": False} for r in rows(6, useful=False)]
    assert evaluate.compare(data, resamples=20)["top score"]["auroc"][0] != 0.5  # nan


def test_row_matches_training_evaluation_and_vanilla(encoder_dir):  # noqa: F811
    model = VMFRetriever(encoder_dir).eval()
    qs = questions(6)
    mrr, ndcg = train.evaluate(model, qs)
    for vanilla in (False, True):  # untrained kappa is constant, so both rank alike
        data = [evaluate.question_row(model, q, vanilla, chunk=2) for q in qs]
        assert evaluate.mean(data, "mrr") == pytest.approx(mrr)
        assert evaluate.mean(data, "ndcg") == pytest.approx(ndcg)
        assert all(r["failed"] == (r["mrr"] < 1) for r in data)
    assert set(data[0]["uncertainty"]) == set(evaluate.BASELINES)


def hand_rows(cosines, kappas_q, kappas_d):
    return [{"kappa_q": k_q, "top": {"cos": c, "kappa_d": k_d}, "uncertainty": {}}
            for c, k_q, k_d in zip(cosines, kappas_q, kappas_d)]


def test_fixed_kappa_ignores_kappa_and_follows_cosine():
    data = hand_rows([[0.8, 0.5], [0.8, 0.5], [0.6, 0.5]], [100.0, 900.0, 300.0],
                     [[50.0, 800.0], [700.0, 60.0], [200.0, 210.0]])
    evaluate.add_fixed_kappa(data, d=32)
    for name in evaluate.FIXED_KAPPA.values():
        u = [r["uncertainty"][name] for r in data]
        assert u[0] == pytest.approx(u[1])  # same cosines, very different kappas
        assert u[2] > u[0]                  # less similar, so less sure


def test_fixed_kappa_equals_u_when_kappa_is_constant(encoder_dir):  # noqa: F811
    model = VMFRetriever(encoder_dir).eval()  # untrained: one kappa for every text
    data = [evaluate.question_row(model, q) for q in questions(6)]
    evaluate.add_fixed_kappa(data, d=32)
    for r in data:
        for name, fixed in evaluate.FIXED_KAPPA.items():
            assert r["uncertainty"][name] == pytest.approx(r["uncertainty"][fixed], rel=1e-4)


def test_mean_score_is_a_baseline(encoder_dir):  # noqa: F811
    model = VMFRetriever(encoder_dir).eval()
    r = evaluate.question_row(model, questions(1)[0], vanilla=True)
    top = evaluate.question_row(model, questions(1)[0])["top"]
    assert r["uncertainty"]["mean score top 10"] == pytest.approx(-sum(top["cos"]) / len(top["cos"]))


def test_command_reads_a_training_run(monkeypatch, encoder_dir, tmp_path, capsys):  # noqa: F811
    for module in (train, evaluate):
        monkeypatch.setattr(module, "load_nq", lambda *a: (questions(8), questions(6), ["test"]))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    train.main(["--encoder", encoder_dir, "--out", str(tmp_path / "run"), "--epochs", "1", "--m", "2"])
    saved = torch.load(tmp_path / "run" / "best.pt", weights_only=True)

    evaluate.main([str(tmp_path / "run" / "best.pt"), "--n-val", "6"])
    text = capsys.readouterr().out
    assert "vanilla BGE" in text and "learned kappa adds to U top passage" in text
    result = json.loads((tmp_path / "run" / "evaluation.json").read_text(encoding="utf-8"))
    assert result["n_val"] == 6
    assert evaluate.mean(result["questions"]["trained"], "ndcg") == pytest.approx(saved["ndcg"])
