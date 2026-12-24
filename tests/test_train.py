"""Run with: python -m pytest. Uses the tiny random encoder from test_model."""
import json

import pytest
import torch
from test_model import encoder_dir  # noqa: F401  (pytest fixture)

from spherune import train
from spherune.data import TrainDataset, collate
from spherune.losses import ranking_loss
from spherune.model import VMFRetriever
from spherune.regularizer import kappa_loss

WORDS = "red blue fox jumps over the lazy dog".split()


def questions(n):
    return [
        {
            "query": f"{WORDS[i % 8]} {WORDS[(i + 3) % 8]}",
            "positives": [f"{WORDS[i % 8]} fox jumps"],
            "negatives": [f"{WORDS[(i + j) % 8]} lazy dog" for j in range(1, 6)],
        }
        for i in range(n)
    ]


@pytest.fixture
def model(encoder_dir):  # noqa: F811
    torch.manual_seed(0)
    return VMFRetriever(encoder_dir, query_prefix="").train()


@pytest.fixture
def batch():
    data = TrainDataset(questions(3), k=4)
    return collate([data[i] for i in range(3)])


def test_total_is_the_weighted_sum_of_its_parts(model, batch):
    loss, v = train.total_loss(model, batch, alpha=2.0, beta=0.3, gamma=0.5, m=3)
    expected = 2.0 * v["rank"] + 0.3 * v["reg_d"] + 0.5 * v["reg_q"]
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    # beta belongs to documents (3 x 5 texts) and gamma to queries (3 texts)
    assert v["khat_d"].shape == (15,) and v["khat_q"].shape == (3,)
    assert v["reg_d"].item() == pytest.approx(kappa_loss(v["kappa_d"], v["khat_d"]).item())
    assert v["reg_q"].item() == pytest.approx(kappa_loss(v["kappa_q"], v["khat_q"]).item())


def test_zero_weights_leave_only_the_ranking_loss(model, batch, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("extra passes should be skipped")

    monkeypatch.setattr(train, "augmented_mu", fail)
    loss, v = train.total_loss(model, batch, beta=0.0, gamma=0.0)
    assert loss.item() == pytest.approx(v["rank"].item())
    assert not any(name.startswith(("khat", "reg")) for name in v)
    model.eval()
    S, _, _ = train.batch_scores(model, batch["queries"], batch["docs"], 5)
    _, v = train.total_loss(model, batch, beta=0.0, gamma=0.0, tau=0.1)
    assert v["rank"].item() == pytest.approx(ranking_loss(S, batch["labels"], 0.1).item(), rel=1e-4)


def test_kappa_losses_reach_both_heads(model, batch):
    loss, _ = train.total_loss(model, batch, alpha=0.0, beta=1.0, gamma=1.0)
    loss.backward()
    for head in (model.query_head, model.doc_head):
        assert head.kappa[-2].bias.grad.abs().item() > 0


def test_summary_spread_and_correlation():
    kappa = torch.tensor([100.0, 200.0, 400.0])
    history = {
        "kappa_q": [kappa], "khat_q": [kappa * 3],          # follows its target
        "kappa_d": [torch.full((3,), 5.0)], "khat_d": [kappa],  # same for every text
    }
    s = train.summarize(history)
    assert s["corr_q"] == pytest.approx(1.0) and s["spread_q"] > 0.5
    assert s["corr_d"] == 0.0 and s["spread_d"] == 0.0
    # kappa_hat differs between texts on both sides, by the same amount.
    assert s["target_spread_q"] == pytest.approx(s["spread_q"])
    assert s["target_spread_d"] == pytest.approx(s["spread_q"])


def test_summary_ignores_drift_between_batches():
    # kappa rises for all texts together but never differs between texts.
    khat = torch.tensor([100.0, 200.0, 400.0])
    history = {
        f"{name}_{side}": values
        for side in "qd"
        for name, values in (
            ("kappa", [torch.full((3,), 800.0), torch.full((3,), 3000.0)]),
            ("khat", [khat, khat * 2]),
        )
    }
    s = train.summarize(history)
    assert s["spread_q"] == pytest.approx(0.0, abs=1e-5)
    # kappa_hat doubles between batches; only its spread within a batch counts.
    assert s["target_spread_q"] == pytest.approx(torch.tensor([1.0, 2.0, 4.0]).log().std(correction=0).item())
    assert s["kappa_q"] == pytest.approx(1900.0)


def run(monkeypatch, encoder_dir, tmp_path, *extra):  # noqa: F811
    monkeypatch.setattr(train, "load_nq", lambda *a: (questions(8), questions(4), None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = tmp_path / "run"
    train.main(["--encoder", encoder_dir, "--out", str(out), "--batch-size", "4",
                "--m", "2", *extra])
    return out


def test_full_run_logs_and_saves_a_loadable_model(monkeypatch, encoder_dir, tmp_path):  # noqa: F811
    out = run(monkeypatch, encoder_dir, tmp_path, "--epochs", "2", "--log-every", "1")
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [entry["epoch"] for entry in log] == [0, 1, 2]
    assert log[0]["args"]["beta"] == 0.01 and "reg_d" in log[1]

    saved = torch.load(out / "best.pt", weights_only=True)
    assert saved["ndcg"] == max(entry["ndcg"] for entry in log[1:])
    model = VMFRetriever(encoder_dir)
    model.load_state_dict(saved["model"])
    assert train.evaluate(model, questions(4))[1] == pytest.approx(saved["ndcg"])

    with pytest.raises(SystemExit):  # never overwrite an earlier run
        run(monkeypatch, encoder_dir, tmp_path, "--epochs", "1")


def test_sanity_run_uses_ranking_only_and_writes_nothing(monkeypatch, encoder_dir, tmp_path, capsys):  # noqa: F811
    out = run(monkeypatch, encoder_dir, tmp_path, "--sanity", "--epochs", "1")
    assert not out.exists()
    assert "target" not in capsys.readouterr().out
    args = train.parse_args(["--sanity"])
    assert (args.n, args.epochs, args.beta, args.gamma) == (64, 30, 0.0, 0.0)
