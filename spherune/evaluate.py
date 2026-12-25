"""
Does the uncertainty show when the retriever is wrong?

    python -m spherune.evaluate runs/with-kappa/best.pt

Ranks the passages of each validation question, gives the question one
uncertainty number, and checks whether questions with a wrong top passage get
higher uncertainty. The passage scores alone are the baselines to beat. U is
also computed with the same kappa for every text: if the real U is no better
than that, the learned kappa adds nothing to it.
Vanilla BGE (cosine similarity, no training) is included for comparison.

Uses validation questions only; the test questions stay untouched. Writes
evaluation.json, with the values for every question, next to the checkpoint.
"""

import argparse
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm

from spherune.data import N_DEV, N_TRAIN, eval_example, load_nq
from spherune.metrics import mrr_at_k, ndcg_at_k
from spherune.model import VMFRetriever
from spherune.score import vmf_score
from spherune.uncertainty import alignment, score_variance

BASELINES = ("top score", "gap 1st-2nd", "mean score top 10")
# Each U and the same U computed with a constant kappa.
FIXED_KAPPA = {
    "U top passage": "U top, fixed kappa",
    "U mean top 10": "U mean, fixed kappa",
}


# ============================================================
# 1. One row of numbers per question
# ============================================================

@torch.no_grad()
def question_row(model, question, vanilla=False, chunk=64):
    """
    Rank one question's passages. Every entry of "uncertainty" is oriented so
    that higher means less sure.

    vanilla: rank by cosine similarity and ignore kappa. With an untrained
             VMFRetriever this is exactly BGE, because mu starts as BGE's own
             direction.
    """
    ex = eval_example(question)
    mu_q, k_q = model.encode_queries([ex["query"]])
    parts = [model.encode_docs(ex["docs"][i:i + chunk]) for i in range(0, len(ex["docs"]), chunk)]
    mu_d = torch.cat([mu for mu, _ in parts])[None]
    k_d = torch.cat([k for _, k in parts]).view(1, -1)
    k_q = k_q.view(1)

    S = torch.einsum("bd,bnd->bn", mu_q, mu_d) if vanilla else vmf_score(mu_q, k_q, mu_d, k_d)
    y = torch.tensor([ex["labels"]], device=S.device)
    top = S[0].topk(min(10, S.shape[1])).indices
    uncertainty = {
        "top score": -S[0, top[0]].item(),
        "gap 1st-2nd": -(S[0, top[0]] - S[0, top[1]]).item(),
        "mean score top 10": -S[0, top].mean().item(),
    }
    row = {
        "query": ex["query"],
        "mrr": mrr_at_k(S, y),
        "ndcg": ndcg_at_k(S, y),
        "failed": y[0, top[0]].item() == 0,
        "uncertainty": uncertainty,
    }
    if not vanilla:
        args = (mu_q, k_q, mu_d[:, top], k_d[:, top])
        U = score_variance(*args)[0]
        uncertainty["U top passage"] = U[0].item()
        uncertainty["U mean top 10"] = U.mean().item()
        uncertainty["kappa_q"] = -k_q.item()
        uncertainty["kappa_a top passage"] = -alignment(*args)[1][0, 0].item()
        row["kappa_q"] = k_q.item()
        row["top"] = {  # the top 10 passages, best first
            "cos": torch.einsum("bd,bnd->bn", mu_q.double(), mu_d[:, top].double())[0].tolist(),
            "kappa_d": k_d[0, top].tolist(),
        }
    return row


def add_fixed_kappa(rows, d):
    """
    Add U with one kappa for all queries and one for all passages (the
    geometric means over rows), for the same top passages. It can only depend
    on the cosines, so it shows what U says without the learned kappa.

    d: embedding dimension
    """
    def typical(values):
        return torch.tensor(values, dtype=torch.float64).log().mean().exp()

    k_q = typical([r["kappa_q"] for r in rows])
    k_d = typical([k for r in rows for k in r["top"]["kappa_d"]])
    for r in rows:
        cos = torch.tensor(r["top"]["cos"], dtype=torch.float64).clamp(-1, 1)
        # U depends on the directions only through their cosine.
        mu_q, mu_d = cos.new_zeros(1, d), cos.new_zeros(1, len(cos), d)
        mu_q[0, 0] = 1.0
        mu_d[0, :, 0], mu_d[0, :, 1] = cos, (1 - cos ** 2).sqrt()
        U = score_variance(mu_q, k_q.view(1), mu_d, k_d.expand(1, len(cos)))[0]
        r["uncertainty"]["U top, fixed kappa"] = U[0].item()
        r["uncertainty"]["U mean, fixed kappa"] = U.mean().item()


# ============================================================
# 2. How well does an uncertainty spot failures?
# ============================================================

def resample_counts(n, resamples=2000, seed=0):
    """
    How often each of n questions is drawn in each bootstrap resample.
    The first row is the original data: every question once.
    """
    g = torch.Generator().manual_seed(seed)
    draws = torch.randint(n, (resamples, n), generator=g)
    counts = torch.zeros(resamples, n, dtype=torch.float64)
    counts.scatter_add_(1, draws, torch.ones_like(draws, dtype=torch.float64))
    return torch.cat([torch.ones(1, n, dtype=torch.float64), counts])


def auroc(u, failed, counts):
    """
    Chance that a failed question has higher uncertainty than a correct one
    (ties count half), for each row of counts. nan if one group is empty.
    """
    a, b = u[failed][:, None], u[~failed][None]
    wins = (a > b).double() + 0.5 * (a == b).double()
    c_a, c_b = counts[:, failed], counts[:, ~failed]
    return ((c_a @ wins) * c_b).sum(1) / (c_a.sum(1) * c_b.sum(1))


def ranks(x):
    """Ranks from 0; tied values share their average rank."""
    _, group, size = x.unique(return_inverse=True, return_counts=True)
    last = size.cumsum(0).double() - 1
    return (last - (size.double() - 1) / 2)[group]


def spearman(x, y, counts):
    """Rank correlation for each row of counts. 0 if x or y never varies."""
    w = counts / counts.sum(1, keepdim=True)
    x, y = ranks(x), ranks(y)
    dx, dy = x - (w @ x)[:, None], y - (w @ y)[:, None]
    cov, var_x, var_y = (w * dx * dy).sum(1), (w * dx * dx).sum(1), (w * dy * dy).sum(1)
    return torch.where(var_x * var_y > 1e-12, cov / (var_x * var_y).clamp_min(1e-12).sqrt(), 0.0)


def interval(values):
    """[value, low, high]: the original data, then the 95% range of the resamples."""
    low, high = torch.nanquantile(values[1:], torch.tensor([0.025, 0.975], dtype=values.dtype))
    return [values[0].item(), low.item(), high.item()]


def sure_half_ndcg(u, ndcg):
    """Mean nDCG@10 over the half of the questions with the lowest uncertainty."""
    return ndcg[u.argsort(stable=True)[: max(1, len(u) // 2)]].mean().item()


def compare(rows, resamples=2000):
    """
    Statistics for every uncertainty. "vs baseline" is the AUROC minus that of
    the best baseline, on the same resampled questions; "vs fixed kappa" is the
    AUROC of U minus that of U with a constant kappa.
    """
    failed = torch.tensor([r["failed"] for r in rows])
    ndcg = torch.tensor([r["ndcg"] for r in rows], dtype=torch.float64)
    counts = resample_counts(len(rows), resamples)
    values = {
        name: torch.tensor([r["uncertainty"][name] for r in rows], dtype=torch.float64)
        for name in rows[0]["uncertainty"]
    }
    aurocs = {name: auroc(u, failed, counts) for name, u in values.items()}
    best = max(BASELINES, key=lambda name: aurocs[name][0].item())
    stats = {
        name: {
            "auroc": interval(aurocs[name]),
            "vs baseline": None if name in BASELINES else interval(aurocs[name] - aurocs[best]),
            "spearman": interval(spearman(u, ndcg, counts)),
            "sure half ndcg": sure_half_ndcg(u, ndcg),
        }
        for name, u in values.items()
    }
    for name, fixed in FIXED_KAPPA.items():
        if fixed in aurocs:
            stats[name]["vs fixed kappa"] = interval(aurocs[name] - aurocs[fixed])
    return stats


# ============================================================
# 3. Report
# ============================================================

def mean(rows, name):
    return sum(r[name] for r in rows) / len(rows)


def report(title, rows, stats):
    def cell(v):
        return "" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"

    failures = sum(r["failed"] for r in rows)
    print(f"\n{title} | MRR@10 {mean(rows, 'mrr'):.3f} nDCG@10 {mean(rows, 'ndcg'):.3f} | "
          f"top passage wrong for {failures} of {len(rows)} questions")
    print(f"  {'uncertainty':<20} {'AUROC':<24} {'vs best baseline':<24} "
          f"{'Spearman with nDCG':<24} nDCG, surest half")
    for name, s in stats.items():
        label = name + (" *" if name in BASELINES else "")
        print(f"  {label:<20} {cell(s['auroc']):<24} {cell(s['vs baseline']):<24} "
              f"{cell(s['spearman']):<24} {s['sure half ndcg']:.3f}")
    for name, s in stats.items():
        if "vs fixed kappa" in s:
            print(f"  learned kappa adds to {name}: AUROC {cell(s['vs fixed kappa'])}")


def spread(values):
    """Std of log values, about std / mean."""
    return torch.tensor(values, dtype=torch.float64).log().std(correction=0).item()


def main(argv=None):
    p = argparse.ArgumentParser(description="Check whether uncertainty predicts ranking errors.")
    p.add_argument("checkpoint", help="best.pt written by spherune.train")
    p.add_argument("--full", action="store_true",
                   help="use the full NQ files even if the model was trained on the subset")
    p.add_argument("--n-val", type=int, default=1000, help="use at most this many validation questions")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    trained = saved["args"]
    full = args.full or trained["full"]
    _, val, _ = load_nq(*((None, None) if full else (N_TRAIN, N_DEV)), args.data_dir)
    val = val[: args.n_val]
    print(f"device {device} | {len(val)} validation questions | "
          f"{args.checkpoint} from epoch {saved['epoch']}")

    # A new VMFRetriever is vanilla BGE; the trained weights are loaded after.
    model = VMFRetriever(trained["encoder"], max_length=trained["max_length"]).to(device).eval()
    vanilla = [question_row(model, q, vanilla=True)
               for q in tqdm(val, desc="vanilla", unit="question", leave=False)]
    model.load_state_dict(saved["model"])
    ours = [question_row(model, q) for q in tqdm(val, desc="trained", unit="question", leave=False)]
    add_fixed_kappa(ours, model.encoder.config.hidden_size)

    results = {"vanilla": compare(vanilla), "trained": compare(ours)}
    report("vanilla BGE", vanilla, results["vanilla"])
    report("our model", ours, results["trained"])

    change = torch.tensor([a["ndcg"] - b["ndcg"] for a, b in zip(ours, vanilla)], dtype=torch.float64)
    counts = resample_counts(len(val))
    gain = interval(counts @ change / len(val))
    kappa_spread = {
        "q": spread([r["kappa_q"] for r in ours]),
        "d": spread([r["top"]["kappa_d"][0] for r in ours]),
    }
    print(f"\nnDCG@10, our model minus vanilla: {gain[0]:+.3f} [{gain[1]:+.3f}, {gain[2]:+.3f}]")
    print(f"kappa spread between questions: queries {kappa_spread['q']:.1%}, "
          f"top passages {kappa_spread['d']:.1%}")
    print("* baseline: needs no vMF. Brackets: 95% range. AUROC 0.5 = guessing, 1 = perfect. "
          "Spearman: closer to -1 is better.")
    print("Compare vanilla with our model by nDCG, not AUROC: they fail on different questions.")

    out = Path(args.checkpoint).parent / "evaluation.json"
    out.write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "epoch": saved["epoch"], "n_val": len(val), "full": full,
        "ndcg_gain": gain, "kappa_spread": kappa_spread, "results": results,
        "questions": {"vanilla": vanilla, "trained": ours},
    }), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
