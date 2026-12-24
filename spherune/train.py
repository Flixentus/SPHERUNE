"""
Train the retriever with the total loss

    L = alpha * L_rank + beta * L_kappa_d + gamma * L_kappa_q

Full training:  python -m spherune.train --full --out runs/full
Subset:         python -m spherune.train
Sanity run:     python -m spherune.train --sanity
                (ranking loss only, 64 questions, scored on those same
                questions: loss should get near 0 and MRR near 1)

Writes log.jsonl (one line per evaluation) and best.pt to the --out folder.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from spherune.data import N_DEV, N_TRAIN, TrainDataset, collate, eval_example, load_nq
from spherune.losses import ranking_loss
from spherune.metrics import mrr_at_k, ndcg_at_k
from spherune.model import ENCODER, VMFRetriever
from spherune.regularizer import augmented_mu, kappa_loss, kappa_target
from spherune.score import vmf_score


def batch_scores(model, queries, docs, n):
    """Scores (B, n) for B queries and their n documents each (docs is flat)."""
    B = len(queries)
    mu_q, k_q = model.encode_queries(queries)
    mu_d, k_d = model.encode_docs(docs)
    k_q = k_q.view(B)
    mu_d = mu_d.view(B, n, -1)
    k_d = k_d.view(B, n)
    return vmf_score(mu_q, k_q, mu_d, k_d), k_q, k_d


def total_loss(model, batch, alpha=1.0, beta=0.01, gamma=0.01, m=4, tau=0.05):
    """
    Return (loss, values). values holds the detached parts for logging.
    A kappa loss with weight 0 is skipped, along with its m extra passes.
    """
    values = {}
    # Targets first: they keep no gradients, so they are done before the main
    # pass fills the memory.
    sides = {
        "d": (beta, model.encode_docs, batch["docs"]),
        "q": (gamma, model.encode_queries, batch["queries"]),
    }
    for side, (weight, encode, texts) in sides.items():
        if weight > 0:
            khat, r = kappa_target(augmented_mu(model, encode, texts, m))
            values[f"khat_{side}"], values[f"r_{side}"] = khat, r

    labels = batch["labels"]
    S, k_q, k_d = batch_scores(model, batch["queries"], batch["docs"], labels.shape[1])
    values["kappa_q"], values["kappa_d"] = k_q, k_d
    values["rank"] = ranking_loss(S, labels.to(S.device), tau=tau)
    loss = alpha * values["rank"]
    for side, (weight, _, _) in sides.items():
        if weight > 0:
            part = kappa_loss(values[f"kappa_{side}"], values[f"khat_{side}"])
            values[f"reg_{side}"] = part
            loss = loss + weight * part
    values["loss"] = loss
    return loss, {name: v.detach().float().flatten().cpu() for name, v in values.items()}


def summarize(history):
    """
    Averages over an epoch, plus for each side (q, d):
      spread: std of log kappa, about std / mean. Near 0 means every text gets the same kappa.
      corr:   correlation between log kappa and log kappa_hat over the texts.
              Near 0 means kappa does not follow how stable each text is.
      target_spread: the same as spread, for kappa_hat. It is the most spread
              kappa can get from the regularizer. If it is small too, the
              augmentation makes all texts look about equally stable.
    Both compare texts within a batch only, because kappa also drifts for all
    texts together as training goes on.
    """
    def centered_log(batches):
        logs = [b.clamp_min(1e-6).log() for b in batches]
        return torch.cat([x - x.mean() for x in logs])

    data = {name: torch.cat(v) for name, v in history.items()}
    out = {name: v.mean().item() for name, v in data.items()}
    for side in ("q", "d"):
        log_kappa = centered_log(history[f"kappa_{side}"])
        out[f"spread_{side}"] = log_kappa.std(correction=0).item()
        if f"khat_{side}" in data:
            log_khat = centered_log(history[f"khat_{side}"])
            out[f"target_spread_{side}"] = log_khat.std(correction=0).item()
            pair = torch.stack([log_kappa, log_khat])
            out[f"corr_{side}"] = torch.corrcoef(pair)[0, 1].nan_to_num(0.0).item()
    return out


def describe(s):
    """One readable line from summarize()."""
    line = f"loss {s['loss']:.4f} (rank {s['rank']:.4f}"
    line += "".join(f", k{x} {s[f'reg_{x}']:.3f}" for x in "dq" if f"reg_{x}" in s) + ")"
    for x in "qd":
        line += f" | kappa_{x} {s[f'kappa_{x}']:.0f} spread {s[f'spread_{x}']:.1%}"
        if f"khat_{x}" in s:
            line += f" target {s[f'khat_{x}']:.0f} spread {s[f'target_spread_{x}']:.1%}"
            line += f" R {s[f'r_{x}']:.3f} corr {s[f'corr_{x}']:+.2f}"
    return line


@torch.no_grad()
def evaluate(model, questions, chunk=64, desc="evaluating"):
    """MRR@10 and nDCG@10, ranking all passages of each question."""
    model.eval()
    mrrs, ndcgs = [], []
    for q in tqdm(questions, desc=desc, unit="question", leave=False):
        ex = eval_example(q)
        mu_q, k_q = model.encode_queries([ex["query"]])
        mus, ks = [], []
        for i in range(0, len(ex["docs"]), chunk):
            m, k = model.encode_docs(ex["docs"][i:i + chunk])
            mus.append(m)
            ks.append(k.view(-1))
        mu_d = torch.cat(mus)[None]
        k_d = torch.cat(ks)[None]
        S = vmf_score(mu_q, k_q.view(1), mu_d, k_d)
        y = torch.tensor([ex["labels"]], device=S.device)
        mrrs.append(mrr_at_k(S, y))
        ndcgs.append(ndcg_at_k(S, y))
    return sum(mrrs) / len(mrrs), sum(ndcgs) / len(ndcgs)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the vMF retriever on NQ.")
    p.add_argument("--sanity", action="store_true", help="overfit 64 questions, ranking loss only")
    p.add_argument("--full", action="store_true", help="use all of NQ (1.5 GB download)")
    p.add_argument("--n", type=int, default=None, help="use only the first n training questions")
    p.add_argument("--n-val", type=int, default=250, help="number of validation questions")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="runs/default", help="folder for log.jsonl and best.pt")
    p.add_argument("--encoder", default=ENCODER)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--k", type=int, default=4, help="negatives per query")
    p.add_argument("--alpha", type=float, default=1.0, help="weight of the ranking loss")
    p.add_argument("--beta", type=float, default=0.01, help="weight of L_kappa_d")
    p.add_argument("--gamma", type=float, default=0.01, help="weight of L_kappa_q")
    p.add_argument("--m", type=int, default=4, help="dropout versions per text")
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--lr-enc", type=float, default=1e-5)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=1, help="epochs between evaluations")
    p.add_argument("--log-every", type=int, default=100, help="steps between progress lines")
    p.add_argument("--seed", type=int, default=0)
    if p.parse_args(argv).sanity:
        p.set_defaults(n=64, epochs=30, eval_every=10, beta=0.0, gamma=0.0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    if not args.sanity:
        if (out / "log.jsonl").exists():
            raise SystemExit(f"{out} already has a run. Choose another folder with --out.")
        out.mkdir(parents=True, exist_ok=True)

    def record(entry):
        if not args.sanity:
            with open(out / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sizes = (None, None) if args.full else (N_TRAIN, N_DEV)
    train, val, _ = load_nq(*sizes, args.data_dir)  # the test part stays untouched
    dataset = TrainDataset(train[: args.n], k=args.k)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    eval_questions = dataset.questions if args.sanity else val[: args.n_val]
    eval_name = "train" if args.sanity else "val"
    print(f"device {device} | {len(dataset)} training questions, {len(loader)} steps per epoch | "
          f"{len(eval_questions)} {eval_name} questions for evaluation")

    model = VMFRetriever(args.encoder, max_length=args.max_length).to(device)
    heads = list(model.query_head.parameters()) + list(model.doc_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr_enc},
            {"params": heads, "lr": args.lr_head},
        ],
        weight_decay=0.0,
    )

    mrr, ndcg = evaluate(model, eval_questions, desc=f"untrained {eval_name}")
    start = ndcg
    print(f"untrained | {eval_name} MRR@10 {mrr:.3f} nDCG@10 {ndcg:.3f}")
    record({"args": vars(args), "epoch": 0, "mrr": mrr, "ndcg": ndcg})

    best = (-1.0, 0)  # (nDCG, epoch)
    for epoch in range(1, args.epochs + 1):
        model.train()
        history = defaultdict(list)
        bar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", unit="step")
        for step, batch in enumerate(bar, 1):
            loss, values = total_loss(
                model, batch, args.alpha, args.beta, args.gamma, args.m, args.tau
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for name, v in values.items():
                history[name].append(v)
            bar.set_postfix(loss=f"{values['loss'].item():.4f}", refresh=False)
            if step % args.log_every == 0:
                recent = {name: v[-args.log_every:] for name, v in history.items()}
                bar.write(f"  step {step}/{len(loader)} | {describe(summarize(recent))}")

        summary = summarize(history)
        print(f"epoch {epoch} | {describe(summary)}", flush=True)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            mrr, ndcg = evaluate(model, eval_questions, desc=f"epoch {epoch} {eval_name}")
            print(f"epoch {epoch} | {eval_name} MRR@10 {mrr:.3f} nDCG@10 {ndcg:.3f}", flush=True)
            record({"epoch": epoch, "mrr": mrr, "ndcg": ndcg, **summary})
            if ndcg > best[0]:
                best = (ndcg, epoch)
                if not args.sanity:
                    torch.save({"model": model.state_dict(), "args": vars(args),
                                "epoch": epoch, "mrr": mrr, "ndcg": ndcg}, out / "best.pt")

    print(f"best {eval_name} nDCG@10 {best[0]:.3f} at epoch {best[1]} (untrained: {start:.3f})")


if __name__ == "__main__":
    main()
