"""
Step 6: sanity run. Train with the ranking loss only on a tiny subset.
It should overfit: loss near 0 and MRR near 1 on those same questions.

Run:  python -m spherune.train
"""

import argparse
import random

import torch
from torch.utils.data import DataLoader

from spherune.data import N_TRAIN, TrainDataset, collate, eval_example, fetch, read_questions
from spherune.losses import ranking_loss
from spherune.metrics import mrr_at_k, ndcg_at_k
from spherune.model import VMFRetriever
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


@torch.no_grad()
def evaluate(model, questions, chunk=64):
    """MRR@10 and nDCG@10, ranking all passages of each question."""
    model.eval()
    mrrs, ndcgs = [], []
    for q in questions:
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=64, help="number of training questions")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--k", type=int, default=4, help="negatives per query")
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--lr-enc", type=float, default=1e-5)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    questions = read_questions(fetch("train", N_TRAIN))[: args.n]
    dataset = TrainDataset(questions, k=args.k)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    print(f"{len(dataset)} training questions, {len(loader)} steps per epoch")

    model = VMFRetriever(max_length=args.max_length).to(device)
    heads = list(model.query_head.parameters()) + list(model.doc_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr_enc},
            {"params": heads, "lr": args.lr_head},
        ],
        weight_decay=0.0,
    )

    mrr, ndcg = evaluate(model, dataset.questions)
    print(f"epoch  0 | start | MRR@10 {mrr:.3f} | nDCG@10 {ndcg:.3f}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, steps = 0.0, 0
        kq_sum = kd_sum = 0.0
        for batch in loader:
            n = args.k + 1
            y = batch["labels"].to(device)
            S, k_q, k_d = batch_scores(model, batch["queries"], batch["docs"], n)
            loss = ranking_loss(S, y, tau=args.tau)

            optimizer.zero_grad()
            loss.backward()
            if epoch == 1 and steps == 0:
                g = model.query_head.kappa[-2].bias.grad
                print(f"kappa head gradient norm (must be > 0): {g.norm().item():.3e}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total += loss.item()
            steps += 1
            kq_sum += k_q.mean().item()
            kd_sum += k_d.mean().item()

        line = (f"epoch {epoch:2d} | loss {total / steps:.4f} | "
                f"kappa_q {kq_sum / steps:.0f} | kappa_d {kd_sum / steps:.0f}")
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            mrr, ndcg = evaluate(model, dataset.questions)
            line += f" | MRR@10 {mrr:.3f} | nDCG@10 {ndcg:.3f}"
        print(line)


if __name__ == "__main__":
    main()