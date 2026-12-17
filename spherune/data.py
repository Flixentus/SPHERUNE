"""
Natural Questions (NQ) data: download, split and batch.

Source: Tevatron/wikipedia-nq on Hugging Face. Each question comes with
Wikipedia passages that answer it (positives) and passages that do not
(negatives).

Download a subset:    python -m spherune.data
Download everything:  python -m spherune.data --full
"""

import argparse
import gzip
import json
import os
import urllib.request
from itertools import islice
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, hf_hub_url
from torch.utils.data import Dataset

REPO = "Tevatron/wikipedia-nq"
REVISION = "37a7d5bb286c76f1b406d76a7434e8eeb4385203"  # pinned so everyone gets the same data
N_TRAIN = 5000
N_DEV = 500


# ============================================================
# 1. Download
# ============================================================

def subset_path(split, n, data_dir="data"):
    return Path(data_dir) / f"nq-{split}-{n}.jsonl.gz"


def fetch(split, n=None, data_dir="data"):
    """
    Return the path of the "train" or "dev" file, downloading it if needed.

    n:    keep only the first n questions, saved in data_dir. Only that part
          of the file is downloaded.
    None: the whole file, saved in the Hugging Face cache.
    """
    name = f"nq-{split}.jsonl.gz"
    if n is None:
        return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION))

    path = subset_path(split, n, data_dir)
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")  # so a broken download is not reused
    url = hf_hub_url(REPO, name, repo_type="dataset", revision=REVISION)
    with urllib.request.urlopen(url, timeout=60) as response:
        with gzip.open(response) as source, gzip.open(part, "wb") as target:
            target.writelines(islice(source, n))
    os.replace(part, path)
    return path


# ============================================================
# 2. Load and split
# ============================================================

def parse_row(row):
    """Turn one raw row into {"query", "positives", "negatives"}."""
    def texts(passages):
        return [f"{p['title']} {p['text']}".strip() for p in passages]

    positive_ids = {p["docid"] for p in row["positive_passages"]}
    negatives = [p for p in row["negative_passages"] if p["docid"] not in positive_ids]
    return {
        "query": row["query"],
        "positives": texts(row["positive_passages"]),
        "negatives": texts(negatives),
    }


def read_questions(path):
    """Read a file, skipping questions without both kinds of passages."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [parse_row(json.loads(line)) for line in f]
    return [r for r in rows if r["positives"] and r["negatives"]]


def split_dev(dev, train):
    """
    Split dev questions into validation (for tuning) and test (for the final
    evaluation), dropping any question that is also in train or repeated.
    """
    seen = {r["query"].strip().lower() for r in train}
    kept = []
    for r in dev:
        key = r["query"].strip().lower()
        if key not in seen:
            seen.add(key)
            kept.append(r)
    return kept[::2], kept[1::2]


def load_nq(n_train=N_TRAIN, n_dev=N_DEV, data_dir="data"):
    """Return (train, validation, test) question lists. None means all questions."""
    train = read_questions(fetch("train", n_train, data_dir))
    dev = read_questions(fetch("dev", n_dev, data_dir))
    return (train, *split_dev(dev, train))


# ============================================================
# 3. Training batches
# ============================================================

class TrainDataset(Dataset):
    """
    One example = (query, d+, d-_1, ..., d-_K) with labels [1, 0, ..., 0].

    The positive and the K negatives are drawn at random each time, so every
    epoch sees different passages. Questions with fewer than K negatives are
    skipped.
    """

    def __init__(self, questions, k=4):
        self.questions = [q for q in questions if len(q["negatives"]) >= k]
        self.k = k

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, i):
        q = self.questions[i]
        positive = q["positives"][torch.randint(len(q["positives"]), ()).item()]
        picks = torch.randperm(len(q["negatives"]))[:self.k].tolist()
        docs = [positive] + [q["negatives"][j] for j in picks]
        return {"query": q["query"], "docs": docs, "labels": [1.0] + [0.0] * self.k}


def collate(examples):
    """
    queries: list of B strings
    docs:    flat list of B * (1+K) strings, ordered query by query
    labels:  tensor (B, 1+K)
    """
    return {
        "queries": [e["query"] for e in examples],
        "docs": [d for e in examples for d in e["docs"]],
        "labels": torch.tensor([e["labels"] for e in examples]),
    }


# ============================================================
# 4. Evaluation
# ============================================================

def eval_example(question):
    """All passages of one question, in the same format as a training example."""
    pos, neg = question["positives"], question["negatives"]
    return {
        "query": question["query"],
        "docs": pos + neg,
        "labels": [1.0] * len(pos) + [0.0] * len(neg),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download NQ and print a summary.")
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-dev", type=int, default=N_DEV)
    parser.add_argument("--full", action="store_true", help="use all questions (1.5 GB)")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    if args.full:
        args.n_train = args.n_dev = None

    splits = load_nq(args.n_train, args.n_dev, args.data_dir)
    for name, questions in zip(("train", "validation", "test"), splits):
        n_docs = sum(len(q["positives"]) + len(q["negatives"]) for q in questions)
        print(f"{name}: {len(questions)} questions, {n_docs / len(questions):.0f} passages each")
