"""Run with: python -m pytest"""
import pytest
import torch
from torch.utils.data import DataLoader

from spherune.data import (
    N_DEV, N_TRAIN, TrainDataset, collate, eval_example, load_nq, parse_row,
    split_dev, subset_path,
)


def question(i, n_pos=2, n_neg=6):
    return {
        "query": f"q{i}",
        "positives": [f"q{i} pos{j}" for j in range(n_pos)],
        "negatives": [f"q{i} neg{j}" for j in range(n_neg)],
    }


def test_parse_row_removes_positives_from_negatives():
    a = {"docid": "1", "title": "T", "text": "a"}
    b = {"docid": "2", "title": "T", "text": "b"}
    row = {"query": "q", "positive_passages": [a], "negative_passages": [a, b]}
    assert parse_row(row) == {"query": "q", "positives": ["T a"], "negatives": ["T b"]}


def test_batches_line_up_with_labels():
    k = 4
    data = TrainDataset([question(i) for i in range(10)], k=k)
    batch = next(iter(DataLoader(data, batch_size=3, shuffle=True, collate_fn=collate)))
    assert len(batch["docs"]) == 3 * (1 + k)
    assert torch.equal(batch["labels"], torch.tensor([[1.0] + [0.0] * k] * 3))
    for i, query in enumerate(batch["queries"]):
        docs = batch["docs"][i * (1 + k):(i + 1) * (1 + k)]
        assert len(set(docs)) == 1 + k
        assert docs[0].startswith(f"{query} pos")
        assert all(d.startswith(f"{query} neg") for d in docs[1:])


def test_questions_with_too_few_negatives_are_skipped():
    assert len(TrainDataset([question(0, n_neg=3), question(1, n_neg=4)], k=4)) == 1


def test_split_has_no_leaks():
    train = [question(0), question(1)]
    dev = [question(i) for i in (1, 2, 3, 3, 4)] + [{**question(0), "query": " Q0 "}]
    val, test = split_dev(dev, train)
    assert [q["query"] for q in val] == ["q2", "q4"]
    assert [q["query"] for q in test] == ["q3"]


@pytest.mark.skipif(
    not (subset_path("train", N_TRAIN).exists() and subset_path("dev", N_DEV).exists()),
    reason="run `python -m spherune.data` first",
)
def test_real_data():
    train, val, test = load_nq()
    names = [{q["query"].strip().lower() for q in s} for s in (train, val, test)]
    assert not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2])
    for q in train + val + test:
        assert not set(q["positives"]) & set(q["negatives"])
    example = eval_example(val[0])
    assert sum(example["labels"]) == len(val[0]["positives"])
    assert len(example["labels"]) == len(example["docs"])
