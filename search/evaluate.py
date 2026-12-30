import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .questions import TYPES, validated_labels
from .storage import read_rows


def first_rank(order: list[str], gold: list[str]) -> int | None:
    return next((i for i, sid in enumerate(order, 1) if sid in gold), None)


def metrics(rank: int | None) -> tuple[int, float]:
    if rank is None or rank > 10:
        return 0, 0.0
    return int(rank <= 5), 1 / rank


def collect_scores(
    questions: list[dict], predictions: list[dict], methods: str, valid_ids: set[str]
) -> dict[str, np.ndarray]:
    labels = validated_labels(questions, valid_ids)
    expected = {(qid, method) for qid in labels for method in methods}
    scores = {}
    for row in predictions:
        qid, method = row["question_id"], row["method"]
        key = qid, method
        if key not in expected or key in scores:
            raise ValueError(f"Unknown or duplicate prediction {key}")
        order = row["ranked_section_ids"]
        if (
            not isinstance(order, list)
            or len(order) > 10
            or len(order) != len(set(order))
            or set(order) - valid_ids
        ):
            raise ValueError(f"Invalid ranked IDs in {key}")
        scores[key] = metrics(first_rank(order, labels[qid]))
    missing = expected - scores.keys()
    if missing:
        raise ValueError(f"Missing predictions: {missing}")
    return {m: np.array([scores[q["id"], m] for q in questions]) for m in methods}


def write_csv(path: Path, header: list, rows: list) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(f"{v:.6f}" if isinstance(v, float) else v for v in row)


def evaluate(folder: Path, questions: list[dict], valid_ids: set[str]) -> None:
    values = collect_scores(questions, read_rows(folder / "predictions.jsonl"), "AB", valid_ids)
    groups = defaultdict(list)
    for i, question in enumerate(questions):
        groups[question["type"]].append(i)
    summary = []
    for group in ("all", *TYPES):
        ids = list(range(len(questions))) if group == "all" else groups[group]
        for method, scores in values.items():
            hit, mrr = scores[ids].mean(axis=0)
            summary.append([group, method, len(ids), hit, mrr])
    write_csv(folder / "metrics.csv", ["group", "method", "questions", "Hit@5", "MRR@10"], summary)
