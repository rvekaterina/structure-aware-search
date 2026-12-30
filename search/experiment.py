from pathlib import Path

from .engine import Engine
from .evaluate import evaluate
from .storage import write_rows


def run(engine: Engine, questions: list[dict], folder: Path) -> None:
    predictions = []
    for row in questions:
        result = engine.search(row["question"])
        for method, order in [("A", result.a), ("B", result.b)]:
            predictions.append(
                {
                    "question_id": row["id"],
                    "method": method,
                    "ranked_section_ids": order[: engine.cfg.top_k],
                }
            )
    write_rows(folder / "predictions.jsonl", predictions)
    evaluate(folder, questions, set(engine.corpus.sections))
