from collections import Counter
from pathlib import Path

from .corpus import Link
from .storage import read_rows

TYPES = ("local", "hierarchical", "cross-reference")


def validated_labels(rows: list[dict], valid_ids: set[str]) -> dict[str, list[str]]:
    labels = {}
    seen = set()
    for row in rows:
        qid = row["id"]
        key = qid.strip().casefold()
        if not key or key in seen:
            raise ValueError(f"Missing or duplicate question ID: {qid}")
        seen.add(key)
        gold = row["gold_section_ids"]
        if (
            not isinstance(gold, list)
            or not gold
            or len(set(gold)) != len(gold)
            or not set(gold) <= valid_ids
        ):
            raise ValueError(f"{qid}: invalid gold IDs")
        labels[qid] = gold
    return labels


def validate_question(
    row: dict, parents: dict[str, str | None], links: list[Link] | None = None
) -> None:
    qid = row["id"]
    gold = row["gold_section_ids"]
    if not row["question"].strip() or not row["reason"].strip():
        raise ValueError(f"{qid}: missing question or reason")

    match row["type"]:
        case "local":
            if len(gold) != 1:
                raise ValueError(f"{qid}: expected one section")
        case "hierarchical":
            evidence = set(row["evidence_section_ids"])
            if len(evidence) < 2 or any(parents.get(sid) not in gold for sid in evidence):
                raise ValueError(f"{qid}: expected at least two children of the rule")
        case "cross-reference":
            source = row["source_section_id"]
            if source not in parents or source in gold or not row["href"] or not row["link_text"]:
                raise ValueError(f"{qid}: invalid reference")
            if links is None:
                return
            matches = [
                link
                for link in links
                if link.source == source
                and link.target in gold
                and link.label == row["link_text"]
                and link.href == row["href"]
                and link.offset == row.get("offset", link.offset)
            ]
            if len(matches) != 1:
                raise ValueError(f"{qid}: ambiguous or missing link")
        case _:
            raise ValueError(f"{qid}: unknown type")


def load_questions(
    path: Path, parents: dict[str, str | None], links: list[Link] | None = None
) -> list[dict]:
    rows = read_rows(path)
    if Counter(q["type"] for q in rows) != Counter({kind: 10 for kind in TYPES}):
        raise ValueError("This benchmark expects 10 questions of each type")
    validated_labels(rows, set(parents))
    if len({q["question"].strip().casefold() for q in rows}) != len(rows):
        raise ValueError("Duplicate question")
    for row in rows:
        validate_question(row, parents, links)
    return rows
