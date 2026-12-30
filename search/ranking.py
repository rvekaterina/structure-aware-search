import re
from collections import defaultdict
from dataclasses import dataclass

from .chunks import Chunk
from .config import Config
from .corpus import Corpus


@dataclass(frozen=True)
class Match:
    score: float
    best_chunk: Chunk
    overlap: int
    cosine: float


def aggregate_scores(scores: list[float], method: str) -> float:
    if method == "max":
        return max(scores)
    if method == "decay":
        return sum(score * 0.5**i for i, score in enumerate(sorted(scores, reverse=True)[:4]))
    raise ValueError(f"Unknown aggregation: {method}")


def group_chunks(chunks: list[Chunk], scores, method: str, *, flat: bool) -> dict[str, Match]:
    candidates = defaultdict(list)
    for chunk, score in zip(chunks, scores, strict=True):
        for sid, length in chunk.overlaps.items():
            candidates[sid].append((float(score), length, chunk))

    matches = {}
    for sid, hits in candidates.items():
        cosine, length, best = min(
            hits, key=lambda hit: (-hit[0], -hit[1] if flat else 0, hit[2].chunk_id)
        )
        score = aggregate_scores([item[0] for item in hits], method)
        matches[sid] = Match(score, best, length, cosine)
    return matches


def baseline(matches: dict[str, Match]) -> list[str]:
    return sorted(matches, key=lambda s: (-matches[s].score, -matches[s].overlap, s))


def ranked(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda s: (-scores[s], s))


NUMBER = re.compile(r"(?:§|\bsection\b|\bраздел\b)\s*(\d+(?:\.\d+)*)\b(?!\.\d)", re.IGNORECASE)


def tree_ranking(
    question: str, corpus: Corpus, matches: dict[str, Match], cfg: Config
) -> list[str]:
    direct = {sid: match.score for sid, match in matches.items()}
    top = set(ranked(direct)[: cfg.parent_candidates])
    named = set(NUMBER.findall(question))
    children = defaultdict(list)
    for section in corpus.sections.values():
        if section.parent_id:
            children[section.parent_id].append(section.section_id)

    final = direct.copy()
    for parent, kids in children.items():
        eligible = [s for s in kids if s in top and corpus.sections[s].number not in named]
        eligible.sort(key=lambda s: (-direct[s], s))
        m, n = len(eligible), len(kids)
        if m >= cfg.min_children and m / n >= cfg.min_fraction:
            lift = direct[eligible[0]] + cfg.child_weight * sum(direct[s] for s in eligible[1:])
            final[parent] = max(direct[parent], lift) if parent in direct else lift
    return ranked(final)
