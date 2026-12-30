from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

from .config import Config
from .corpus import Corpus, Section


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    start: int
    end: int
    text: str
    overlaps: dict[str, int]
    section_spans: dict[str, tuple[int, int]] = field(default_factory=dict)


def windows(length: int, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    if not 0 <= overlap < size:
        raise ValueError("Invalid overlap")
    for start in range(0, length, size - overlap):
        end = min(start + size, length)
        yield start, end
        if end == length:
            break


def split_stream(sections: list[Section], tokenizer, cfg: Config) -> Iterator[dict]:
    text = "\n".join(section.text for section in sections)
    offsets = tokenizer.backend_tokenizer.encode(text, add_special_tokens=False).offsets
    starts = []
    position = 0
    for section in sections:
        starts.append(position)
        position += len(section.text) + 1
    owners = []
    for left, right in offsets:
        i = bisect_right(starts, right - 1) - 1
        section_end = starts[i] + len(sections[i].text)
        owners.append(i if left < section_end else None)
    for start, end in windows(len(offsets), cfg.window, cfg.overlap):
        left, right = offsets[start][0], offsets[end - 1][1]
        counts = Counter(i for i in owners[start:end] if i is not None)
        spans = {}
        for i in counts:
            section = sections[i]
            first = max(left, starts[i])
            last = min(right, starts[i] + len(section.text))
            spans[section.section_id] = (first - left, last - left)
        yield {
            "start": start,
            "end": end,
            "text": text[left:right],
            "overlaps": {sections[i].section_id: count for i, count in counts.items()},
            "section_spans": spans,
        }


def make_chunks(corpus: Corpus, tokenizer, cfg: Config) -> tuple[list[Chunk], list[Chunk]]:
    sections = list(corpus.sections.values())
    flat = [
        Chunk(f"A{i:04d}", **row)
        for i, row in enumerate(split_stream(sections, tokenizer, cfg), 1)
    ]
    structured = []
    for section in sections:
        for row in split_stream([section], tokenizer, cfg):
            structured.append(Chunk(f"B{len(structured) + 1:04d}", **row))
    for chunks in (flat, structured):
        if {s for chunk in chunks for s in chunk.overlaps} != corpus.sections.keys():
            raise ValueError("Some sections have no tokens")
    return flat, structured
