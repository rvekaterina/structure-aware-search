from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunks import Chunk, make_chunks
from .config import Config
from .corpus import Corpus
from .embeddings import encode, index, load_encoder
from .ranking import Match, baseline, group_chunks, tree_ranking


@dataclass
class Index:
    chunks: list[Chunk]
    vectors: np.ndarray

    def match(self, query: np.ndarray, cfg: Config, *, flat: bool) -> dict[str, Match]:
        scores = self.vectors @ query
        return group_chunks(self.chunks, scores, cfg.aggregation_method, flat=flat)


@dataclass
class SearchResult:
    a: list[str]
    b: list[str]


class Engine:
    def __init__(self, corpus: Corpus, cfg: Config, cache: Path, refresh=False):
        self.corpus = corpus
        self.cfg = cfg
        self.model = load_encoder(cfg)
        flat, structured = make_chunks(corpus, self.model.tokenizer, cfg)
        self.flat = Index(flat, index(cache / "indexes/baseline", flat, self.model, cfg, refresh))
        self.structured = Index(
            structured, index(cache / "indexes/structure", structured, self.model, cfg, refresh)
        )

    def search(self, question: str) -> SearchResult:
        vector = encode(self.model, [question], "query")[0]
        flat = self.flat.match(vector, self.cfg, flat=True)
        structured = self.structured.match(vector, self.cfg, flat=False)
        order = tree_ranking(question, self.corpus, structured, self.cfg)
        return SearchResult(baseline(flat), order)
