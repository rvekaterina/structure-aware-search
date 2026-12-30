import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / ".cache"
RESULTS = ROOT / "results"


@dataclass(frozen=True)
class Config:
    model: str
    revision: str
    window: int
    overlap: int
    aggregation_method: str
    parent_candidates: int
    min_children: int
    min_fraction: float
    child_weight: float
    top_k: int

    @classmethod
    def load(cls, path: Path = ROOT / "config.json") -> "Config":
        cfg = cls(**json.loads(path.read_text(encoding="utf-8")))
        if not 0 <= cfg.overlap < cfg.window:
            raise ValueError("Require 0 <= overlap < window")
        if cfg.aggregation_method not in {"max", "decay"}:
            raise ValueError("Choose max or decay")
        if cfg.top_k != 10 or cfg.min_children < 1 or not 0 < cfg.min_fraction <= 1:
            raise ValueError("Invalid top_k or tree thresholds")
        return cfg
