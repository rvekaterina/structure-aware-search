import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunks import Chunk
from .config import DATA, Config
from .sources import download
from .storage import sha256, write_json, write_rows


def load_encoder(cfg: Config):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from huggingface_hub.constants import HF_HOME
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    spec = json.loads((DATA / "model.json").read_text())
    if (cfg.model, cfg.revision) != (spec["model"], spec["revision"]):
        raise ValueError("Model revision and data/model.json must match")
    folder = Path(HF_HOME) / "structure-aware-search" / cfg.revision
    for name, digest in spec["files"].items():
        target = (folder / name).parent
        target.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{cfg.model}/resolve/{cfg.revision}/{name}"
        download({"url": url, "sha256": digest}, target)
    model = SentenceTransformer(str(folder), device="cpu", local_files_only=True)
    model.tokenizer.backend_tokenizer.no_truncation()
    model.tokenizer.backend_tokenizer.no_padding()
    return model


def check_matrix(matrix: np.ndarray, count: int) -> None:
    if matrix.shape != (count, 384) or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding shape or non-finite value")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5):
        raise ValueError("Expected unit vectors")


def encode(model, texts: list[str], prefix: str) -> np.ndarray:
    inputs = [f"{prefix}: {text}" for text in texts]
    ids = model.tokenizer(inputs, truncation=False, padding=False)["input_ids"]
    if any(len(row) > model.max_seq_length for row in ids):
        raise ValueError("Input exceeds the model limit including its prefix")
    matrix = model.encode(
        inputs,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    check_matrix(matrix, len(inputs))
    return matrix


def index(folder: Path, chunks: list[Chunk], model, cfg: Config, refresh: bool) -> np.ndarray:
    metadata = folder / "chunks.jsonl"
    vectors = folder / "vectors.npy"
    manifest = folder / "manifest.json"
    write_rows(metadata, (asdict(chunk) for chunk in chunks))
    key = {
        "model": cfg.model,
        "revision": cfg.revision,
        "source": sha256(DATA / "sources.json"),
        "parser": sha256(Path(__file__).with_name("corpus.py")),
        "encoder": sha256(Path(__file__)),
        "window": cfg.window,
        "overlap": cfg.overlap,
        "chunks": sha256(metadata),
    }
    if not refresh and vectors.exists() and manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["key"] == key and sha256(vectors) == saved["vectors"]:
            matrix = np.load(vectors, allow_pickle=False)
            check_matrix(matrix, len(chunks))
            return matrix
    print(f"Encoding {len(chunks)} passages for {folder.name} ...", flush=True)
    matrix = encode(model, [chunk.text for chunk in chunks], "passage")
    np.save(vectors, matrix, allow_pickle=False)
    write_json(manifest, {"key": key, "vectors": sha256(vectors)})
    return matrix
