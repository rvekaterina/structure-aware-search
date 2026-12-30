import json
import shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from .config import DATA
from .storage import sha256


def download(spec: dict, directory: Path) -> Path:
    path = directory / spec["url"].split("/")[-1]
    if path.exists() and sha256(path) == spec["sha256"]:
        return path
    print(f"Downloading {path.name} ...", flush=True)
    partial = path.with_suffix(".part")
    with urlopen(spec["url"], timeout=120) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    if sha256(partial) != spec["sha256"]:
        raise ValueError(f"Unexpected checksum for {path.name}")
    partial.replace(path)
    return path


def prepare_sources(raw: Path) -> dict:
    spec = json.loads((DATA / "sources.json").read_text())
    (raw / "reference").mkdir(parents=True, exist_ok=True)
    with ZipFile(download(spec["html"], raw)) as archive:
        root = f"python-{spec['version']}-docs-html/"
        for name in ["contents.html"] + ["reference/" + f for f in spec["chapters"]]:
            (raw / name).write_bytes(archive.read(root + name))
    return spec
