"""Auto-label runs: what SAM3 found on a session, in data/autolabel/<run>/.

    autolabel.json             session, samples, config, status
    chunks/<n>.jsonl           one line per sample; written whole, so an interrupted run resumes at a chunk
    flags-detection.json, flags-segmentation.json   what the composers want a person to look at
    verify/<n>.json            SigLIP2's scores (verify.py); dropped-detection.json is what they removed

One line: {"sample_id", "objects": [{"id", "prompt", "score", "box", "rle"}], "regions": [{"prompt", "score", "rle"}]}.
"""

from __future__ import annotations

import base64
import json
import tomllib
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from ..standard.jsonio import read_json, utc_now, write_json, write_text
from ..standard.layout import SessionDir, data_dir
from . import TOOL
from .boxes import iou

ID_STRIDE = 1_000_000  # chunk i's object ids start at i * ID_STRIDE, so they never collide


def load_config(path: str | Path | None = None) -> dict:
    return tomllib.loads(Path(path or Path(__file__).with_name("config.toml")).read_text(encoding="utf-8"))


def encode_mask(mask: np.ndarray) -> dict:
    packed = zlib.compress(np.packbits(np.asarray(mask, bool)).tobytes(), 6)
    return {"size": list(mask.shape), "bits": base64.b64encode(packed).decode("ascii")}


def decode_mask(rle: dict) -> np.ndarray:
    h, w = rle["size"]
    bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(rle["bits"])), np.uint8), count=h * w)
    return bits.reshape(h, w).astype(bool)


def plan_chunks(total: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """[(start, end)), each chunk starting `overlap` frames before the previous one ends."""
    if size <= overlap:
        raise ValueError("chunks.size must be larger than chunks.overlap")
    out, start = [], 0
    while total:
        end = min(start + size, total)
        out.append((start, end))
        if end >= total:
            break
        start = end - overlap
    return out


class Run:
    """One run folder. `Run.create` starts one; `Run(path)` opens it."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.info: dict[str, Any] = read_json(self.path / "autolabel.json")

    @classmethod
    def create(cls, session: SessionDir, config: dict, data: str | Path | None = None, *, mode: str = "video",
               limit: int | None = None, weights: str | None = None) -> "Run":
        samples = [m["sample_id"] for m in session.samples()][:limit]
        if not samples:
            raise ValueError(f"{session.root} has no samples")
        root = data_dir(data) / "autolabel"
        n = 1
        while (root / f"{session.id}_sam3-{n:02d}").exists():
            n += 1
        path = root / f"{session.id}_sam3-{n:02d}"
        path.mkdir(parents=True)
        write_json(path / "autolabel.json", {
            "session_id": session.id, "tool": TOOL, "created": utc_now(), "mode": mode, "weights": weights,
            "samples": samples, "config": config,
            "chunks": plan_chunks(len(samples), config["chunks"]["size"], config["chunks"]["overlap"])})
        return cls(path)

    def _chunk(self, i: int) -> Path:
        return self.path / "chunks" / f"{i:03d}.jsonl"

    def missing(self) -> list[int]:
        return [i for i in range(len(self.info["chunks"])) if not self._chunk(i).is_file()]

    def fill(self, backend: Callable[[list[str]], Iterable[dict]]) -> None:
        """Run `backend` on every chunk not done yet. backend(sample_ids) yields one line dict per sample, in order."""
        for i in self.missing():
            start, end = self.info["chunks"][i]
            ids = self.info["samples"][start:end]
            lines = list(backend(ids))
            if [line["sample_id"] for line in lines] != ids:
                raise ValueError(f"chunk {i}: the backend's samples differ from the chunk's")
            write_text(self._chunk(i), "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines))

    def records(self) -> Iterator[dict]:
        """Every sample once, in time order. Objects that continue across a chunk boundary keep one id."""
        if self.missing():
            raise ValueError(f"{self.path.name}: chunks {self.missing()} are not done; resume the run first")
        previous: dict[str, list[dict]] = {}
        for i in range(len(self.info["chunks"])):
            lines = [json.loads(s) for s in self._chunk(i).read_text(encoding="utf-8").splitlines()]
            for line in lines:
                for obj in line["objects"]:
                    obj["id"] += i * ID_STRIDE
            links = _link({k: v for k, v in previous.items()},
                          {line["sample_id"]: line["objects"] for line in lines if line["sample_id"] in previous})
            current = {}
            for line in lines:
                for obj in line["objects"]:
                    obj["id"] = links.get(obj["id"], obj["id"])
                current[line["sample_id"]] = line["objects"]
                if line["sample_id"] not in previous:
                    yield line
            previous = current


def _link(previous: dict[str, list[dict]], current: dict[str, list[dict]], threshold: float = 0.5) -> dict[int, int]:
    """{new id: old id} for objects of the shared frames with a mean IoU above threshold, best first, one to one."""
    overlaps: dict[tuple[int, int], list[float]] = {}
    for sample, objects in current.items():
        for a in objects:
            for b in previous.get(sample, []):
                overlaps.setdefault((a["id"], b["id"]), []).append(iou(a["box"], b["box"]))
    mapping: dict[int, int] = {}
    for mean, a, b in sorted(((sum(v) / len(v), a, b) for (a, b), v in overlaps.items()), reverse=True):
        if mean > threshold and a not in mapping and b not in mapping.values():
            mapping[a] = b
    return mapping
