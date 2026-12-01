"""Session -> data/cvat/<session_id>_cvat-NN/: what a person uploads to CVAT.

    images.zip       RGB with a grey border, named <NNNNNN>_<sample_id>.png (NNNNNN: time order)
    annotations.xml  boxes, masks and `flagged` tags ("CVAT 1.1")
    labels.json      the task's labels
    export.json      what was exported and a hash of each annotation; the import checks against it
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from ..autolabel.runs import Run
from ..standard import images, jsonio, labels, provenance, schema
from ..standard.layout import SessionDir, data_dir
from ..standard.validate import validate_session
from . import KINDS, TOOL, annotations
from .annotations import CarBox

GREY = 96
FILES = {"detection": "labels", "segmentation": "masks"}


def read_tracks(session: SessionDir) -> dict:
    return jsonio.read_json(session.tracks_json) if session.tracks_json.is_file() else schema.new_tracks(session.id)


def state(session: SessionDir, meta: dict, kind: str, tracks: dict) -> str:
    """A hash of one sample's annotation: its provenance record, its file and its tracks.json entry."""
    sid = meta["sample_id"]
    path = session.file(FILES[kind], sid)
    entries = jsonio.dumps(tracks["boxes"].get(sid)) if kind == "detection" else ""
    digest = hashlib.sha256((jsonio.dumps(meta["annotations"][kind]) + entries).encode())
    digest.update(path.read_bytes() if path.is_file() else b"no file")
    return digest.hexdigest()


def read_cars(session: SessionDir, meta: dict, tracks: dict) -> list[CarBox]:
    """The sample's whole-car boxes, in label line order."""
    path = session.file("labels", meta["sample_id"])
    if not path.is_file():
        return []
    size = meta["image"]["width"], meta["image"]["height"]
    return [CarBox(e["track_id"], tuple(e["unclipped_xyxy_px"] or box.xyxy_px(*size)), e["occluded"],
                   tracks["tracks"][str(e["track_id"])]["subtype"])
            for box, e in zip(labels.read_labels(path), tracks["boxes"][meta["sample_id"]], strict=True)]


def read_mask(session: SessionDir, meta: dict) -> np.ndarray | None:
    path = session.file("masks", meta["sample_id"])
    return images.read_mask(path) if path.is_file() else None


def read_flags(session: SessionDir, runs: list[str], data=None) -> dict[str, dict[str, list[str]]]:
    """{sample_id: {kind: [reason]}} from the runs' flags files."""
    out: dict[str, dict[str, list[str]]] = {}
    for name in runs:
        run = Run(data_dir(data) / "autolabel" / name)
        if run.info["session_id"] != session.id:
            raise ValueError(f"run {name} is for {run.info['session_id']}, not {session.id}")
        for kind in KINDS:
            path = run.path / f"flags-{kind}.json"
            for sid, found in (jsonio.read_json(path) if path.is_file() else {}).items():
                out.setdefault(sid, {}).setdefault(kind, []).extend(
                    f if isinstance(f, str) else f"car {f['track_id']}: {', '.join(f['reasons'])}" for f in found)
    return out


def export(session: SessionDir, *, kinds=KINDS, statuses=("generated",), samples: list[str] | None = None,
           runs: list[str] = (), flagged: bool = False, limit: int | None = None, data=None,
           dry_run: bool = False) -> dict:
    """Write one export. Only annotations whose status is in `statuses` go out; excluded ones never do."""
    if not set(statuses) <= set(provenance.STATUSES) - {"excluded"}:
        raise ValueError(f"cannot export statuses {sorted(statuses)}")
    if flagged and not runs:
        raise ValueError("--flagged needs --run")
    report = validate_session(session.root)
    if not report.ok:
        raise ValueError(f"{session.id} has {len(report.errors)} validation errors; fix them first: {report.errors[0]}")
    metas = session.samples()
    if samples is not None:
        unknown = sorted(set(samples) - {m["sample_id"] for m in metas})
        if unknown:
            raise ValueError(f"not samples of {session.id}: {unknown}")
        metas = [m for m in metas if m["sample_id"] in set(samples)]
    tracks = read_tracks(session)
    flags = read_flags(session, runs, data)
    chosen = []
    for meta in metas:
        mine = [k for k in KINDS if k in kinds and meta["annotations"][k]["status"] in statuses]
        why = [w for k in mine for w in flags.get(meta["sample_id"], {}).get(k, [])]
        if mine and (why or not flagged):
            chosen.append((meta, mine, why))
    chosen = chosen[:limit]
    if not chosen:
        raise ValueError(f"{session.id}: nothing to export")

    width, height = chosen[0][0]["image"]["width"], chosen[0][0]["image"]["height"]
    cars = {m["sample_id"]: read_cars(session, m, tracks) if "detection" in mine else [] for m, mine, _ in chosen}
    reach = [max(-c.xyxy[0], -c.xyxy[1], c.xyxy[2] - width, c.xyxy[3] - height) for boxes in cars.values() for c in boxes]
    pad = max(max(width, height) // 4, int(np.ceil(max(reach, default=0))) + 8)  # room to drag every box further out
    summary = {"session_id": session.id, "samples": len(chosen), "flagged_samples": sum(bool(w) for *_, w in chosen),
               **{k: sum(k in mine for _, mine, _ in chosen) for k in KINDS}, "pad": pad}
    if dry_run:
        return summary

    root = data_dir(data) / "cvat"
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=root, prefix=".export-"))
    try:
        entries, frames = [], []
        with zipfile.ZipFile(tmp / "images.zip", "w", zipfile.ZIP_STORED) as archive:
            for n, (meta, mine, why) in enumerate(chosen):
                sid = meta["sample_id"]
                name = f"{n:06d}_{sid}.png"
                archive.writestr(name, _padded(images.read_rgb(session.file("rgb", sid)), pad))
                frames.append(annotations.frame_xml(
                    n, name, width, height, pad, cars=cars[sid], why=why,
                    mask=read_mask(session, meta) if "segmentation" in mine else None))
                entries.append({"sample_id": sid, "file": name, "flags": why, "annotations": {
                    k: {"status": meta["annotations"][k]["status"], "state": state(session, meta, k, tracks)}
                    for k in mine}})
        jsonio.write_text(tmp / "annotations.xml", annotations.document(frames))
        jsonio.write_json(tmp / "labels.json", annotations.labels({k for _, mine, _ in chosen for k in mine}))
        jsonio.write_json(tmp / "export.json", {
            "session_id": session.id, "tool": TOOL, "created": jsonio.utc_now(), "image": chosen[0][0]["image"],
            "pad": pad, "tracks": {t: v["subtype"] for t, v in tracks["tracks"].items()}, "samples": entries})
        os.chmod(tmp, 0o755)  # mkdtemp makes it private
        n = 1
        while (root / f"{session.id}_cvat-{n:02d}").exists():
            n += 1
        path = root / f"{session.id}_cvat-{n:02d}"
        tmp.rename(path)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"export": path.name, "path": str(path), **summary}


def _padded(rgb: np.ndarray, pad: int) -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), constant_values=GREY)).save(out, format="PNG")
    return out.getvalue()
