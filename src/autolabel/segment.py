"""Run -> masks/, as `generated` (Data Standard, sections 9 and 10)."""

from __future__ import annotations

import numpy as np

from ..standard import images, jsonio, provenance
from ..standard.layout import SessionDir
from . import TOOL
from .boxes import inside
from .detect import dropped_ids
from .floor import compose, fit_plane, polygons_mask
from .runs import Run, decode_mask


def compose_segmentation(run: Run, session: SessionDir, *, cfg: dict | None = None, dry_run: bool = False) -> dict:
    """Write a mask for every sample a tool may write. Samples without a usable mask are flagged and left alone."""
    cfg = cfg or run.info["config"]
    if run.info["session_id"] != session.id:
        raise ValueError(f"run is for {run.info['session_id']}, not {session.id}")
    info = jsonio.read_json(session.session_json)
    k, environment = info["calibration"]["rgb_intrinsics"], info["environment"]
    if k is None:
        raise ValueError(f"{session.id}: no rgb_intrinsics, so no ground plane")
    seg = cfg["segmentation"]
    group_of = {prompt: name for name, prompts in seg["groups"].items() for prompt in prompts}
    metas = {m["sample_id"]: m for m in session.samples()}
    first = next(iter(metas.values()))
    width, height = first["image"]["width"], first["image"]["height"]
    ego = polygons_mask(cfg["ego"]["polygons"], height, width)
    dropped = dropped_ids(run, cfg, width, height)  # what SigLIP2 dropped is no car, so it cuts no hole in the floor

    frames, planes = [], {}
    for record in run.records():
        s = record["sample_id"]
        if s not in metas or not provenance.generator_may_write(metas[s]["annotations"]["segmentation"]):
            continue
        groups: dict[str, list[np.ndarray]] = {}
        for region in record["regions"]:
            if region["score"] >= seg["min_score"] and region["prompt"] in group_of:
                groups.setdefault(group_of[region["prompt"]], []).append(decode_mask(region["rle"]))
        cars = [decode_mask(o["rle"]) for o in record["objects"] if o["score"] >= cfg["detection"]["min_score"]
                and inside(o["box"], ego) < cfg["detection"]["ego_overlap"] and o["id"] not in dropped]
        frames.append((s, groups, cars))
        if groups.get("floor"):
            floor = np.logical_or.reduce(groups["floor"])
            planes[s] = fit_plane(images.read_depth(session.file("depth", s)), k, floor)
    heights = [p[1] for p in planes.values() if p is not None]

    flags, written = {}, 0
    for s, groups, cars in frames:
        mask, found = compose(groups, cars, planes.get(s), k, environment, ego, seg)
        if found:
            flags[s] = found
        if mask is None:
            continue
        written += 1
        if dry_run:
            continue
        meta = metas[s]
        images.write_mask(session.file("masks", s), mask)
        meta["annotations"]["segmentation"] = provenance.apply(meta["annotations"]["segmentation"], "generated", TOOL,
                                                               note=f"run {run.path.name}")
        jsonio.write_json(session.file("meta", s), meta)
    if not dry_run:
        jsonio.write_json(run.path / "flags-segmentation.json", flags)
    return {"written": written, "no_mask": len(frames) - written, "protected": len(run.info["samples"]) - len(frames),
            "flagged_samples": len(flags), "dropped_objects": len(dropped), "camera_height_m": round(float(np.median(heights)), 3) if heights else None}
