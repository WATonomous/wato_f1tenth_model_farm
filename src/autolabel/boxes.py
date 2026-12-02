"""Boxes ([x1, y1, x2, y2] px, x2/y2 exclusive) and tracks of SAM3 objects."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a, b) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    total = area(a) + area(b) - inter
    return inter / total if total > 0 else 0.0


def union(a, b) -> list[float]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def inside_box(a, b) -> float:
    """Share of box a that lies inside box b."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / area(a) if area(a) > 0 else 0.0


def inside(box, mask: np.ndarray) -> float:
    """Share of the box covered by a mask."""
    h, w = mask.shape
    x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0)
    x2, y2 = min(int(np.ceil(box[2])), w), min(int(np.ceil(box[3])), h)
    return float(mask[y1:y2, x1:x2].mean()) if x2 > x1 and y2 > y1 else 0.0


def build_tracks(records: Iterable[dict], cfg: dict, ego: np.ndarray | None = None) -> list[dict]:
    """Tracks [{"ids", "score", "boxes": {sample_id: box}}] in order of appearance, synonyms merged."""
    tracks: dict[int, dict] = {}
    order: dict[str, int] = {}
    for n, record in enumerate(records):
        order[record["sample_id"]] = n
        for obj in record["objects"]:
            box = obj["box"]
            if min(box[2] - box[0], box[3] - box[1]) < cfg["min_side"]:
                continue
            if ego is not None and inside(box, ego) >= cfg["ego_overlap"]:
                continue
            track = tracks.setdefault(obj["id"], {"ids": [obj["id"]], "score": 0.0, "boxes": {}})
            track["score"] = max(track["score"], obj["score"])
            track["boxes"][record["sample_id"]] = box
    kept: list[dict] = []
    for track in sorted(tracks.values(), key=lambda t: (-len(t["boxes"]), -t["score"])):
        for other in kept:
            same = [s for s in track["boxes"] if s in other["boxes"]
                    and iou(track["boxes"][s], other["boxes"][s]) > cfg["same_iou"]]
            if same and len(same) >= cfg["same_share"] * len(track["boxes"]):
                for s, box in track["boxes"].items():
                    other["boxes"][s] = union(box, other["boxes"][s]) if s in other["boxes"] else box
                other["ids"] += track["ids"]
                other["score"] = max(other["score"], track["score"])
                break
        else:
            kept.append(track)
    kept = [t for t in kept if t["score"] >= cfg["min_score"] and len(t["boxes"]) >= cfg["min_frames"]]
    # SAM3 sometimes also finds a part of a car (its top, its wheels). A track that is only ever inside a bigger car's box
    # is such a part; a second car behind the first shows up on its own somewhere, so it stays.
    limit = cfg.get("part_inside", 0.8)  # runs made before the setting existed

    def part_of(t, o) -> bool:
        return o is not t and all(s in o["boxes"] and area(o["boxes"][s]) > area(b) and inside_box(b, o["boxes"][s]) >= limit
                                  for s, b in t["boxes"].items())

    kept = [t for t in kept if not any(part_of(t, o) for o in kept)]
    return sorted(kept, key=lambda t: min(order[s] for s in t["boxes"]))
