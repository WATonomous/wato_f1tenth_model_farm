"""A CVAT export -> labels/, tracks.json, masks/ and provenance (Data Standard, sections 8-10).

Only finished frames count: those with a `done` tag, or every frame in the file with all_frames. An annotation that came
back unchanged becomes `reviewed`, a changed one `corrected`. Anything that changed here since the export is left alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..standard import ids, images, jsonio, labels, provenance, schema
from ..standard.issues import ERROR
from ..standard.layout import SessionDir, data_dir
from ..standard.validate import validate_session
from . import KINDS, annotations
from .annotations import DONE, CarBox, Frame
from .export import read_cars, read_mask, read_tracks, state

TOLERANCE = 0.1  # px; CVAT writes two decimals
SNAP = 1.0       # px; a box drawn less than this past the image edge is not truncated


@dataclass
class Detection:
    changed: bool
    rows: list[labels.Box]
    entries: list[dict]


def import_review(name: str, file: str | Path, by: str, *, all_frames: bool = False, overwrite_corrected: bool = False,
                  data=None, dry_run: bool = False) -> dict:
    """Read the CVAT export `file` of export `name` into its session. Returns a summary."""
    if not ids.is_member_id(by):
        raise ValueError(f"by must be a GitHub username, not {by!r}")
    if Path(name).name != name:
        raise ValueError(f"not an export name: {name!r}")
    info = jsonio.read_json(data_dir(data) / "cvat" / name / "export.json")
    session, pad = SessionDir.for_id(info["session_id"], data), info["pad"]
    width, height = info["image"]["width"], info["image"]["height"]
    frames = annotations.read(annotations.read_bytes(file), width, height, pad, {e["file"] for e in info["samples"]})
    report = validate_session(session.root)
    if not report.ok:
        raise ValueError(f"{session.id} has {len(report.errors)} validation errors; fix them first: {report.errors[0]}")
    tracks = read_tracks(session)

    summary = {"frames": len(frames), "not_done": 0, "reviewed": dict.fromkeys(KINDS, 0),
               "corrected": dict.fromkeys(KINDS, 0), "unchanged": 0, "already_imported": 0, "new_tracks": [],
               "reused_tracks": [], "emptied_masks": [], "skipped": []}

    def skip(sid: str, kind: str, reason: str) -> None:
        summary["skipped"].append({"sample_id": sid, "kind": kind, "reason": reason})

    work: list[tuple[dict, dict, Frame]] = []
    for entry in info["samples"]:
        frame, path = frames.get(entry["file"]), session.file("meta", entry["sample_id"])
        if frame is None:
            continue
        if not (all_frames or DONE in frame.tags):
            summary["not_done"] += 1
        elif not path.is_file():
            for kind in entry["annotations"]:
                skip(entry["sample_id"], kind, "not a sample of the session any more")
        else:
            work.append((entry, jsonio.read_json(path), frame))
    _refuse_empty(session, work, tracks)

    start = tracks
    votes = _subtype_votes(work, info["tracks"], tracks)
    subtypes = {t: next(iter(v)) for t, v in votes.items() if len(v) == 1}
    for entry, meta, frame in work:
        sid, plan = entry["sample_id"], {}
        for kind in KINDS:
            exported = entry["annotations"].get(kind)
            if exported is None:
                if frame.drawn(kind):
                    skip(sid, kind, "drawn in CVAT, but this annotation was not exported")
                continue
            try:
                if kind in frame.problems:
                    raise ValueError("; ".join(frame.problems[kind]))
                record = meta["annotations"][kind]
                fresh = state(session, meta, kind, tracks) == exported["state"]
                if not fresh and record["status"] not in provenance.MEMBER_STATUSES:
                    raise ValueError(f"changed since the export (now {record['status']})")
                if kind == "detection":
                    result = _detection(session, meta, frame.cars, start, votes)
                    changed = result.changed or record["status"] == "none"  # no cars, said by a member
                else:
                    result, old = frame.mask(width, height, pad), read_mask(session, meta)
                    if old is None and not frame.masks:
                        raise ValueError("no mask was drawn")
                    changed = old is None or not np.array_equal(result, old)
                    if changed and not result.any() and old is not None and old.any():
                        summary["emptied_masks"].append(sid)
                if not fresh:
                    if changed:
                        raise ValueError(f"changed since the export (now {record['status']})")
                    summary["already_imported"] += 1
                elif changed:
                    if record["status"] == "corrected" and not overwrite_corrected:
                        raise ValueError("already corrected; --overwrite-corrected replaces it")
                    plan[kind] = ("corrected", result)
                elif record["status"] == "generated":
                    plan[kind] = ("reviewed", result)
                else:
                    summary["unchanged"] += 1
                if kind in plan:
                    meta["annotations"][kind] = provenance.apply(record, plan[kind][0], by, note=f"cvat {name}")
            except ValueError as e:
                plan.pop(kind, None)
                skip(sid, kind, str(e))
        if not plan:
            continue
        new_tracks = tracks
        if plan.get("detection", ("",))[0] == "corrected":
            new_tracks = _with_entries(tracks, sid, plan["detection"][1].entries, subtypes)
            added = [int(t) for t in new_tracks["tracks"] if t not in tracks["tracks"]]
            summary["new_tracks"] += added
            summary["reused_tracks"] = sorted({*summary["reused_tracks"], *(
                e["track_id"] for e in plan["detection"][1].entries
                if str(e["track_id"]) in tracks["tracks"] and str(e["track_id"]) not in info["tracks"]
                and e["track_id"] not in summary["new_tracks"])})
        if not dry_run:
            _write(session, meta, plan, new_tracks if new_tracks is not tracks else None)
        tracks = new_tracks
        for kind, (status, _) in plan.items():
            summary[status][kind] += 1
    if not dry_run:
        summary["validation_errors"] = [str(i) for i in validate_session(session.root).errors]
    return summary


def _refuse_empty(session: SessionDir, work, tracks: dict) -> None:
    """A task whose annotations.xml was never uploaded looks like a person deleted everything."""
    if any(frame.drawn(kind) for _, _, frame in work for kind in KINDS):
        return
    for entry, meta, _ in work:
        mask = read_mask(session, meta) if "segmentation" in entry["annotations"] else None
        if (mask is not None and mask.any()) or ("detection" in entry["annotations"] and read_cars(session, meta, tracks)):
            raise ValueError("the file has no boxes or masks at all; was annotations.xml uploaded to the CVAT task?")


def _subtype_votes(work, exported: dict, tracks: dict) -> dict[str, set[str]]:
    """{track: the subtypes its finished boxes carry}, where they change it. One value is a change, more are a conflict.

    `unknown` says nothing, so setting the subtype of a new car on one box is enough.
    """
    seen: dict[str, set[str]] = {}
    for entry, _, frame in work:
        for car in frame.cars if "detection" in entry["annotations"] else ():
            track = str(car.track_id)
            now, before = tracks["tracks"].get(track, {}).get("subtype"), exported.get(track)
            if car.subtype and (car.subtype != before or before == now):
                seen.setdefault(track, {now} if now not in (None, before) else set()).add(car.subtype)
    return {t: v for t, v in seen.items() if v != {tracks["tracks"].get(t, {}).get("subtype")}}


def _detection(session: SessionDir, meta: dict, cars: list[CarBox], tracks: dict, votes: dict) -> Detection:
    """The returned boxes as label rows and tracks.json entries. Untouched boxes keep their exact numbers."""
    sid, size = meta["sample_id"], meta["image"]
    returned = {c.track_id: c for c in cars}
    if len(returned) != len(cars):
        raise ValueError(f"two boxes have the same track_id: {sorted(c.track_id for c in cars)}")
    old_cars = read_cars(session, meta, tracks)
    old_rows = labels.read_labels(session.file("labels", sid)) if old_cars else []
    old = {c.track_id: (c, row, e) for c, row, e in zip(old_cars, old_rows, tracks["boxes"].get(sid, []))}
    changed, rows, entries = returned.keys() != old.keys(), [], []
    for track_id in [t for t in old if t in returned] + [t for t in returned if t not in old]:
        car, (was, row, entry) = returned[track_id], old.get(track_id, (None, None, None))
        now, vote = tracks["tracks"].get(str(track_id), {}).get("subtype"), votes.get(str(track_id), set())
        relabelled = car.subtype in vote and car.subtype != now
        if relabelled and len(vote) > 1:
            raise ValueError(f"car {track_id} has conflicting subtypes: {sorted(vote)}")
        if was is None or max(abs(a - b) for a, b in zip(car.xyxy, was.xyxy)) > TOLERANCE:
            row, entry = _clip(car, size["width"], size["height"])
            changed = True
        if (was and car.occluded != was.occluded) or relabelled:
            changed = True
        entries.append({**entry, "line": len(rows), "occluded": car.occluded})
        rows.append(row)
    known = {**tracks["tracks"], **{str(t): None for t in returned}}
    bad = [m for severity, _, _, m in schema.check_box_entries(entries, len(rows), known, sid,
                                                               (size["width"], size["height"])) if severity == ERROR]
    if bad:
        raise ValueError("; ".join(bad))
    labels.format_labels(rows)  # raises on a box the standard cannot hold
    return Detection(changed, rows, entries)


def _clip(car: CarBox, width: int, height: int) -> tuple[labels.Box, dict]:
    def snap(value: float, limit: int) -> float:
        return min(max(value, 0.0), limit) if -SNAP < value < limit + SNAP else value

    x1, y1, x2, y2 = (snap(v, limit) for v, limit in zip(car.xyxy, (width, height) * 2))
    row, truncated = labels.Box.from_xyxy_px(x1, y1, x2, y2, width=width, height=height)
    return row, {"line": 0, "track_id": car.track_id, "occluded": car.occluded, "truncated": truncated,
                 "unclipped_xyxy_px": [round(v, 2) for v in (x1, y1, x2, y2)] if truncated else None}


def _with_entries(tracks: dict, sid: str, entries: list[dict], subtypes: dict[str, str]) -> dict:
    new = {**tracks, "tracks": dict(tracks["tracks"]), "boxes": {**tracks["boxes"], sid: entries}}
    for t in (str(e["track_id"]) for e in entries):
        track = new["tracks"].get(t, {"subtype": None, "note": None})
        new["tracks"][t] = {**track, "subtype": subtypes.get(t, track["subtype"])}
    return new


def _write(session: SessionDir, meta: dict, plan: dict, tracks: dict | None) -> None:
    """One sample, all or nothing: a failure puts back every file it touched. meta, which makes it count, is last."""
    sid = meta["sample_id"]
    writes = []
    if plan.get("detection", ("",))[0] == "corrected":
        writes.append((session.file("labels", sid), lambda p: labels.write_labels(p, plan["detection"][1].rows)))
        writes.append((session.tracks_json, lambda p: jsonio.write_json(p, tracks)))
    if plan.get("segmentation", ("",))[0] == "corrected":
        writes.append((session.file("masks", sid), lambda p: images.write_mask(p, plan["segmentation"][1])))
    writes.append((session.file("meta", sid), lambda p: jsonio.write_json(p, meta)))
    before = []
    try:
        for path, write in writes:
            before.append((path, path.read_bytes() if path.is_file() else None))
            write(path)
    except BaseException:
        for path, content in reversed(before):
            if content is None:
                path.unlink(missing_ok=True)
            else:
                jsonio.write_bytes(path, content)
        raise
