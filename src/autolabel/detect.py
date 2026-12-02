"""Run -> labels/ and tracks.json, as `generated` (Data Standard, sections 8 and 10)."""

from __future__ import annotations

from ..standard import images, jsonio, labels, provenance, schema
from ..standard.layout import SessionDir
from . import TOOL
from .boxes import build_tracks, iou
from .floor import polygons_mask
from .runs import Run
from .verify import judge, load_scores, settings


def _flags(box, others, width: int, height: int) -> list[str]:
    out = []
    if box[0] <= 1 or box[1] <= 1 or box[2] >= width - 1 or box[3] >= height - 1:
        out.append("at_image_edge")       # the reviewer makes it amodal and sets truncated
    if any(iou(box, o) > 0.05 for o in others):
        out.append("overlaps_another_car")  # maybe occluded: the reviewer makes it amodal
    return out


def car_tracks(run: Run, cfg: dict, width: int, height: int) -> list[dict]:
    """The run's tracks under these detection thresholds."""
    det = cfg["detection"]
    if run.info["mode"] == "image":
        det = {**det, "min_frames": 1}
    return build_tracks(run.records(), det, polygons_mask(cfg["ego"]["polygons"], height, width))


def dropped_ids(run: Run, cfg: dict, width: int, height: int) -> set[int]:
    """SAM3 object ids of the tracks the SigLIP2 check drops; none when the run was never checked."""
    scores = load_scores(run)
    if scores is None:
        return set()
    return {i for t in car_tracks(run, cfg, width, height) if judge(t, scores, settings(cfg))[0] == "drop" for i in t["ids"]}


def compose_detection(run: Run, session: SessionDir, *, cfg: dict | None = None, dry_run: bool = False) -> dict:
    """Write boxes for every sample a tool may write. Returns a summary; flags go to the run folder."""
    cfg = cfg or run.info["config"]
    if run.info["session_id"] != session.id:
        raise ValueError(f"run is for {run.info['session_id']}, not {session.id}")
    metas = {m["sample_id"]: m for m in session.samples()}
    first = next(iter(metas.values()))
    width, height = first["image"]["width"], first["image"]["height"]
    tracks = car_tracks(run, cfg, width, height)
    scores = load_scores(run)
    dropped: list[dict] = []
    if scores is not None:
        verdicts = [judge(t, scores, settings(cfg)) for t in tracks]
        dropped = [{"ids": t["ids"], "reason": why, "boxes": t["boxes"]}
                   for t, (verdict, why) in zip(tracks, verdicts) if verdict == "drop"]
        tracks = [{**t, "doubt": why} for t, (verdict, why) in zip(tracks, verdicts) if verdict != "drop"]

    doc = jsonio.read_json(session.tracks_json) if session.tracks_json.is_file() else schema.new_tracks(session.id)
    writable = [s for s in run.info["samples"]
                if s in metas and provenance.generator_may_write(metas[s]["annotations"]["detection"])]
    # What people reviewed stays, with its track ids; ours are numbered after every id ever used. The highest id stays
    # in the file even without boxes, so no id is ever used twice.
    doc["boxes"] = {s: b for s, b in doc["boxes"].items() if s not in writable}
    used = {str(e["track_id"]) for entries in doc["boxes"].values() for e in entries}
    highest = max((int(t) for t in doc["tracks"]), default=0)
    doc["tracks"] = {t: v for t, v in doc["tracks"].items() if t in used or int(t) == highest}

    doubts: dict[int, str | None] = {}
    per_sample: dict[str, list[tuple[int, list[float]]]] = {s: [] for s in writable}
    for track in tracks:
        mine = [s for s in track["boxes"] if s in per_sample]
        if not mine:
            continue
        highest += 1
        doc["tracks"][str(highest)] = {"subtype": None, "note": None}
        doubts[highest] = track.get("doubt")
        for s in mine:
            per_sample[s].append((highest, track["boxes"][s]))

    flags: dict[str, list[dict]] = {}
    for s in writable:
        rows, entries = [], []
        for track_id, box in per_sample[s]:
            row, _ = labels.Box.from_xyxy_px(*box, width=width, height=height)
            found = _flags(box, [b for t, b in per_sample[s] if t != track_id], width, height)
            found += [doubts[track_id]] if doubts[track_id] else []
            if found:
                flags.setdefault(s, []).append({"track_id": track_id, "reasons": found})
            entries.append({"line": len(rows), "track_id": track_id, "occluded": False, "truncated": False,
                            "unclipped_xyxy_px": None})
            rows.append(row)
        doc["boxes"][s] = entries
        per_sample[s] = rows
    summary = {"written": len(writable), "protected": len(run.info["samples"]) - len(writable), "tracks": len(tracks),
               "boxes": sum(map(len, per_sample.values())), "flagged_samples": len(flags)}
    if scores is not None:
        summary |= {"dropped": len(dropped), "doubtful": sum(d is not None for d in doubts.values())}
    if dry_run:
        return summary
    note = f"run {run.path.name}" + (f", checked by {scores['settings']['tool']}" if scores is not None else "")
    jsonio.write_json(session.tracks_json, doc)
    for s in writable:
        labels.write_labels(session.file("labels", s), per_sample[s])
        meta = metas[s]
        meta["annotations"]["detection"] = provenance.apply(meta["annotations"]["detection"], "generated", TOOL,
                                                            note=note)
        jsonio.write_json(session.file("meta", s), meta)
    jsonio.write_json(run.path / "flags-detection.json", flags)
    if scores is not None:
        jsonio.write_json(run.path / "dropped-detection.json", dropped)
    return summary
