# Data Standard

Version: 1.3. Everything that reads or writes data here follows this file. Use `farm.standard` (it writes these
formats) and check with `farm validate` (it enforces them). Changes need lead approval and a version bump.
Full JSON examples: [`examples/`](examples/).

## 1. Conventions

- Timestamps: integer ns from `header.stamp` (never bag time), fields end in `_ns`. Dates: ISO 8601 UTC.
- Metres in JSON (`_m`), depth images in mm. Pixels: origin top-left, x right, y down. Camera frame: optical (z forward).
- JSON: UTF-8, 2-space indent; unknown values are `null`, never left out. `schema_version` is `"1.3"`.
- People are GitHub usernames; tools are `<name>@<version>`.

## 2. IDs

- Session: `<YYYYMMDD>_<location>_r<NN>`, e.g. `20261006_e7-hallway_r03` (no `_` in the location). One recording, one
  camera, one calibration, one environment.
- Sample: `<session_id>_<6-digit index>`, one RGB frame paired with one depth frame. Permanent: never renumbered or
  reused. Re-extraction matches by `rgb_timestamp_ns`; new pairs get the next unused index. Order by time, not index.

## 3. Layout (`data/` = `DATA_DIR`)

```text
recordings/<session_id>/                the bag, unchanged
datasets/<session_id>/
  session.json  tracks.json
  rgb/ depth/ meta/                     one file per sample, named <sample_id>.png / .png / .json
  labels/<sample_id>.txt                only when detection is annotated
  masks/<sample_id>.png                 only when segmentation is annotated
predictions/<run_id>/                   model outputs; never written into datasets/
autolabel/<run>/  cvat/<export>/        working files of the labelling tools; not part of a dataset
```

Training builds its own views (symlinks, file lists); it never moves or edits these files.

## 4. Pairing

Nearest depth frame to each RGB frame, at most 10 ms apart, each depth frame used once (the closer pair wins).
Depth is aligned to RGB, at RGB size: the driver's aligned topic if recorded, else aligned in extraction.
Unpaired frames are not samples; `session.json` counts them.

## 5. Images (PNG, same size, never resized, cropped or undistorted)

- `rgb`: 8-bit RGB (OpenCV reads BGR, convert it).
- `depth`: 16-bit, millimetres, `0` = no return, never from a lossy encoding.

## 6. `session.json`

Everything constant for the session: `environment` (`hallway` or `tube_track`), bag and topics, camera, image size,
intrinsics and extrinsics, pairing counts, extraction tool and stride. Copy the fields from the example.

## 7. `meta/<sample_id>.json`

IDs, timestamps, `pair_dt_ns` (depth minus RGB), image size, depth `valid_fraction`, and one provenance record
(section 10) each for `annotations.detection` and `annotations.segmentation`.

## 8. Detection: one class, `0` = `car`

**A car is** another 1/10-scale RC or F1TENTH/RoboRacer vehicle in any state (moving, parked, carried, upside down).
**Not a car:** the ego car, reflections, posters, screens, full-size vehicles, other robots.

| Case | Rule |
| --- | --- |
| Extent | Amodal and tight: the whole car, including hidden parts (estimate them). No padding |
| Includes | Body, wheels, lidar, compute, deck, mounts, bumpers. Not loose cables, antennas, flags, or a hand |
| Occluded | Less than about half visible: `occluded: true`. No visible pixels: no box |
| Image edge | From 1 px past the edge: clip the box, set `truncated: true`, keep the full box in `unclipped_xyxy_px` |
| Size | No minimum: box every car you can identify |

`labels/<sample_id>.txt` is YOLO: `0 cx cy w h`, normalised, six decimals, one line per car. Empty file = no cars.

`tracks.json` has one entry per label line, in order: `line`, `track_id`, `occluded`, `truncated`,
`unclipped_xyxy_px`. Keep them in sync. A physical car keeps one `track_id` (positive integer) for the session; unsure
= new ID. An ID is never reused, even when its boxes are gone. Optional `subtype` per track: `rc_car` or `f1tenth`.

## 9. Segmentation: drivable area

8-bit greyscale PNG, RGB size: `0` not drivable, `1` drivable, `255` ignore (no loss, no metrics).

| Value | What |
| --- | --- |
| `1` | Hallway: any flat floor the car can drive on. Tube track: floor inside the tubes only. Includes markings, tape, shadows, thin mats, floor joins and reflections on the floor |
| `0` | Everything else: tubes and the floor under them, floor outside the track, walls, doors, furniture, cars, people, bags, cables, anything the car would hit, stairs |
| `255` | The ego car. Floor (and things on it) over 10 m away. Floor you can't judge (dark, blurred, glare). Walls and other non-floor over 10 m stay `0` |

Measure the 10 m on the ground plane, not with raw depth: shiny floors read several times too far.
Floor under furniture is drivable only with clear room for the car. Label depth holes from the RGB.

## 10. Provenance

| Status | Meaning | Can become |
| --- | --- | --- |
| `none` | Not made yet | `generated`, `corrected`, `excluded` |
| `generated` | Made by a tool, unchecked | `generated` (re-run), `reviewed`, `corrected`, `excluded` |
| `reviewed` | A member accepted it unchanged | `corrected`, `excluded` |
| `corrected` | A member made or edited it | `corrected`, `excluded` |
| `excluded` | Don't use | its earlier status, with a note |

- The record holds `status`, `generator` (latest tool to generate it, or null), `updated`, `exclusion`, and `history`
  (append only: `status`, `by`, `date`, `note`).
- A tool only writes over `none` and `generated`. It never touches `reviewed`, `corrected` or `excluded`.
- `by` names who did it. Reviews carry the reviewer's GitHub username, so feedback reaches the right person; a tool may
  record `reviewed` or `corrected` only for a member named by whoever runs it (`farm cvat import --by`).
- Files exist for `generated`, `reviewed` and `corrected`, and not for `none`.
- Exclusion reasons: `pairing_failed`, `motion_blur`, `corrupt`, `duplicate`, `other` (needs a note).
- Evaluate only on `reviewed` and `corrected`. Training configs say which statuses they use.

## 11. Predictions

`run_id` is lowercase, `-` inside fields and `_` between them, e.g. `20261012_yolo11n-car_v1`.
`predictions/<run_id>/run.json` (task, model, weights and hash, tracker, sessions) plus, per session, `detections.jsonl`
(one line per sample) or `masks/` (`0`/`1` only) and optional `probs/` (8-bit, `255` = probability 1).

## 12. Valid

A session is usable when `farm validate <session>` reports no errors.
