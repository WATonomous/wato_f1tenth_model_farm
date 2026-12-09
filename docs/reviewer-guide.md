# Reviewer guide (CVAT)

How to review drafts. The rules are sections 8 and 9 of the [Data Standard](data-standard.md); if this page differs,
the standard wins. CVAT is only a workbench: work counts once it is imported.

## Set up a task (once per export)

1. `farm cvat export <session_id>` (add `--run <run>` to tag the flagged frames). It writes `data/cvat/<export>/`.
2. CVAT: **Tasks > + > Create a new task**. Name it like the export. Labels > **Raw**: replace the `[]` with `labels.json`.
   Files: `images.zip`. Advanced: lexicographical sorting, image quality 95, overlap 0, segment size 100 or so.
3. Task > **Actions > Upload annotations**, format **CVAT 1.1**, file `annotations.xml`. Do it before anyone starts:
   it replaces everything in the task.

## Review each frame

The grey border is not part of the image. It is there so a box can reach past the edge. Don't paint it.

| Draft | Do |
| --- | --- |
| Frame tagged `flagged` | Look twice; `why` says what the tool doubted. Filter `label == "flagged"`, then left/right arrow |
| A car is missing | Draw a `car` box (**N**); type its `track_id`: the car's number, or one nobody used (job 3: 3000, 3001, ...) |
| Not a car (ego car, reflection, poster, full-size vehicle, other robot) | Delete the box (**Del**) |
| Wrong `track_id` | Type the right one. One car keeps one number for the session. Unsure: an unused number |
| `subtype` unknown | Set `rc_car` or `f1tenth` on one of the car's boxes; leave it if you can't tell |

**Boxes** are the whole car, tight: body, wheels, lidar, compute, deck, mounts, bumpers. No loose cables, antennas,
flags or hands. Box every car you can identify, however small. Never rotate a box.

- **Hidden part:** the box includes it (estimate). Less than about half visible: occluded (**Q**). Nothing visible: no box.
- **Image edge:** pull the box past the edge, over the grey, to where the car really ends. The import clips it and sets
  `truncated` (from 1 px past the edge). A box entirely off the image is refused: delete it, a car you can't see has no box.

**Masks:** `drivable` is 1, `ignore` is 255, unpainted is 0. Object menu > **Edit**, brush **Shift+1**, eraser
**Shift+2**, polygon **Shift+3**, remove polygon **Shift+4**. Turn on **remove underlying pixels**: otherwise
`ignore` lies over `drivable`.

- `drivable`: hallway: flat floor the car can drive on. Tube track: floor inside the tubes only. Markings, tape, shadows,
  thin mats, floor joins and reflections on the floor are included. Floor under furniture only with clear room for the car.
- unpainted: tubes and the floor under them, floor outside the track, walls, doors, furniture, cars, people, bags,
  cables, anything the car would hit, stairs.
- `ignore`: the ego car; floor (and things on it) **over 10 m** away; floor you can't judge (dark, blurred, glare).
  Walls and other non-floor over 10 m stay unpainted. The draft's 10 m line comes from the fitted ground plane:
  correct it only if it is clearly wrong; don't guess it from depth.

**Finished frame:** give it the tag `done` (left toolbar > **Create a tag**; or the Tag annotation workspace, top
right). It says everything on the frame, boxes and masks, is right, under your name: fix wrong boxes first. Tag it also
when nothing needed changing. No tag: not imported.
A bad frame (blurred, corrupt): no tag, tell the lead. Keys: **F/D** next/previous, **Ctrl+B** propagate, **Ctrl+S** save.

## Bring it back

1. Job or task > **Export annotations**, format **CVAT for images 1.1**, without images. Different reviewers: one job each.
2. `farm cvat import <export> <zip> --by <their GitHub username> --dry-run`, read the summary, then without `--dry-run`.
   `--all-frames` counts every frame in the file as `done`: only for a finished job's export.
3. `skipped` lists what was left alone and why. Fix it in CVAT and import again: what is already in is skipped.
   Changes to imported frames need a new export (`--status reviewed corrected`).
