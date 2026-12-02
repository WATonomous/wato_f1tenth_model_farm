# Architecture

## Layout

```text
docs/data-standard.md     the Data Standard, version 1.2 (the contract)
docs/reviewer-guide.md    how people review drafts in CVAT
docs/examples/            small examples of every format (images still to be added; see its README)
src/                      the `farm` package (installed editable by setup_env.sh)
  cli.py                  the `farm` command
  standard/               farm.standard: the Data Standard as a library (below)
  extractor/              farm.extractor: bag extraction (owned by a member, not built yet)
  autolabel/              farm.autolabel: SAM3 results -> labels and masks (below)
  cvat/                   farm.cvat: drafts to CVAT and reviews back (below)
data/                     DATA_DIR (git-ignored): recordings/, datasets/, predictions/
tests/                    CPU tests; helpers.py builds small valid sessions
environment.yml           conda env: Python 3.12 + pip only
pyproject.toml            the package and its dependencies (base: numpy, Pillow)
setup_env.sh              create or update the env, install the package
```

`src/` is the `farm` package itself (`package-dir` in `pyproject.toml`), so `src/standard/`
imports as `farm.standard`; add each new folder under `src/` to `packages` there. Code never
goes in `data/`. `DATA_DIR` (environment variable) moves the data to another disk.

## `farm.standard`

| Module | Standard section | What |
| --- | --- | --- |
| `ids` | 1, 2, 11 | Session, sample, run, tool and member IDs: regexes, make, split |
| `layout` | 3 | `data_dir()`, `SessionDir` (paths of a session's files, samples in timestamp order) |
| `jsonio` | 1 | JSON in the standard's format; atomic writes; UTC dates |
| `images` | 5, 9, 11 | Read/write RGB, depth, mask and probability PNGs; read PNG headers without decoding |
| `labels` | 8 | `Box`, clipping a pixel box (returns `truncated`), parse/format/check label files |
| `provenance` | 10 | Status records: `apply` (allowed transitions only), `check_record`, `generator_may_write` |
| `schema` | 6, 7, 8 | Field checks for `session.json`, meta records, `tracks.json`; `new_meta`, `new_tracks` |
| `predictions` | 11 | `run.json` and `detections.jsonl`: build, write, check |
| `validate` | 12 | `validate_session`, `validate_prediction_run`, `validate_path` → `Report` |
| `issues` | | `Issue` and `Report` (errors and warnings) |

Errors break a section 12 rule or a format the standard defines; data with errors is not used.
Warnings are things the standard asks for in prose that section 12 does not list (six decimals,
a final newline, unknown fields).

## `farm.autolabel`

`sam3` is the GPU step (`farm autolabel run`, needs `./setup_env.sh --extras sam3`; ask first). `runs` stores what it found (`data/autolabel/<run>/`, chunked and resumable). `detect` and `segment` turn a run into
`generated` annotations, on CPU, and list doubtful samples in the run's `flags-*.json`. Settings: `config.toml`.
`verify` is an optional GPU step between them (`farm autolabel verify <run>`, needs `--extras siglip2`; ask first): SigLIP2
scores each car track and stores the logits in the run's `verify/`. `detect` then drops tracks that are clearly something else
(listed in the run's `dropped-detection.json`) and flags doubtful ones; `segment` ignores the dropped ones too. `run
--verify-weights` does both GPU steps in one go. Set from one recording with a car (2026-12-01).
Floor distances come from a fitted ground plane (`floor`), because raw depth is wrong on shiny floors.

## `farm.cvat`

Files only, no server or SDK. `export` writes `data/cvat/<export>/`: images with a grey border (CVAT clamps edited boxes to the
image), CVAT 1.1 annotations, and a hash of every annotation in `export.json`. `importer` reads "CVAT for images 1.1" back:
`reviewed` when unchanged, `corrected` when not, skipped when the hash no longer fits. `annotations` is the XML.

## `farm.jobs`

`submit` sends a labelling run (SAM3, then the SigLIP2 check unless `--no-verify`) to WATcloud over SSH: always a GPU
slice, a time limit and one job per person. The SigLIP2 folder goes in `weights/` next to `sam3.pt`. It shows the job
unless given `--submit` (ask first). `watch` runs inside the job and ends it after 30 min without GPU work (10 min start-up
grace, `touch ~/f1t-jobs/keep-<job id>` to keep it) or when it goes over its slice; `farm autolabel run --max-vram` caps
PyTorch below that. It expects the workspace of the car stack's `agents/workflows/watcloud.md`.

## Not here yet

- **Bag extraction and training**: owned by team members, built by them.

## Car stack interface

The car stack (`wato_f1tenth`) records bags with `./watod bag record` (its
`agents/workflows/deploy-to-car.md` and `ml-data.md`). Bags are copied unchanged to
`data/recordings/<session_id>/`. Models go back to the car through a perception node in that
repo; this package's Python 3.12 lets it share inference code.
