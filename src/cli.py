"""The `farm` command.

    farm extract <bag> --session <session_id> --environment hallway [--stride 15]   a bag -> a session
    farm validate data/datasets/20261006_e7-hallway_r03      one session
    farm validate data                                       every session and prediction run
    farm validate --json --quiet data/predictions/<run_id>   machine-readable, errors only
    farm autolabel plan <session_id>                 what a run would do (no GPU, writes nothing)
    farm autolabel run <session_id> --weights sam3.pt   SAM3 on the GPU (ask first); --resume <run> continues one,
                                                     --verify-weights <siglip2 folder> runs the check after it
    farm autolabel verify <run> --weights <siglip2 folder>   SigLIP2 checks its car tracks on the GPU (ask first)
    farm autolabel detect <run> [--dry-run]          a finished run -> labels/ and tracks.json
    farm autolabel segment <run> [--dry-run]         a finished run -> masks/
    farm cvat export <session_id>                    generated drafts -> files for a CVAT task
    farm cvat import <export> <zip> --by <github name>   a CVAT export -> reviewed / corrected (--dry-run first)
    farm job label <session_id> [--submit]           the same run as a WATcloud job (shown, not sent, without --submit)
    farm job status | logs <id> | cancel <id> | pull <run>

Exit status: 0 when nothing has errors, 1 when something does, 2 for a usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .standard import validate as validate_mod
from .standard.layout import data_dir


def _extract(args: argparse.Namespace) -> int:
    from .extractor.extract import extract

    try:
        summary = extract(args.bag, args.session, args.environment, stride=args.stride, start_s=args.start,
                          end_s=args.end, limit=args.limit, rgb_topic=args.rgb_topic, depth_topic=args.depth_topic,
                          max_dt_ns=args.max_dt_ns, dry_run=args.dry_run)
    except (ValueError, OSError, KeyError) as e:
        print(f"farm extract: {e}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


def _validate(args: argparse.Namespace) -> int:
    paths = args.paths or [str(data_dir())]
    reports = []
    for path in paths:
        found = validate_mod.validate_path(path, check_mask_values=not args.no_mask_values)
        if not found:
            print(f"{path}: no session or prediction run found", file=sys.stderr)
            return 2
        reports += found
    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    else:
        for r in reports:
            shown = r.errors if args.quiet else r.issues
            status = "ok" if r.ok else "FAILED"
            print(f"{status}: {r.target} ({len(r.errors)} errors, {len(r.warnings)} warnings)")
            for issue in shown:
                print(f"  {issue}")
    return 0 if all(r.ok for r in reports) else 1


def _claim_gpu(args: argparse.Namespace) -> None:
    from .autolabel.sam3 import require_free_gpu

    if not args.allow_shared_gpu:
        require_free_gpu(args.device)
    if args.max_vram:
        import torch

        # A slice of a shared GPU is not enforced by SLURM, so keep to it here.
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.max_vram * 2**20 / torch.cuda.get_device_properties(int(args.device)).total_memory), int(args.device))


def _verify(run, session, cfg: dict | None, weights: str, args: argparse.Namespace, claimed: bool = False) -> None:
    from .autolabel import verify
    from .autolabel.detect import car_tracks

    cfg = cfg or run.info["config"]
    settings, image = verify.settings(cfg), session.samples()[0]["image"]
    scorer = verify.Siglip2(weights, max_patches=settings["scoring"]["max_patches"], device=args.device)
    tracks = car_tracks(run, cfg, image["width"], image["height"])
    if not (args.dry_run or claimed):
        _claim_gpu(args)
    print(json.dumps(verify.score_tracks(run, session, tracks, settings, scorer, dry_run=args.dry_run), indent=2))


def _autolabel(args: argparse.Namespace) -> int:
    from .autolabel.runs import Run, load_config, plan_chunks
    from .standard.layout import SessionDir

    if args.step == "plan":
        cfg, session = load_config(args.config), SessionDir.for_id(args.target)
        chunks = plan_chunks(len(session.sample_ids()), cfg["chunks"]["size"], cfg["chunks"]["overlap"])
        prompts = cfg["detection"]["prompts"] + [p for g in cfg["segmentation"]["groups"].values() for p in g]
        print(f"{session.id}: {len(session.sample_ids())} samples, {len(chunks)} chunks, {len(prompts)} prompts")
        return 0 if chunks else 2
    if args.step == "run":
        from .autolabel.sam3 import Sam3

        if not args.weights:
            print("run needs --weights <sam3.pt>", file=sys.stderr)
            return 2
        session = SessionDir.for_id(args.target)
        if args.resume:
            run = Run(data_dir() / "autolabel" / args.resume)
            if run.info["session_id"] != session.id:
                print(f"{args.resume} is a run of {run.info['session_id']}, not {session.id}", file=sys.stderr)
                return 2
            if args.config or args.limit or args.mode != run.info["mode"]:
                print(f"a resumed run keeps its settings (mode {run.info['mode']})", file=sys.stderr)
                return 2
        _claim_gpu(args)
        if not args.resume:
            backend = Sam3(session, load_config(args.config), args.weights, mode=args.mode, device=args.device)
            run = Run.create(session, backend.config, mode=args.mode, limit=args.limit, weights=args.weights)
        else:
            backend = Sam3(session, run.info["config"], args.weights, mode=args.mode, device=args.device)
        print(f"{run.path.name}: {len(run.info['samples'])} samples, {len(run.missing())} chunks to do", flush=True)
        run.fill(backend)
        if args.verify_weights:
            del backend  # SAM3 leaves the GPU before SigLIP2 loads
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
            _verify(run, session, None, args.verify_weights, args, claimed=True)
        return 0
    run = Run(data_dir() / "autolabel" / args.target)
    session = SessionDir.for_id(run.info["session_id"])
    cfg = load_config(args.config) if args.config else None
    if args.step == "verify":
        if not args.weights:
            print("verify needs --weights <siglip2 folder>", file=sys.stderr)
            return 2
        _verify(run, session, cfg, args.weights, args)
        return 0
    if args.step == "detect":
        from .autolabel.detect import compose_detection as step
    else:
        from .autolabel.segment import compose_segmentation as step
    print(json.dumps(step(run, session, cfg=cfg, dry_run=args.dry_run), indent=2))
    return 0


def _cvat(args: argparse.Namespace) -> int:
    from .cvat.export import export
    from .cvat.importer import import_review
    from .standard.layout import SessionDir

    try:
        if args.step == "export":
            summary = export(SessionDir.for_id(args.session), kinds=args.kind, statuses=args.status, samples=args.samples,
                             runs=args.run, flagged=args.flagged, limit=args.limit, dry_run=args.dry_run)
        else:
            summary = import_review(args.export, args.file, args.by, all_frames=args.all_frames,
                                    overwrite_corrected=args.overwrite_corrected, dry_run=args.dry_run)
    except (ValueError, OSError) as e:
        print(f"farm cvat: {e}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 1 if summary.get("skipped") or summary.get("validation_errors") else 0


def _job(args: argparse.Namespace) -> int:
    from .jobs import submit as jobs
    from .standard.layout import SessionDir

    if args.step == "watch":
        from pathlib import Path

        from .jobs.watch import run

        if not args.cmd:
            print("watch needs a command after --", file=sys.stderr)
            return 2
        cmd = args.cmd[1:] if args.cmd[0] == "--" else args.cmd
        return run(cmd, args.vram, keep=Path(args.keep) if args.keep else None)
    try:
        if args.step == "label":
            job = jobs.Label(args.session, args.mode, args.vram, args.time, args.cpus, args.mem, args.gpu, args.limit, args.resume,
                             not args.no_verify)
            if not args.submit:
                print(job.script())
                print(jobs.dry_run(args.host, job))
                print("not sent; add --submit to send it")
                return 0
            print("queued as", jobs.submit(args.host, job, SessionDir.for_id(args.session).root))
        elif args.step == "status":
            print(jobs.status(args.host))
        elif args.step == "logs":
            print(jobs.logs(args.host, args.job))
        elif args.step == "cancel":
            jobs.cancel(args.host, args.job)
            print("cancelled", args.job)
        else:
            print(jobs.pull(args.host, args.run, data_dir() / "autolabel"))
    except jobs.JobError as e:
        print(f"farm job: {e}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="farm", description="WATonomous F1TENTH model farm")
    parser.add_argument("--version", action="version", version=f"farm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    x = sub.add_parser("extract", help="a rosbag2 recording -> a session in data/datasets/ (needs --extras extract)")
    x.add_argument("bag", help="the bag folder (or .mcap), ideally data/recordings/<session_id>/")
    x.add_argument("--session", required=True, help="<YYYYMMDD>_<location>_r<NN>")
    x.add_argument("--environment", required=True, choices=("hallway", "tube_track"))
    x.add_argument("--stride", type=int, default=1, help="keep every Nth pair (default 1; 15 = 2 a second at 30 Hz)")
    x.add_argument("--start", type=float, default=0.0, help="seconds after the first RGB frame")
    x.add_argument("--end", type=float, help="seconds after the first RGB frame")
    x.add_argument("--limit", type=int, help="at most this many samples")
    x.add_argument("--rgb-topic", default="/camera/camera/color/image_raw/compressed")
    x.add_argument("--depth-topic", help="default: the driver's aligned depth if recorded, else the raw depth")
    x.add_argument("--max-dt-ns", type=int, default=10_000_000, help="pairing tolerance, at most 10 ms (section 4)")
    x.add_argument("--dry-run", action="store_true", help="pair and count, write nothing")
    x.set_defaults(func=_extract)

    v = sub.add_parser("validate", help="check sessions and prediction runs against the Data Standard")
    v.add_argument("paths", nargs="*", help="a session, a prediction run, datasets/, predictions/ or DATA_DIR "
                                            "(default: DATA_DIR)")
    v.add_argument("--json", action="store_true", help="print the reports as JSON")
    v.add_argument("--quiet", action="store_true", help="show errors only, not warnings")
    v.add_argument("--no-mask-values", action="store_true", help="skip decoding masks to check their values")
    v.set_defaults(func=_validate)

    a = sub.add_parser("autolabel", help="SAM3 pre-labels (needs ./setup_env.sh --extras autolabel)")
    a.add_argument("step", choices=("plan", "run", "verify", "detect", "segment"))
    a.add_argument("target", help="plan and run: a session ID; verify, detect and segment: a run in data/autolabel/")
    a.add_argument("--config", help="another config.toml (default: the run's own, or the packaged one)")
    a.add_argument("--dry-run", action="store_true", help="print the summary, write nothing")
    a.add_argument("--weights", help="run: the SAM3 checkpoint; verify: the SigLIP2 folder")
    a.add_argument("--verify-weights", metavar="FOLDER", help="run: then the SigLIP2 check, with this model folder")
    a.add_argument("--mode", choices=("video", "image"), default="video", help="run: how cars are found (default video)")
    a.add_argument("--resume", metavar="RUN", help="run: continue this run")
    a.add_argument("--limit", type=int, help="run: only the first N samples")
    a.add_argument("--device", default="0", help="run, verify: GPU index")
    a.add_argument("--allow-shared-gpu", action="store_true", help="run, verify: start even if another process uses the GPU")
    a.add_argument("--max-vram", type=int, metavar="MIB", help="run, verify: use at most this much of the GPU's memory")
    a.set_defaults(func=_autolabel)

    c = sub.add_parser("cvat", help="send drafts to CVAT and bring reviews back (files only)")
    c = c.add_subparsers(dest="step", required=True)
    e = c.add_parser("export", help="write images.zip, annotations.xml and labels.json to data/cvat/")
    e.add_argument("session")
    e.add_argument("--kind", nargs="+", choices=("detection", "segmentation"), default=("detection", "segmentation"))
    e.add_argument("--status", nargs="+", choices=("none", "generated", "reviewed", "corrected"), default=("generated",),
                   help="only annotations with these statuses (default generated)")
    e.add_argument("--samples", nargs="+", metavar="ID", help="only these samples")
    e.add_argument("--run", nargs="+", default=(), help="auto-label runs whose flags tag the frames")
    e.add_argument("--flagged", action="store_true", help="only flagged samples (needs --run)")
    e.add_argument("--limit", type=int, help="only the first N samples in time order")
    i = c.add_parser("import", help="read a task or job exported as 'CVAT for images 1.1'")
    i.add_argument("export", help="the export in data/cvat/")
    i.add_argument("file", help="CVAT's zip, or the annotations.xml in it")
    i.add_argument("--by", required=True, help="GitHub username of the reviewer")
    i.add_argument("--all-frames", action="store_true", help="every frame in the file is finished, not only `done` ones")
    i.add_argument("--overwrite-corrected", action="store_true", help="allow changes to corrected annotations")
    for p in (e, i):
        p.add_argument("--dry-run", action="store_true", help="print the summary, write nothing")
        p.set_defaults(func=_cvat)

    j = sub.add_parser("job", help="labelling as WATcloud jobs (over SSH; ask before --submit)").add_subparsers(dest="step", required=True)
    host = argparse.ArgumentParser(add_help=False)
    host.add_argument("--host", default=os.environ.get("FARM_HOST", "watcloud"), help="SSH alias (default: FARM_HOST or watcloud)")
    n = j.add_parser("label", parents=[host])
    n.add_argument("session")
    n.add_argument("--mode", choices=("video", "image"), default="video")
    n.add_argument("--vram", type=int, default=10240, help="MiB of one GPU (default 10240)")
    n.add_argument("--time", default="01:00:00", help="HH:MM:SS, at most 24:00:00 (default 01:00:00)")
    n.add_argument("--cpus", type=int, default=4)
    n.add_argument("--mem", type=int, default=16, help="GB (default 16)")
    n.add_argument("--gpu", help="GPU type, such as rtx_4090 (default: any)")
    n.add_argument("--limit", type=int)
    n.add_argument("--resume", metavar="RUN")
    n.add_argument("--no-verify", action="store_true", help="skip the SigLIP2 check after SAM3")
    n.add_argument("--submit", action="store_true", help="send it; without this it is only shown")
    j.add_parser("status", parents=[host])
    for name in ("logs", "cancel"):
        j.add_parser(name, parents=[host]).add_argument("job")
    j.add_parser("pull", parents=[host]).add_argument("run")
    w = j.add_parser("watch", help="run a command inside a job; ends it when idle or over its GPU slice")
    w.add_argument("--vram", type=int, required=True)
    w.add_argument("--keep")
    w.add_argument("cmd", nargs=argparse.REMAINDER)
    for p in j.choices.values():
        p.set_defaults(func=_job)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
