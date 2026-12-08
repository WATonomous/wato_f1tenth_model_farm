"""Labelling jobs, sent from a laptop over SSH. Shows the job by default; `--submit` sends it (ask first).

    farm job label <session>                 the script, and whether SLURM would take it
    farm job label <session> --submit        queue the job; the session is copied over only if the cluster lacks it
    farm job status | logs <id> | cancel <id>
    farm job pull <run>                      bring a finished run back to data/autolabel/
"""

from __future__ import annotations

import hashlib
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

PREFIX = "f1t-"
SPARE = 1024                  # MiB of the slice left for CUDA itself
MAX_HOURS = 24                # `compute`
REMOTE_FARM = "wato_f1tenth_model_farm"
NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
DRIVE = "/mnt/wato-drive2/$USER"
SIGLIP2 = "siglip2-so400m-naflex"   # the model folder in weights/


class JobError(RuntimeError):
    pass


def seconds(text: str) -> int:
    m = re.fullmatch(r"(\d{1,2}):([0-5]\d):([0-5]\d)", text)
    if not m:
        raise JobError(f"--time must be HH:MM:SS, not {text!r}")
    total = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
    if not 0 < total <= MAX_HOURS * 3600:
        raise JobError(f"--time must be above 0 and at most {MAX_HOURS}:00:00")
    return total


@dataclass
class Label:
    session: str
    mode: str = "video"
    vram: int = 10240
    time: str = "01:00:00"
    cpus: int = 4
    mem_gb: int = 16
    gpu: str | None = None        # rtx_4090, rtx_3090; None: any card with room
    limit: int | None = None
    resume: str | None = None
    verify: bool = True           # the SigLIP2 check after SAM3, in the same job

    def check(self) -> None:
        for value in (self.session, self.resume, self.gpu):
            if value is not None and not NAME.fullmatch(value):
                raise JobError(f"not a plain name: {value!r}")
        if self.mode not in ("video", "image"):
            raise JobError("--mode is video or image")
        if not 4096 <= self.vram <= 24564:
            raise JobError("--vram is MiB of one card: 4096 to 24564")
        if not (1 <= self.cpus <= 16 and 4 <= self.mem_gb <= 64):
            raise JobError("--cpus is 1 to 16 and --mem 4 to 64 (GB)")
        if self.limit is not None and self.limit < 1:
            raise JobError("--limit must be positive")
        seconds(self.time)

    def script(self) -> str:
        self.check()
        shard = f"shard:{self.gpu + ':' if self.gpu else ''}{self.vram}"
        extra = (f" --limit {self.limit}" if self.limit else "") + (f" --resume {self.resume}" if self.resume else "")
        if self.verify:
            extra += f' \\\n  --verify-weights "{DRIVE}/weights/{SIGLIP2}"'
        return f"""#!/bin/bash
#SBATCH --job-name={PREFIX}label
#SBATCH --cpus-per-task={self.cpus}
#SBATCH --mem={self.mem_gb}G
#SBATCH --gres={shard},tmpdisk:2048
#SBATCH --time={self.time}
#SBATCH --output=logs/%j-%x.out
set -euo pipefail
export PATH="$HOME/miniconda3/bin:$PATH" DATA_DIR="{DRIVE}/data" YOLO_AUTOINSTALL=false YOLO_OFFLINE=true HF_HUB_OFFLINE=1
hostname; git -C ~/{REMOTE_FARM} log -1 --format='farm %h'
exec conda run --no-capture-output -n model_farm farm job watch --vram {self.vram} \\
  --keep "$HOME/f1t-jobs/keep-$SLURM_JOB_ID" -- \\
  farm autolabel run {self.session} --weights "{DRIVE}/weights/sam3.pt" --mode {self.mode} \\
  --allow-shared-gpu --max-vram {self.vram - SPARE}{extra}
"""


def ssh(host: str, command: str, stdin: str = "", timeout: int = 60) -> str:
    """Runs `command` in a login shell on the cluster (SLURM is only on its PATH there)."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", host):
        raise JobError(f"not a host name: {host!r}")
    try:
        p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host,
                            "bash -lc " + shlex.quote(command)], input=stdin, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise JobError(f"{host} did not answer (VPN?)") from None
    if p.returncode:
        raise JobError((p.stderr or p.stdout).strip() or f"ssh exited with {p.returncode}")
    # sbatch --test-only answers on stderr.
    return (p.stdout + p.stderr).strip()


def job_id(text: str) -> str:
    if not text.isdigit():
        raise JobError(f"not a job ID: {text!r}")
    return text


def mine(host: str) -> list[list[str]]:
    """Our queued and running jobs: [id, name, state, time left, node or reason]."""
    out = ssh(host, "squeue --me -h -o '%i|%j|%T|%L|%R'")
    return [row for row in (line.split("|") for line in out.splitlines()) if len(row) == 5 and row[1].startswith(PREFIX)]


def dry_run(host: str, job: Label) -> str:
    return ssh(host, "mkdir -p ~/f1t-jobs/logs && cd ~/f1t-jobs && sbatch --test-only", stdin=job.script())


def remote_session(host: str, session: str) -> str:
    """The cluster's copy of a session: "none", "incomplete" (no session.json) or the SHA-256 of its session.json."""
    d = f'"{DRIVE}/data/datasets/{session}"'
    return ssh(host, f"if [ ! -e {d} ]; then echo none; elif [ -f {d}/session.json ]; then "
                     f"sha256sum < {d}/session.json | cut -c1-64; else echo incomplete; fi").splitlines()[-1]


def submit(host: str, job: Label, session_dir: Path) -> str:
    """Queues the job. The cluster's copy of the session is used when it has one (it may have been extracted there); this
    one is copied over only if it hasn't, and a copy that differs is never overwritten."""
    job.check()
    running = mine(host)
    if running:
        raise JobError(f"job {running[0][0]} is already {running[0][2].lower()}; one at a time, so others get a turn")
    here = session_dir / "session.json"
    there = remote_session(host, job.session)
    if there == "none":
        if not here.is_file():
            raise JobError(f"{job.session} is neither here nor on {host}; extract it first (farm extract)")
        remote = ssh(host, f'umask 077; mkdir -p "{DRIVE}/data/datasets" && echo "{DRIVE}"').splitlines()[-1]
        copy = subprocess.run(["rsync", "-a", "--bwlimit=20m", "--chmod=D700,F600", "-e", "ssh -o BatchMode=yes",
                               str(session_dir), f"{host}:{remote}/data/datasets/"], capture_output=True, text=True)
        if copy.returncode:
            raise JobError(f"rsync failed: {copy.stderr.strip()}")
    elif there == "incomplete":
        raise JobError(f"{job.session} on {host} has no session.json; nothing was copied or queued")
    elif here.is_file() and hashlib.sha256(here.read_bytes()).hexdigest() != there:
        raise JobError(f"{job.session} on {host} is a different extraction from the one here; nothing was copied or "
                       f"queued. To label the cluster's, move yours out of data/datasets/")
    out = ssh(host, "mkdir -p ~/f1t-jobs/logs && cd ~/f1t-jobs && sbatch --parsable", stdin=job.script())
    return job_id(out.splitlines()[-1].split(";")[0])


def cancel(host: str, job: str) -> None:
    if job_id(job) not in [row[0] for row in mine(host)]:
        raise JobError(f"{job} is not one of your {PREFIX}* jobs in the queue")
    ssh(host, f"scancel {job}")


def status(host: str) -> str:
    rows = mine(host)
    recent = ssh(host, f"sacct -X -n -P -S now-2days --format=JobID,JobName,State,ExitCode,Elapsed,NodeList | grep '|{PREFIX}' | tail -8 || true")
    return "\n".join(["queued or running:"] + (["  " + " ".join(r) for r in rows] or ["  none"]) + ["last two days:"]
                     + (["  " + line.replace("|", "  ") for line in recent.splitlines()] or ["  none"]))


def logs(host: str, job: str) -> str:
    return ssh(host, f"tail -n 60 ~/f1t-jobs/logs/{job_id(job)}-*.out")


def pull(host: str, run: str, target: Path) -> Path:
    if not NAME.fullmatch(run):
        raise JobError(f"not a run name: {run!r}")
    if (target / run).exists():
        raise JobError(f"{target / run} is already here; nothing was overwritten")
    remote = ssh(host, f'ls -d "{DRIVE}/data/autolabel/{run}"').splitlines()[-1]
    target.mkdir(parents=True, exist_ok=True)
    part = target / f".{run}.part"
    copy = subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f"{host}:{remote}/", f"{part}/"],
                          capture_output=True, text=True)
    if copy.returncode:
        raise JobError(f"rsync failed: {copy.stderr.strip()}")
    part.rename(target / run)
    return target / run
