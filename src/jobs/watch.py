"""Runs a command inside a job and ends it when it stops using the GPU, or uses more memory than its slice.

WATcloud enforces neither GPU slices nor idle jobs, so the job does it itself. A `keep` file stops the idle rule.

    farm job watch --vram 10240 -- farm autolabel run <session> ...
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

GRACE, WARN, STOP, POLL = 600, 1200, 1800, 15      # seconds: start-up, idle until warned, idle until ended, between looks
IDLE_EXIT, MEMORY_EXIT = 75, 76


@dataclass
class Look:
    """What the job's own processes do on the GPU. None: could not tell."""

    busy: bool | None
    used_mib: int | None


class Rules:
    """Decides "go", "warn", "idle" or "memory" from looks; no clock or GPU of its own."""

    def __init__(self, vram: int, *, grace: float = GRACE, warn: float = WARN, stop: float = STOP):
        self.vram, self.grace, self.warn, self.stop = vram, grace, warn, stop
        self.idle_since: float | None = None
        self.warned, self.over = False, 0

    def step(self, elapsed: float, look: Look, keep: bool = False) -> str:
        # Twice in a row, so a short peak the card's bookkeeping shows late does not end a job.
        self.over = self.over + 1 if look.used_mib is not None and look.used_mib > self.vram else 0
        if self.over >= 2:
            return "memory"
        if look.busy is not False or keep or elapsed < self.grace:    # unknown counts as busy
            self.idle_since, self.warned = None, False
            return "go"
        if self.idle_since is None:
            self.idle_since = elapsed
        idle = elapsed - self.idle_since
        if idle >= self.stop:
            return "idle"
        if idle >= self.warn and not self.warned:
            self.warned = True
            return "warn"
        return "go"


def tree(root: int) -> set[int]:
    """`root` and every process below it."""
    parents: dict[int, int] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            parents[int(stat.parent.name)] = int(stat.read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
    found, grew = {root}, True
    while grew:
        more = {p for p, parent in parents.items() if parent in found} - found
        found |= more
        grew = bool(more)
    return found


def parse_pmon(text: str, pids: set[int]) -> bool | None:
    """Whether any of `pids` computes, from `nvidia-smi pmon -c 1 -s u`. "-" is what it prints for no activity."""
    seen = [line.split() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    mine = [row for row in seen if len(row) > 3 and row[1].isdigit() and int(row[1]) in pids]
    if not mine:
        return False if seen else None
    return any(row[3].isdigit() and int(row[3]) > 0 for row in mine)


def parse_memory(text: str, pids: set[int]) -> int | None:
    rows = [[c.strip() for c in line.split(",")] for line in text.splitlines() if line.strip()]
    mine = [int(r[1]) for r in rows if len(r) == 2 and r[0].isdigit() and int(r[0]) in pids and r[1].isdigit()]
    return sum(mine) if mine else None


def look(pids: set[int]) -> Look:
    def smi(*args: str) -> str | None:
        try:
            p = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return p.stdout if p.returncode == 0 else None

    pmon = smi("pmon", "-c", "1", "-s", "u")
    memory = smi("--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
    return Look(None if pmon is None else parse_pmon(pmon, pids), None if memory is None else parse_memory(memory, pids))


def run(command: list[str], vram: int, *, keep: Path | None = None, poll: float = POLL, rules: Rules | None = None,
        looker: Callable[[set[int]], Look] = look, clock: Callable[[], float] = time.monotonic) -> int:
    """The command's exit status, or IDLE_EXIT / MEMORY_EXIT when it was ended."""
    rules = rules or Rules(vram)
    child = subprocess.Popen(command, start_new_session=True)

    def end() -> None:
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(child.pid, sig)
                child.wait(wait)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                continue

    def stopped(signum, _frame) -> None:
        end()
        raise SystemExit(128 + signum)

    before = {s: signal.signal(s, stopped) for s in (signal.SIGTERM, signal.SIGINT)}
    start = clock()
    try:
        while True:
            try:
                return child.wait(poll)
            except subprocess.TimeoutExpired:
                pass
            now = looker(tree(child.pid))
            verdict = rules.step(clock() - start, now, keep is not None and keep.exists())
            if verdict == "warn":
                print(f"watch: no GPU work for {rules.warn / 60:g} min; ending the job at {rules.stop / 60:g} min"
                      + (f" (touch {keep} to keep it)" if keep else ""), flush=True)
            elif verdict == "idle":
                print(f"watch: no GPU work for {rules.stop / 60:g} min, ending the job", flush=True)
                end()
                return IDLE_EXIT
            elif verdict == "memory":
                print(f"watch: {now.used_mib} MiB of GPU memory in use, over the {vram} MiB slice; ending the job", flush=True)
                end()
                return MEMORY_EXIT
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)
