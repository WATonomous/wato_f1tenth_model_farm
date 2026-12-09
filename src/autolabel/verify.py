"""The SigLIP2 check: does each car track SAM3 found look like a car, or like what it gets mistaken for?

The GPU step scores a few crops per track against the prompts in config.toml and stores the raw logits in
<run>/verify/<n>.json; nothing else in the run changes. `judge` turns them into keep, flag or drop on CPU, so
thresholds change without a new GPU run. New prompts, crop settings or weights add new files; the newest count.

    score_tracks(run, session, car_tracks(run, cfg, width, height), settings(cfg), Siglip2("siglip2-so400m-naflex"))

Tracks are matched by the ids of their SAM3 objects. One part: {"settings": {...}, "tracks": [{"ids",
"crops": [{"sample_id", "box", "logits": {prompt: logit}}]}]}.
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import mean
from typing import Callable, Sequence

import numpy as np

from ..standard import images, jsonio
from ..standard.layout import SessionDir
from .boxes import area
from .runs import Run, load_config

TOOL = "siglip2-verify@0.1.0"
PART = 25  # tracks per file; an interrupted check resumes at a part


def settings(cfg: dict) -> dict:
    """The [verify] settings; runs made before the check existed use the packaged ones."""
    return cfg.get("verify") or load_config()["verify"]


def pick_crops(boxes: dict[str, list[float]], order: Sequence[str], count: int) -> list[str]:
    """The sample with the largest box in each of `count` equal stretches of the track's life."""
    rank = {s: n for n, s in enumerate(order)}
    samples = sorted(boxes, key=rank.__getitem__)
    stretches = [samples[round(i * len(samples) / count):round((i + 1) * len(samples) / count)] for i in range(count)]
    return [max(s, key=lambda x: area(boxes[x])) for s in stretches if s]


def crop_box(box, width: int, height: int, context: float, min_context: float) -> tuple[int, int, int, int]:
    """The box with a margin on each side, in whole pixels inside the image."""
    mx, my = max(context * (box[2] - box[0]), min_context), max(context * (box[3] - box[1]), min_context)
    return (max(0, math.floor(box[0] - mx)), max(0, math.floor(box[1] - my)),
            min(width, math.ceil(box[2] + mx)), min(height, math.ceil(box[3] + my)))


def all_prompts(scoring: dict) -> list[str]:
    return scoring["car"] + [p for kind in ("not_car", "flag_only") for group in scoring[kind].values() for p in group]


def load_scores(run: Run) -> dict | None:
    """{"settings", "tracks"} of the newest check, or None when the run was never checked."""
    parts = [jsonio.read_json(p) for p in sorted((run.path / "verify").glob("*.json"))]
    if not parts:
        return None
    newest = parts[-1]["settings"]
    return {"settings": newest, "tracks": [t for p in parts if p["settings"] == newest for t in p["tracks"]]}


def crops_of(track: dict, scores: dict) -> list[dict]:
    """A track's scored crops, also when it was merged from scored tracks; half of a scored track has none."""
    return [c for t in scores["tracks"] if set(t["ids"]) <= set(track["ids"]) for c in t["crops"]]


def score_tracks(run: Run, session: SessionDir, tracks: list[dict], cfg: dict,
                 scorer: Callable[[list[np.ndarray], list[str]], np.ndarray], *, dry_run: bool = False) -> dict:
    """Score every track not scored yet with these settings. `scorer` has a `name` (the weights)."""
    if run.info["session_id"] != session.id:
        raise ValueError(f"run is for {run.info['session_id']}, not {session.id}")
    scoring = cfg["scoring"]
    now = {"tool": TOOL, "weights": scorer.name, **scoring}
    parts = {p: jsonio.read_json(p) for p in sorted((run.path / "verify").glob("*.json"))}
    done = {"tracks": [t for p in parts.values() if p["settings"] == now for t in p["tracks"]]}
    todo = [t for t in tracks if not crops_of(t, done)]
    picks = [pick_crops(t["boxes"], run.info["samples"], scoring["crops"]) for t in todo]
    summary = {"tracks": len(tracks), "to_score": len(todo), "crops": sum(map(len, picks))}
    if dry_run:
        return summary
    prompts = all_prompts(scoring)
    n = int(max(parts).stem) + 1 if parts else 0
    newest = list(parts.values())[-1]["settings"] if parts else None
    # With nothing to score, an empty part still records that these settings were checked last.
    for start in range(0, len(todo), PART) or ([0] if newest != now else []):
        rows = [(i, s, todo[i]["boxes"][s]) for i in range(start, min(start + PART, len(todo))) for s in picks[i]]
        logits: list[list[float]] = []
        for b in range(0, len(rows), cfg["batch"]):
            crops = []
            for _, s, box in rows[b:b + cfg["batch"]]:
                rgb = images.read_rgb(session.file("rgb", s))
                x1, y1, x2, y2 = crop_box(box, rgb.shape[1], rgb.shape[0], scoring["context"], scoring["min_context"])
                crops.append(rgb[y1:y2, x1:x2])
            logits += scorer(crops, prompts).tolist()
        found: dict[int, list[dict]] = {}
        for (i, s, box), row in zip(rows, logits, strict=True):
            found.setdefault(i, []).append({"sample_id": s, "box": box,
                                            "logits": {p: round(v, 3) for p, v in zip(prompts, row, strict=True)}})
        jsonio.write_json(run.path / "verify" / f"{n:04d}.json", {
            "settings": now, "created": jsonio.utc_now(),
            "tracks": [{"ids": todo[i]["ids"], "crops": crops} for i, crops in found.items()]}, overwrite=False)
        n += 1
    return summary


def judge(track: dict, scores: dict, cfg: dict) -> tuple[str, str | None]:
    """("keep" | "flag" | "drop", reason). Every doubt is a flag; see config.toml for what a drop takes."""
    crops, scoring = crops_of(track, scores), scores["settings"]
    if not crops:
        return "flag", "not_verified"
    groups = {**scoring["not_car"], **scoring["flag_only"]}

    def leads(logits: dict[str, float]) -> dict[str, float]:
        car = max(logits[p] for p in scoring["car"])
        return {g: car - max(logits[p] for p in prompts) for g, prompts in groups.items()}

    lead = leads({p: mean(c["logits"][p] for c in crops) for p in all_prompts(scoring)})
    rival = min(lead, key=lead.__getitem__)
    # too small only when no crop is big enough to judge: one clear look at the car is enough
    small = max(min(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]) for c in crops) < cfg["min_side"]
    if (rival in scoring["not_car"] and not small and lead[rival] <= -cfg["drop_margin"]
            and all(leads(c["logits"])[rival] < 0 for c in crops)):
        return "drop", f"looks_like_{rival}"
    if lead[rival] < cfg["flag_margin"]:
        return "flag", f"looks_like_{rival}"
    return ("flag", "too_small_to_verify") if small else ("keep", None)


class Siglip2:
    """SigLIP2 NaFlex through transformers, in FP16 on one GPU. Loads on the first call, from local files only."""

    def __init__(self, weights: str | Path, *, max_patches: int = 256, device: str = "0"):
        if not (Path(weights) / "config.json").is_file():
            raise FileNotFoundError(f"not a SigLIP2 folder (no config.json): {weights}")
        self.name, self.max_patches, self.device = str(Path(weights).resolve()), max_patches, f"cuda:{device}"
        self._model = None

    def _load(self, prompts: list[str]) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        if self._model is None:
            self._processor = AutoProcessor.from_pretrained(self.name, local_files_only=True)
            self._model = AutoModel.from_pretrained(self.name, dtype=torch.float16, local_files_only=True)
            self._model.to(self.device).eval()
        # As SigLIP2 was trained: lower case, right-padded to 64 tokens, no attention mask.
        tokens = self._processor.tokenizer([p.lower() for p in prompts], padding="max_length", max_length=64,
                                           truncation=True, padding_side="right", return_tensors="pt")
        text = self._model.get_text_features(input_ids=tokens["input_ids"].to(self.device)).pooler_output.float()
        self._text, self._prompts = text / text.norm(dim=-1, keepdim=True), list(prompts)

    def __call__(self, crops: list[np.ndarray], prompts: list[str]) -> np.ndarray:
        """(crops, prompts) logits: cosine * exp(logit_scale) + logit_bias."""
        import torch
        from PIL import Image

        with torch.inference_mode():
            if self._model is None or self._prompts != list(prompts):
                self._load(prompts)
            inputs = self._processor.image_processor([Image.fromarray(c) for c in crops], return_tensors="pt",
                                                     max_num_patches=self.max_patches).to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].half()
            found = self._model.get_image_features(**inputs).pooler_output.float()
            found = found / found.norm(dim=-1, keepdim=True)
            logits = found @ self._text.T * self._model.logit_scale.float().exp() + self._model.logit_bias.float()
        return logits.cpu().numpy()
