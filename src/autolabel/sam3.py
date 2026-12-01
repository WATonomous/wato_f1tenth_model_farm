"""SAM3 through Ultralytics: the GPU backend that fills a run (see runs.Run.fill).

Objects (cars) use video mode, which tracks them, or image mode, which fits smaller GPUs and links boxes frame to
frame by overlap only. Regions always use image mode, a few prompts at a time. Only one model is on the GPU at once.

    backend = Sam3(session, config, "sam3.pt", mode="video")
    run.fill(backend)
"""

from __future__ import annotations

import gc
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

from ..standard.layout import SessionDir
from .boxes import iou
from .runs import encode_mask

MODES = ("video", "image")


def require_free_gpu(device: str = "0") -> None:
    """Refuse a GPU that another process computes on (on WATcloud, a shared GPU needs --allow-shared-gpu)."""
    out = subprocess.run(["nvidia-smi", f"--id={device}", "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader"], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {(out.stdout + out.stderr).strip()}")
    others = [line for line in out.stdout.splitlines() if line.strip() and line.split(",")[0].strip() != str(os.getpid())]
    if others:
        raise RuntimeError(f"GPU {device} is in use: {'; '.join(others)}")


def passes(prompts: list[str], size: int) -> list[list[str]]:
    return [prompts[i:i + size] for i in range(0, len(prompts), size)]


def link_frames(frames: list[list[dict]], threshold: float = 0.3) -> None:
    """Give image-mode objects ids: the best unused box of the frame before with IoU above threshold, else a new id."""
    following, previous = 0, []
    for objects in frames:
        pairs = sorted(((iou(a["box"], b["box"]), i, j) for i, a in enumerate(objects) for j, b in enumerate(previous)
                        if a["prompt"] == b["prompt"]), reverse=True)
        taken: dict[int, int] = {}
        for overlap, i, j in pairs:
            if overlap > threshold and i not in taken and j not in taken.values():
                taken[i] = j
        for i, obj in enumerate(objects):
            if i in taken:
                obj["id"] = previous[taken[i]]["id"]
            else:
                obj["id"], following = following, following + 1
        previous = objects


def lossless_video(images: list[Path], path: Path) -> Path:
    """SAM3's video mode only reads a video, so the chunk's frames become one (FFV1: no compression loss)."""
    import cv2

    first = cv2.imread(str(images[0]))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 2, (first.shape[1], first.shape[0]))
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot write FFV1 video here")
    for image in images:
        writer.write(cv2.imread(str(image)))
    writer.release()
    return path


def _found(result, prompts: list[str], *, tracked: bool) -> list[dict]:
    """One Ultralytics result as [{"prompt", "score", "box", "rle", "id"?}]. Boxes are those of the masks."""
    if result.masks is None or not len(result.boxes):
        return []
    out = []
    masks = result.masks.data.bool().cpu().numpy()
    for row, mask in zip(result.boxes.data.tolist(), masks):  # x1, y1, x2, y2, [object id], score, prompt
        ys, xs = mask.any(1).nonzero()[0], mask.any(0).nonzero()[0]
        if not len(ys):
            continue
        # Video mode takes boxes before masks are made exclusive, so a partly covered car keeps its extent.
        box = [row[0], row[1], row[2] + 1, row[3] + 1] if tracked else [xs[0], ys[0], xs[-1] + 1, ys[-1] + 1]
        height, width = mask.shape
        box = [max(0.0, float(box[0])), max(0.0, float(box[1])), min(width, float(box[2])), min(height, float(box[3]))]
        item = {"prompt": prompts[int(row[-1])], "score": round(float(row[-2]), 4), "box": box, "rle": encode_mask(mask)}
        if tracked:
            item["id"] = int(row[4])
        out.append(item)
    return out


def presence_scored(predictor_class):
    """Ultralytics 8.4.153's video mode leaves out SAM3's presence score (is the prompt in the frame at all?), which
    its image mode multiplies in. Without it, frames with no car gave walls and lamps as cars at 0.55 (2026-12-01)."""

    class PresenceScored(predictor_class):
        def _extract_detection_outputs(self, sam3_image_out, allow_new_detections):
            presence = sam3_image_out["presence_logit_dec"].sigmoid().unsqueeze(1)
            joint = (sam3_image_out["pred_logits"].sigmoid() * presence).clamp(1e-6, 1 - 1e-6).logit()
            return super()._extract_detection_outputs({**sam3_image_out, "pred_logits": joint}, allow_new_detections)

    return PresenceScored


class Sam3:
    def __init__(self, session: SessionDir, config: dict, weights: str | Path, *, mode: str = "video", device: str = "0"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not Path(weights).is_file():
            raise FileNotFoundError(f"SAM3 weights not found: {weights}")
        self.session, self.config, self.weights, self.mode, self.device = session, config, weights, mode, device

    def _predictor(self, cls_name: str, **kwargs):
        from ultralytics.models import sam

        cfg = self.config["sam3"]
        cls = getattr(sam, cls_name)
        if cls_name == "SAM3VideoSemanticPredictor":
            cls = presence_scored(cls)
        return cls(overrides={
            "model": str(self.weights), "conf": cfg["conf"], "imgsz": cfg["imgsz"], "quantize": 16,
            "device": self.device, "save": False, "verbose": False}, **kwargs)

    @staticmethod
    def _free() -> None:
        import torch

        gc.collect()
        torch.cuda.empty_cache()

    def _image_frames(self, predictor, paths: list[Path], prompts: list[str]) -> Iterator[list[dict]]:
        groups = passes(prompts, self.config["sam3"]["prompts_per_pass"])
        for path in paths:
            yield [item for group in groups
                   for item in _found(predictor(source=str(path), text=group)[0], group, tracked=False)]

    def _objects(self, paths: list[Path]) -> list[list[dict]]:
        prompts = self.config["detection"]["prompts"]
        if self.mode == "image":
            frames = list(self._image_frames(self._predictor("SAM3SemanticPredictor"), paths, prompts))
            link_frames(frames)
            return frames
        frames = [[] for _ in paths]
        # The predictor keeps its tracking state, so every chunk gets a new one.
        predictor = self._predictor("SAM3VideoSemanticPredictor",
                                    score_threshold_detection=self.config["sam3"]["new_track_score"])
        with tempfile.TemporaryDirectory() as folder:
            video = lossless_video(paths, Path(folder) / "chunk.avi")
            seen = 0
            for result in predictor(source=str(video), text=list(prompts), stream=True):
                frames[seen] = _found(result, prompts, tracked=True)
                seen += 1
        if seen != len(paths):
            raise RuntimeError(f"SAM3 returned {seen} frames for {len(paths)} samples")
        return frames

    def __call__(self, sample_ids: list[str]) -> Iterator[dict]:
        paths = [self.session.file("rgb", s) for s in sample_ids]
        objects = self._objects(paths)
        self._free()
        prompts = [p for group in self.config["segmentation"]["groups"].values() for p in group]
        regions = []
        for frame in self._image_frames(self._predictor("SAM3SemanticPredictor"), paths, prompts):
            regions.append([{k: r[k] for k in ("prompt", "score", "rle")} for r in frame])
        self._free()
        for s, o, r in zip(sample_ids, objects, regions):
            yield {"sample_id": s, "objects": o, "regions": r}
