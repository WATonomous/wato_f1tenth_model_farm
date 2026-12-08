"""Auto-labeller on synthetic scenes: no GPU, no SAM3 (a fake backend fills the runs)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from farm.autolabel.boxes import build_tracks
from farm.autolabel.detect import compose_detection
from farm.autolabel.floor import compose, fit_plane, plane_distance
from farm.autolabel import sam3
from farm.autolabel.runs import Run, decode_mask, encode_mask, load_config, plan_chunks
from farm.autolabel.segment import compose_segmentation
from farm.standard import images, jsonio, labels, provenance, schema
from farm.standard.layout import SessionDir
from farm.standard.validate import validate_session
from tests.helpers import MEMBER, SESSION_ID, session_doc

W, H, K, CAM_H = 160, 120, {"fx": 150.0, "fy": 150.0, "cx": 80.0, "cy": 60.0}, 0.16
NO_EGO = np.zeros((H, W), bool)


def floor_depth() -> np.ndarray:
    v = np.arange(H)[:, None].repeat(W, 1)
    z = np.where(v > K["cy"], CAM_H * K["fy"] / np.maximum(v - K["cy"], 1e-3), 0)
    return np.where(z < 60, np.rint(z * 1000), 0).astype(np.uint16)


FLOOR = np.arange(H)[:, None].repeat(W, 1) > K["cy"]


def rect(x1, y1, x2, y2) -> np.ndarray:
    m = np.zeros((H, W), bool)
    m[y1:y2, x1:x2] = True
    return m


def make_session(root: Path, n: int = 6, environment: str = "hallway") -> SessionDir:
    s = SessionDir(root / "datasets" / SESSION_ID)
    doc = session_doc(width=W, height=H)
    doc["environment"], doc["calibration"]["rgb_intrinsics"] = environment, K
    jsonio.write_json(s.session_json, doc)
    for i in range(n):
        t = 1_800_000_001_000_000_000 + i * 500_000_000
        meta = schema.new_meta(SESSION_ID, i, t, t, W, H, 1.0)
        images.write_rgb(s.file("rgb", meta["sample_id"]), np.zeros((H, W, 3), np.uint8))
        images.write_depth(s.file("depth", meta["sample_id"]), floor_depth())
        jsonio.write_json(s.file("meta", meta["sample_id"]), meta)
    return s


def obj(i, box, score=0.9):
    return {"id": i, "prompt": "robot car", "score": score, "box": [float(v) for v in box],
            "rle": encode_mask(rect(*[int(v) for v in box]))}


def region(prompt, mask, score=0.9):
    return {"prompt": prompt, "score": score, "rle": encode_mask(mask)}


def backend(ids):
    """One car drifting right, found twice (synonym prompts); ids restart in every chunk, like SAM3's."""
    for s in ids:
        x = 40 + 4 * int(s[-6:])
        yield {"sample_id": s, "objects": [obj(0, (x, 80, x + 20, 95)), obj(1, (x + 1, 80, x + 20, 95), 0.6)],
               "regions": [region("floor", FLOOR), region("wall", rect(0, 0, W, 61))]}


class RunTests(unittest.TestCase):
    def test_masks_and_chunks(self):
        m = np.random.default_rng(0).random((7, 13)) > 0.5
        self.assertTrue((decode_mask(encode_mask(m)) == m).all())
        self.assertEqual(plan_chunks(10, 5, 2), [(0, 5), (3, 8), (6, 10)])
        self.assertEqual(plan_chunks(0, 5, 2), [])

    def test_resume_and_ids_across_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            s = make_session(Path(d), n=7)
            cfg = load_config()
            cfg["chunks"] = {"size": 4, "overlap": 1}
            run = Run.create(s, cfg, d)
            calls = []

            def flaky(ids):
                calls.append(ids)
                if len(calls) == 2:
                    raise RuntimeError("power cut")
                return list(backend(ids))

            with self.assertRaises(RuntimeError):
                run.fill(flaky)
            self.assertEqual(run.missing(), [1])
            with self.assertRaises(ValueError):
                list(run.records())
            Run(run.path).fill(backend)
            records = list(run.records())
            self.assertEqual([r["sample_id"] for r in records], run.info["samples"])
            self.assertEqual({o["id"] for r in records for o in r["objects"]}, {0, 1})
            self.assertEqual(len(build_tracks(records, cfg["detection"])), 1)
            self.assertNotEqual(Run.create(s, cfg, d).path, run.path)  # never overwrites a run


class FakeTensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    def __getattr__(self, name):
        return (lambda: self) if name in ("bool", "cpu") else getattr(self.a, name)

    def __len__(self):
        return len(self.a)

    def numpy(self):
        return self.a.astype(bool)


class FakeResult:
    def __init__(self, rows, masks):
        self.boxes = type("B", (), {"data": FakeTensor(rows), "__len__": lambda s: len(rows)})()
        self.masks = type("M", (), {"data": FakeTensor(masks)})() if len(masks) else None


class FakePredictor:
    """Stands in for both Ultralytics predictors: one car drifting right, floor in every frame."""

    made = []

    def __init__(self, name):
        self.name = name
        FakePredictor.made.append(name)
        self.calls = 0

    def __call__(self, source, text, stream=False):
        if stream:
            return (FakeResult([[10 + n, 80, 29 + n, 94, 7, 0.9, 0]], [rect(10 + n, 80, 30 + n, 95)]) for n in range(3))
        rows, masks = [], []
        for i, prompt in enumerate(text):
            if prompt == "floor":
                rows.append([0, 0, 1, 1, 0.98, i])
                masks.append(FLOOR)
            elif prompt == "toy car":
                n = int(Path(source).stem[-6:])
                rows.append([0, 0, 1, 1, 0.8, i])
                masks.append(rect(10 + n, 80, 30 + n, 95))
        return [FakeResult(rows, masks)]


class Sam3Tests(unittest.TestCase):
    def fill(self, d, mode):
        s = make_session(Path(d), n=3)
        weights = Path(d) / "sam3.pt"
        weights.touch()
        backend = sam3.Sam3(s, load_config(), weights, mode=mode)
        backend._predictor = lambda name, **kw: FakePredictor(name)
        FakePredictor.made = []
        run = Run.create(s, backend.config, d, mode=mode)
        with mock.patch.object(sam3, "lossless_video", lambda images, path: path), \
                mock.patch.object(sam3.Sam3, "_free", staticmethod(lambda: None)):
            run.fill(backend)
        return s, run

    def test_both_modes(self):
        for mode, first in (("video", "SAM3VideoSemanticPredictor"), ("image", "SAM3SemanticPredictor")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                s, run = self.fill(d, mode)
                self.assertEqual(FakePredictor.made, [first, "SAM3SemanticPredictor"])
                records = list(run.records())
                self.assertEqual([o["box"] for o in records[2]["objects"]], [[12.0, 80.0, 32.0, 95.0]])
                self.assertEqual(records[0]["objects"][0]["prompt"], "toy car")
                self.assertEqual(len({r["objects"][0]["id"] for r in records}), 1)
                self.assertEqual([r["prompt"] for r in records[0]["regions"]], ["floor"])
                self.assertEqual(compose_detection(run, s)["tracks"], 1)
                self.assertEqual(compose_segmentation(run, s)["written"], 3)
                self.assertEqual([str(i) for i in validate_session(s.root).issues], [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs the sam3 extra")
    def test_presence_score(self):
        import torch

        class Base:
            def _extract_detection_outputs(self, out, allow):
                return out["pred_logits"].squeeze(-1).sigmoid()

        logits = torch.tensor([[[2.0], [0.0]], [[2.0], [0.0]]])           # 2 prompts, 2 queries
        out = {"pred_logits": logits, "presence_logit_dec": torch.tensor([[20.0], [-4.0]])}
        scores = sam3.presence_scored(Base)()._extract_detection_outputs(out, True)
        expected = logits.sigmoid().squeeze(-1) * torch.tensor([[20.0], [-4.0]]).sigmoid()
        self.assertTrue(torch.allclose(scores, expected, atol=1e-4))
        self.assertTrue((out["pred_logits"] == logits).all())             # the caller's dict is untouched

    def test_link_frames(self):
        frames = [[{"prompt": "a", "box": b} for b in boxes] for boxes in
                  ([[0, 0, 10, 10], [50, 0, 60, 10]], [[51, 0, 61, 10], [2, 0, 12, 10]], [[90, 0, 99, 10]])]
        sam3.link_frames(frames)
        self.assertEqual([[o["id"] for o in f] for f in frames], [[0, 1], [1, 0], [2]])

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            s = make_session(Path(d), n=1)
            with self.assertRaises(FileNotFoundError):
                sam3.Sam3(s, load_config(), Path(d) / "missing.pt")
        for text, refused in (("123, python, 900 MiB\n", True), ("", False), (f"{os.getpid()}, python, 9 MiB\n", False)):
            done = subprocess.CompletedProcess([], 0, text, "")
            with mock.patch.object(sam3.subprocess, "run", return_value=done):
                if refused:
                    self.assertRaises(RuntimeError, sam3.require_free_gpu)
                else:
                    sam3.require_free_gpu()


class DetectTests(unittest.TestCase):
    def test_write_rerun_and_protect(self):
        with tempfile.TemporaryDirectory() as d:
            s = make_session(Path(d))
            run = Run.create(s, load_config(), d)
            run.fill(backend)
            self.assertEqual(compose_detection(run, s, dry_run=True)["boxes"], 6)
            self.assertFalse(s.tracks_json.exists())
            compose_detection(run, s)
            self.assertEqual([str(i) for i in validate_session(s.root).issues], [])
            # a member corrects sample 2: a re-run must keep it, its box and its track id
            sid = run.info["samples"][2]
            meta = jsonio.read_json(s.file("meta", sid))
            meta["annotations"]["detection"] = provenance.apply(meta["annotations"]["detection"], "corrected", MEMBER)
            jsonio.write_json(s.file("meta", sid), meta)
            mine = labels.Box(0.5, 0.5, 0.1, 0.1)
            labels.write_labels(s.file("labels", sid), [mine])
            summary = compose_detection(run, s)
            self.assertEqual((summary["written"], summary["protected"]), (5, 1))
            self.assertEqual(labels.read_labels(s.file("labels", sid)), [mine])
            tracks = jsonio.read_json(s.tracks_json)
            self.assertEqual(tracks["boxes"][sid][0]["track_id"], 1)
            self.assertEqual(tracks["boxes"][run.info["samples"][0]][0]["track_id"], 2)
            self.assertEqual([str(i) for i in validate_session(s.root).issues], [])

    def test_track_ids_are_never_reused(self):
        with tempfile.TemporaryDirectory() as d:
            s = make_session(Path(d))
            nothing = lambda ids: ({"sample_id": i, "objects": [], "regions": []} for i in ids)
            seen = set()
            for fill in (backend, backend, nothing, backend):
                run = Run.create(s, load_config(), d)
                run.fill(fill)
                compose_detection(run, s)
                doc = jsonio.read_json(s.tracks_json)
                now = {e["track_id"] for entries in doc["boxes"].values() for e in entries}
                self.assertFalse(now & seen)
                seen |= now
                self.assertFalse(validate_session(s.root).errors)
            self.assertEqual(len(seen), 3)

    def test_parts_of_a_car_are_not_cars(self):
        cfg = load_config()["detection"]
        car, top, behind = (40, 70, 100, 110), (50, 70, 90, 85), (60, 72, 80, 90)
        frames = [{"sample_id": f"s{i}", "objects": [obj(0, car), obj(1, top)] + ([obj(2, behind)] if i < 3 else [])} for i in range(3)]
        frames.append({"sample_id": "s3", "objects": [obj(0, car), obj(2, (200, 72, 220, 90))]})  # the second car, alone
        tracks = build_tracks(frames, cfg)
        self.assertEqual(sorted(t["ids"][0] for t in tracks), [0, 2])

    def test_ego_short_tracks_and_flags(self):
        with tempfile.TemporaryDirectory() as d:
            s = make_session(Path(d))
            cfg = load_config()
            cfg["ego"]["polygons"] = [[[0.0, 0.9], [1.0, 0.9], [1.0, 1.0], [0.0, 1.0]]]

            def scene(ids):
                for n, sid in enumerate(ids):
                    objects = [obj(0, (60, 110, 100, 120)), obj(1, (0, 80, 20, 95))]
                    objects += [obj(2, (100, 70, 120, 80))] if n == 0 else []
                    yield {"sample_id": sid, "objects": objects, "regions": []}

            run = Run.create(s, cfg, d)
            run.fill(scene)
            self.assertEqual(compose_detection(run, s)["tracks"], 1)  # ego and the one-frame track are gone
            flags = jsonio.read_json(run.path / "flags-detection.json")
            self.assertEqual(flags[run.info["samples"][0]][0]["reasons"], ["at_image_edge"])


class FloorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()["segmentation"]
        self.plane = fit_plane(floor_depth(), K, FLOOR)

    def make(self, groups, cars=(), environment="hallway", ego=NO_EGO):
        return compose(groups, list(cars), self.plane, K, environment, ego, self.cfg)

    def test_plane(self):
        self.assertAlmostEqual(self.plane[1], CAM_H, places=2)
        self.assertAlmostEqual(plane_distance(self.plane, K, H, W)[110, 80], CAM_H * K["fy"] / 50, places=1)
        broken = floor_depth()
        broken[:, 70:90] = 9000  # a reflection: far depth on near floor
        self.assertAlmostEqual(fit_plane(broken, K, FLOOR)[1], CAM_H, places=2)
        self.assertIsNone(fit_plane(np.zeros((H, W), np.uint16), K, FLOOR))

    def test_hallway(self):
        mask, flags = self.make({"floor": [FLOOR], "fixed": [rect(0, 0, 30, 100)]}, cars=[rect(60, 80, 80, 95)])
        self.assertEqual(flags, [])
        self.assertEqual(mask[110, 80], 1)
        self.assertEqual(mask[85, 70], 0)    # car
        self.assertEqual(mask[90, 10], 0)    # wall
        self.assertEqual(mask[64, 80], 1)    # floor 6 m away is drivable (row 62.4 is 10 m)
        self.assertEqual(mask[62, 80], 255)  # floor beyond 10 m
        self.assertEqual(mask[62, 10], 0)    # a wall stays 0 beyond 10 m
        self.assertEqual(mask[10, 80], 0)

    def test_far_thing_is_ignored_and_near_one_is_not(self):
        mask, _ = self.make({"floor": [FLOOR], "thing": [rect(70, 50, 75, 63), rect(100, 70, 120, 90)]})
        self.assertEqual(mask[55, 72], 255)
        self.assertEqual(mask[80, 110], 0)
        mask, _ = self.make({"floor": [FLOOR], "thing": [rect(20, 10, 40, 30)]})  # a sign on the wall
        self.assertEqual(mask[20, 30], 0)

    def test_small_hole_filled_but_not_an_object(self):
        floor = FLOOR & ~rect(50, 100, 55, 105) & ~rect(100, 100, 105, 105)
        mask, _ = self.make({"floor": [floor], "thing": [rect(100, 100, 105, 105)]})
        self.assertEqual((mask[102, 52], mask[102, 102]), (1, 0))
        wall = rect(0, 0, W, 61) & ~rect(100, 20, 105, 25)  # a gap in the wall is not floor
        mask, _ = self.make({"floor": [FLOOR], "fixed": [wall]})
        self.assertEqual(mask[22, 102], 0)

    def test_region_over_the_whole_floor_is_ignored(self):
        mask, flags = self.make({"floor": [FLOOR], "thing": [FLOOR]})
        self.assertEqual((mask[110, 80], flags), (1, ["ignored_thing_region_over_floor"]))

    def test_ego_is_ignore(self):
        self.assertEqual(self.make({"floor": [FLOOR]}, ego=rect(60, 110, 100, 120))[0][115, 80], 255)

    def test_no_floor_or_plane(self):
        self.assertEqual(self.make({}), (None, ["no_floor"]))
        self.assertEqual(compose({"floor": [FLOOR]}, [], None, K, "hallway", NO_EGO, self.cfg), (None, ["no_ground_plane"]))

    def test_tube_track(self):
        self.cfg["tube_gap"] = 3
        tubes = [rect(30, 70, 34, 92), rect(30, 96, 34, 120), rect(126, 70, 130, 120), rect(30, 66, 130, 70)]  # a 4 px gap
        ego = rect(60, 112, 100, 120)
        mask, flags = self.make({"floor": [FLOOR], "tube": tubes}, environment="tube_track", ego=ego)
        self.assertEqual(flags, [])
        self.assertEqual((mask[100, 80], mask[100, 10], mask[100, 150]), (1, 0, 0))  # the fill didn't leak
        self.assertEqual((mask[100, 32], mask[100, 35]), (0, 1))                     # tube, and floor right beside it
        self.assertEqual(self.make({"floor": [FLOOR]}, environment="tube_track"), (None, ["no_tubes"]))


class SegmentTests(unittest.TestCase):
    def test_write_and_flags(self):
        with tempfile.TemporaryDirectory() as d:
            s = make_session(Path(d))
            run = Run.create(s, load_config(), d)

            def scene(ids):
                for line in backend(ids):
                    if line["sample_id"] == ids[1]:
                        line["regions"] = []  # a blurred frame: no floor found
                    yield line

            run.fill(scene)
            images.write_depth(s.file("depth", run.info["samples"][3]), np.zeros((H, W), np.uint16))
            self.assertEqual(compose_segmentation(run, s, dry_run=True)["written"], 4)
            self.assertFalse((s.root / "masks").exists())
            summary = compose_segmentation(run, s)
            self.assertEqual((summary["written"], summary["no_mask"], summary["camera_height_m"]), (4, 2, 0.16))
            flags = jsonio.read_json(run.path / "flags-segmentation.json")
            self.assertEqual(flags, {run.info["samples"][1]: ["no_floor"], run.info["samples"][3]: ["no_ground_plane"]})
            self.assertEqual([str(i) for i in validate_session(s.root).issues], [])
            compose_segmentation(run, s)  # a re-run is allowed
            self.assertEqual([str(i) for i in validate_session(s.root).issues], [])


if __name__ == "__main__":
    unittest.main()
