"""The SigLIP2 check on synthetic runs: no GPU, no model (a fake scorer)."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from farm import cli
from farm.autolabel import sam3, verify
from farm.autolabel.detect import car_tracks, compose_detection
from farm.autolabel.runs import Run, load_config
from farm.autolabel.segment import compose_segmentation
from farm.standard import images, jsonio, labels, provenance
from farm.standard.validate import validate_session
from tests.helpers import MEMBER
from tests.test_autolabel import H, W, backend, make_session, obj

CFG = load_config()["verify"]
PROMPTS = verify.all_prompts(CFG["scoring"])


def logits(**groups) -> list[float]:
    """Every prompt at -10, except the prompts of the named groups (car=2, wall=1)."""
    scoring = CFG["scoring"]
    of = {"car": scoring["car"], **scoring["not_car"], **scoring["flag_only"]}
    values = {p: v for g, v in groups.items() for p in of[g]}
    return [values.get(p, -10.0) for p in PROMPTS]


class FakeScorer:
    """Answers by the crop's mean colour, which the tests paint: red = wall, blue = person, green = car, else unsure."""

    name = "fake"

    def __init__(self, fail_at: int | None = None):
        self.calls, self.crops, self.fail_at = 0, [], fail_at

    def __call__(self, crops, prompts):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("power cut")
        self.crops += crops
        answers = [logits(wall=0, car=-8), logits(car=2), logits(person=2, car=-8), logits(car=0, wall=-0.5)]
        means = [c.reshape(-1, 3).mean(0) for c in crops]
        return np.array([answers[int(m.argmax()) if m.max() > 20 else 3] for m in means])


BOXES = {0: (4, 70, 44, 110), 1: (60, 70, 100, 110), 2: (116, 70, 156, 110)}


def three(ids):
    for s in ids:
        yield {"sample_id": s, "objects": [obj(i, b) for i, b in BOXES.items()], "regions": []}


def painted(d, colours, n=4, scene=three):
    """A session and a run of three still tracks, each on its own colour."""
    s = make_session(Path(d), n=n)
    rgb = np.zeros((H, W, 3), np.uint8)
    for i, colour in enumerate(colours):
        rgb[:, i * 56:i * 56 + 56] = colour
    for sid in s.sample_ids():
        images.write_rgb(s.file("rgb", sid), rgb)
    run = Run.create(s, load_config(), d)
    run.fill(scene)
    return s, run


RED, GREEN, BLUE, GREY = (200, 0, 0), (0, 200, 0), (0, 0, 200), (0, 0, 0)


def check(run, s, scorer, cfg=CFG):
    return verify.score_tracks(run, s, car_tracks(run, run.info["config"], W, H), cfg, scorer)


class CropTests(unittest.TestCase):
    def test_spread_and_largest(self):
        order = [f"s{i:02d}" for i in range(20)]
        boxes = {s: [0, 0, 10 + (i % 4), 10] for i, s in reversed(list(enumerate(order)))}  # not in time order
        self.assertEqual(verify.pick_crops(boxes, order, 5), ["s03", "s07", "s11", "s15", "s19"])
        self.assertEqual(verify.pick_crops({s: boxes[s] for s in order[:2]}, order, 5), ["s00", "s01"])

    def test_padding(self):
        self.assertEqual(verify.crop_box([100, 100, 140, 120], 640, 480, 0.25, 4), (90, 95, 150, 125))
        self.assertEqual(verify.crop_box([100, 100, 140, 120], 640, 480, 0.25, 16), (84, 84, 156, 136))
        self.assertEqual(verify.crop_box([-3, 0, 640, 479.5], 640, 480, 0.25, 16), (0, 0, 640, 480))


class JudgeTests(unittest.TestCase):
    def judge(self, *rows, side=40, ids=(1,), **cfg):
        crops = [{"sample_id": "s", "box": [0, 0, side, side], "logits": dict(zip(PROMPTS, r))} for r in rows]
        scores = {"settings": CFG["scoring"], "tracks": [{"ids": [1], "crops": crops}]}
        return verify.judge({"ids": list(ids)}, scores, {**CFG, **cfg})

    def test_thresholds(self):
        drop, flag = CFG["drop_margin"], CFG["flag_margin"]
        self.assertEqual(self.judge(logits(car=flag, wall=0)), ("keep", None))
        self.assertEqual(self.judge(logits(car=flag - 0.1, wall=0)), ("flag", "looks_like_wall"))
        self.assertEqual(self.judge(logits(car=-drop + 0.1, wall=0)), ("flag", "looks_like_wall"))
        self.assertEqual(self.judge(logits(car=-drop, wall=0)), ("drop", "looks_like_wall"))

    def test_drop_needs_every_crop_a_big_box_and_a_not_car_group(self):
        wall = logits(car=-9, wall=0)
        self.assertEqual(self.judge(wall, wall)[0], "drop")
        self.assertEqual(self.judge(wall, wall, wall, logits(car=1, wall=0)), ("flag", "looks_like_wall"))  # mean -6.5
        self.assertEqual(self.judge(wall, side=CFG["min_side"] - 1), ("flag", "looks_like_wall"))
        self.assertEqual(self.judge(logits(car=-9, person=0)), ("flag", "looks_like_person"))
        self.assertEqual(self.judge(logits(car=-9, person=0.5, wall=0)), ("flag", "looks_like_person"))

    def test_mean_over_crops_then_best_prompt(self):
        a, b = dict(zip(PROMPTS, logits(wall=0))), dict(zip(PROMPTS, logits(wall=0)))
        first, second = CFG["scoring"]["car"][:2]
        a[first] = b[second] = 4.0  # each prompt is high on one crop only: their means are -3
        self.assertEqual(self.judge(list(a.values()), list(b.values())), ("flag", "looks_like_wall"))

    def test_small_and_unscored(self):
        self.assertEqual(self.judge(logits(car=5), side=10), ("flag", "too_small_to_verify"))
        self.assertEqual(self.judge(logits(car=5), ids=(2,)), ("flag", "not_verified"))
        self.assertEqual(self.judge(logits(car=5), ids=(1, 2)), ("keep", None))  # merged by other thresholds

    def test_one_clear_crop_is_enough(self):  # a far car that once came close (2026-12-02 recording)
        crops = [{"sample_id": "s", "box": [0, 0, side, side], "logits": dict(zip(PROMPTS, logits(car=5)))} for side in (17, 17, 159)]
        scores = {"settings": CFG["scoring"], "tracks": [{"ids": [1], "crops": crops}]}
        self.assertEqual(verify.judge({"ids": [1]}, scores, CFG), ("keep", None))


class ScoreTests(unittest.TestCase):
    def test_stored_crops_and_untouched_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            s, run = painted(d, (RED, GREEN, BLUE), n=12)
            before = {p: p.read_bytes() for p in run.path.rglob("*.json*")}
            scorer = FakeScorer()
            tracks = car_tracks(run, run.info["config"], W, H)
            dry = verify.score_tracks(run, s, tracks, CFG, scorer, dry_run=True)
            self.assertEqual((dry, scorer.calls), ({"tracks": 3, "to_score": 3, "crops": 15}, 0))
            self.assertIsNone(verify.load_scores(run))
            self.assertEqual(check(run, s, scorer), dry)
            self.assertEqual({p: p.read_bytes() for p in before}, before)
            self.assertEqual(scorer.crops[5].shape, (66, 72, 3))  # 40 px + 16 px margins, cut at the bottom edge
            scores = verify.load_scores(run)
            self.assertEqual([t["ids"] for t in scores["tracks"]], [[0], [1], [2]])
            self.assertEqual(scores["tracks"][1]["crops"][0]["box"], [60.0, 70.0, 100.0, 110.0])
            self.assertEqual((scores["settings"]["tool"], scores["settings"]["weights"]), (verify.TOOL, "fake"))

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(verify, "PART", 1):
            s, run = painted(d, (RED, GREEN, BLUE))
            with self.assertRaises(RuntimeError):
                check(run, s, FakeScorer(fail_at=3))
            self.assertEqual(len(verify.load_scores(run)["tracks"]), 2)
            first = (run.path / "verify" / "0000.json").read_bytes()
            summary = compose_detection(run, s)  # the third track waits for its score: kept and flagged
            self.assertEqual((summary["tracks"], summary["dropped"], summary["doubtful"]), (2, 1, 1))
            scorer = FakeScorer()
            self.assertEqual(check(run, s, scorer)["to_score"], 1)
            self.assertEqual(len(scorer.crops), 4)
            self.assertEqual(check(run, s, scorer)["to_score"], 0)
            self.assertEqual((len(scorer.crops), len(list((run.path / "verify").iterdir()))), (4, 3))
            self.assertEqual((run.path / "verify" / "0000.json").read_bytes(), first)

    def test_new_settings_add_and_the_newest_count(self):
        with tempfile.TemporaryDirectory() as d:
            s, run = painted(d, (RED, GREEN, BLUE))
            check(run, s, FakeScorer())
            other = copy.deepcopy(CFG)
            other["scoring"]["crops"] = 1
            self.assertEqual(check(run, s, FakeScorer(), other)["crops"], 3)
            self.assertEqual(verify.load_scores(run)["settings"]["crops"], 1)
            self.assertEqual(check(run, s, FakeScorer())["to_score"], 0)  # back: nothing to score, but now the newest
            self.assertEqual(verify.load_scores(run)["settings"]["crops"], CFG["scoring"]["crops"])
            self.assertEqual(len(verify.load_scores(run)["tracks"]), 3)

    def test_merged_synonyms_are_one_track(self):
        with tempfile.TemporaryDirectory() as d:
            s, run = painted(d, (GREEN, GREEN, GREEN), scene=backend)
            self.assertEqual(check(run, s, FakeScorer())["tracks"], 1)
            self.assertEqual(verify.load_scores(run)["tracks"][0]["ids"], [0, 1])
            cfg = load_config()
            cfg["detection"]["same_iou"] = 1.1  # no merging: neither half may use the pair's scores
            cfg["detection"]["part_inside"] = 1.1  # and neither half counts as a part of the other
            self.assertEqual(compose_detection(run, s, cfg=cfg, dry_run=True)["doubtful"], 2)

    def test_wrong_session_and_unfinished_run(self):
        with tempfile.TemporaryDirectory() as d:
            s, run = painted(d, (RED, GREEN, BLUE))
            run.info["session_id"] = "20261115_elsewhere_r01"
            self.assertRaises(ValueError, check, run, s, FakeScorer())
            empty = Run.create(s, load_config(), d)
            self.assertRaises(ValueError, check, empty, s, FakeScorer())


class ComposeTests(unittest.TestCase):
    def test_drop_flag_keep(self):
        with tempfile.TemporaryDirectory() as d:
            s, run = painted(d, (RED, GREEN, BLUE))
            check(run, s, FakeScorer())
            summary = compose_detection(run, s, dry_run=True)
            self.assertFalse((run.path / "dropped-detection.json").exists())
            self.assertEqual(summary, compose_detection(run, s))
            self.assertEqual((summary["tracks"], summary["boxes"], summary["dropped"], summary["doubtful"]), (2, 8, 1, 1))
            sid = run.info["samples"][0]
            flags = jsonio.read_json(run.path / "flags-detection.json")
            self.assertEqual(flags[sid], [{"track_id": 2, "reasons": ["looks_like_person"]}])
            dropped = jsonio.read_json(run.path / "dropped-detection.json")
            self.assertEqual([(t["ids"], t["reason"]) for t in dropped], [([0], "looks_like_wall")])
            record = jsonio.read_json(s.file("meta", sid))["annotations"]["detection"]
            self.assertEqual((record["status"], record["history"][-1]["note"]),
                             ("generated", f"run {run.path.name}, checked by {verify.TOOL}"))
            self.assertEqual([str(i) for i in validate_session(s.root).issues], [])
            # thresholds work on the stored scores, without a new GPU run
            cfg = load_config()
            cfg["verify"]["drop_margin"] = 100
            self.assertEqual(compose_detection(run, s, cfg=cfg, dry_run=True)["dropped"], 0)

    def test_dropped_cars_cut_no_hole_in_the_floor(self):
        with tempfile.TemporaryDirectory() as d:
            s, run = painted(d, (RED, GREEN, BLUE))

            def cars():
                with mock.patch("farm.autolabel.segment.compose", return_value=(None, [])) as compose:
                    summary = compose_segmentation(run, s, dry_run=True)
                return [np.flatnonzero(m.any(0)).min() for m in compose.call_args_list[0].args[1]], summary

            self.assertEqual(cars(), ([4, 60, 116], {**cars()[1], "dropped_objects": 0}))
            check(run, s, FakeScorer())
            left, summary = cars()
            self.assertEqual((left, summary["dropped_objects"]), ([60, 116], 1))  # the red "car" (a wall) is gone

    def test_no_scores_is_as_before(self):
        with tempfile.TemporaryDirectory() as d:
            s, run = painted(d, (RED, GREEN, BLUE))
            with mock.patch("farm.autolabel.detect.judge", side_effect=AssertionError):
                summary = compose_detection(run, s)
            self.assertEqual(summary, {"written": 4, "protected": 0, "tracks": 3, "boxes": 12, "flagged_samples": 0})
            self.assertEqual(jsonio.read_json(run.path / "flags-detection.json"), {})
            self.assertEqual({p.name for p in run.path.iterdir()}, {"autolabel.json", "chunks", "flags-detection.json"})
            record = jsonio.read_json(s.file("meta", run.info["samples"][0]))["annotations"]["detection"]
            self.assertEqual(record["history"][-1]["note"], f"run {run.path.name}")

    def test_run_from_before_the_check(self):
        with tempfile.TemporaryDirectory() as d:
            s, run = painted(d, (RED, GREEN, BLUE))
            del run.info["config"]["verify"]
            check(run, s, FakeScorer(), verify.settings(run.info["config"]))
            self.assertEqual(compose_detection(run, s)["dropped"], 1)

    def test_people_keep_what_they_reviewed(self):
        with tempfile.TemporaryDirectory() as d:
            s, run = painted(d, (RED, GREEN, BLUE))
            compose_detection(run, s)  # three boxes per sample, the false one (track 1) among them
            kept = dict(zip(run.info["samples"], ("reviewed", "corrected", "excluded")))
            mine = [labels.Box(0.5, 0.5, 0.1, 0.1)] * 3
            for sid, status in kept.items():
                meta = jsonio.read_json(s.file("meta", sid))
                reason = {"exclusion_reason": "motion_blur"} if status == "excluded" else {}
                meta["annotations"]["detection"] = provenance.apply(meta["annotations"]["detection"], status, MEMBER, **reason)
                jsonio.write_json(s.file("meta", sid), meta)
                if status == "corrected":
                    labels.write_labels(s.file("labels", sid), mine)
            files = [s.file(kind, sid) for sid in kept for kind in ("labels", "meta")]
            before = [f.read_bytes() for f in files]
            boxes = {sid: jsonio.read_json(s.tracks_json)["boxes"][sid] for sid in kept}
            check(run, s, FakeScorer())
            summary = compose_detection(run, s)
            self.assertEqual((summary["written"], summary["protected"], summary["dropped"]), (1, 3, 1))
            self.assertEqual([f.read_bytes() for f in files], before)
            doc = jsonio.read_json(s.tracks_json)
            self.assertEqual({sid: doc["boxes"][sid] for sid in kept}, boxes)
            self.assertEqual(set(jsonio.read_json(run.path / "flags-detection.json")), {run.info["samples"][3]})
            self.assertEqual(len(doc["boxes"][run.info["samples"][3]]), 2)


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        return self.run_cli_args("autolabel", "verify", *args)

    def run_cli_args(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = cli.main(list(args))
        return code, out.getvalue()

    def test_verify(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"DATA_DIR": d}):
            s, run = painted(d, (RED, GREEN, BLUE))
            name, scorer = run.path.name, FakeScorer()
            self.assertEqual(self.run_cli(name)[0], 2)
            with self.assertRaises(FileNotFoundError):
                self.run_cli(name, "--weights", d)
            with mock.patch.object(verify, "Siglip2", lambda weights, **kw: scorer), \
                    mock.patch.object(sam3, "require_free_gpu", side_effect=RuntimeError("in use")) as free:
                self.assertEqual(json.loads(self.run_cli(name, "--weights", "w", "--dry-run")[1])["to_score"], 3)
                free.assert_not_called()
                with self.assertRaises(RuntimeError):
                    self.run_cli(name, "--weights", "w")
                self.assertEqual(scorer.calls, 0)
                self.assertEqual(self.run_cli(name, "--weights", "w", "--allow-shared-gpu")[0], 0)
                free.assert_called_once()
            self.assertEqual(len(verify.load_scores(run)["tracks"]), 3)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_run_then_verify(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"DATA_DIR": d}):
            s, scorer = painted(d, (RED, GREEN, BLUE))[0], FakeScorer()

            class Backend:  # SAM3 stand-in: fills the run like the scene of painted()
                def __init__(self, session, config, weights, **kw):
                    self.config = config

                def __call__(self, ids):
                    return three(ids)

            with mock.patch.object(sam3, "Sam3", Backend), mock.patch.object(cli, "_claim_gpu") as claim, \
                    mock.patch.object(verify, "Siglip2", lambda weights, **kw: scorer), mock.patch("torch.cuda.empty_cache"):
                rc, out = self.run_cli_args("autolabel", "run", s.id, "--weights", "w", "--verify-weights", "v")
            self.assertEqual(rc, 0)
            claim.assert_called_once()  # once for both models
            run = Run(Path(d) / "autolabel" / out.splitlines()[0].split(":")[0])
            self.assertEqual(len(verify.load_scores(run)["tracks"]), 3)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_max_vram(self):
        args = mock.Mock(allow_shared_gpu=True, max_vram=4096, device="0")
        with mock.patch("torch.cuda.get_device_properties", return_value=mock.Mock(total_memory=8192 * 2**20)), \
                mock.patch("torch.cuda.set_per_process_memory_fraction") as cap:
            cli._claim_gpu(args)
        cap.assert_called_once_with(0.5, 0)


if __name__ == "__main__":
    unittest.main()
