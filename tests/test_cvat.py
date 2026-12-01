"""CVAT round trip on files. No CVAT: `Review` turns our annotations.xml into what CVAT exports, with a person's edits."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from farm import cli
from farm.cvat import annotations, importer
from farm.cvat.annotations import decode_rle, encode_rle
from farm.cvat.export import export
from farm.cvat.importer import import_review
from farm.standard import images, jsonio, labels, provenance
from farm.standard.layout import SessionDir
from farm.standard.validate import validate_session
from tests.helpers import MEMBER, SESSION_ID, TOOL, H, W, build_session, sample

S0, S1, S2 = sample(0), sample(1), sample(2)


class Review:
    """The task in CVAT: edit it, then save it as CVAT's zip."""

    def __init__(self, path: Path):
        self.info = jsonio.read_json(path / "export.json")
        self.pad = self.info["pad"]
        self.root = ElementTree.parse(path / "annotations.xml").getroot()
        self.images = {e["sample_id"]: next(i for i in self.root.findall("image") if i.get("name") == e["file"])
                       for e in self.info["samples"]}

    def done(self, *samples):
        for s in samples or self.images:
            ElementTree.SubElement(self.images[s], "tag", label="done", source="manual")
        return self

    def box(self, s, track):
        return next(b for b in self.images[s].findall("box") if self.attribute(b, "track_id").text == str(track))

    @staticmethod
    def attribute(box, name):
        return next(a for a in box if a.get("name") == name)

    def move(self, s, track, x1, y1, x2, y2):
        for key, value in zip(("xtl", "ytl", "xbr", "ybr"), (x1, y1, x2, y2)):
            self.box(s, track).set(key, f"{value + self.pad:.2f}")

    def add_box(self, s, track, x1, y1, x2, y2, subtype="unknown"):
        box = ElementTree.SubElement(self.images[s], "box", label="car", source="manual", occluded="0", z_order="2")
        ElementTree.SubElement(box, "attribute", name="track_id").text = str(track)
        ElementTree.SubElement(box, "attribute", name="subtype").text = subtype
        for key, value in zip(("xtl", "ytl", "xbr", "ybr"), (x1, y1, x2, y2)):
            box.set(key, f"{value + self.pad:.2f}")
        return box

    def paint(self, s, label, mask, z=2):
        """A full-image mask drawn in CVAT."""
        ElementTree.SubElement(self.images[s], "mask", label=label, source="manual", occluded="0", z_order=str(z),
                               rle=", ".join(map(str, encode_rle(mask))), left=str(self.pad), top=str(self.pad),
                               width=str(mask.shape[1]), height=str(mask.shape[0]))

    def erase(self, s, *found):
        for tag in found:
            for el in self.images[s].findall(tag):
                self.images[s].remove(el)

    def zip(self, member="annotations.xml") -> Path:
        for box in self.root.iter("box"):
            for key in ("xtl", "ytl", "xbr", "ybr"):
                box.set(key, f"{float(box.get(key)):.2f}")  # as CVAT writes them
        path = Path(tempfile.mkdtemp(dir=TMP)) / "export.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(member, ElementTree.tostring(self.root, encoding="utf-8", xml_declaration=True))
        return path


TMP = None


class CvatCase(unittest.TestCase):
    def setUp(self):
        global TMP
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        TMP = self.data = Path(tmp.name)
        self.s = build_session(self.data / "datasets")
        # Make all three samples drafts of both kinds, with awkward numbers.
        tracks = jsonio.read_json(self.s.tracks_json)
        for i, meta in enumerate(self.s.samples()):
            sid = meta["sample_id"]
            if i:
                box, _ = labels.Box.from_xyxy_px(3.3337 + i, 5.1119, 13.7771, 14.4447, width=W, height=H)
                labels.write_labels(self.s.file("labels", sid), [box])
                tracks["boxes"][sid] = [{"line": 0, "track_id": 1, "occluded": i == 2, "truncated": False,
                                         "unclipped_xyxy_px": None}]
                images.write_mask(self.s.file("masks", sid), self.mask(i))
                for kind in meta["annotations"]:
                    meta["annotations"][kind] = provenance.apply(provenance.empty_record(), "generated", TOOL,
                                                                 date="2026-11-15T10:00:00Z")
                jsonio.write_json(self.s.file("meta", sid), meta)
        jsonio.write_json(self.s.tracks_json, tracks)
        self.assertTrue(validate_session(self.s.root).ok)

    @staticmethod
    def mask(seed):
        rng = np.random.default_rng(seed)
        return rng.choice(np.array([0, 1, 255], np.uint8), size=(H, W))

    def export(self, **kw):
        summary = export(self.s, data=self.data, **kw)
        self.name = summary["export"]
        return Review(Path(summary["path"]))

    def load(self, review, **kw):
        file = review if isinstance(review, Path) else review.zip()
        return import_review(kw.pop("name", self.name), file, MEMBER, data=self.data, **kw)

    def files(self, *, meta=False):
        return {str(p.relative_to(self.s.root)): p.read_bytes() for p in sorted(self.s.root.rglob("*"))
                if p.is_file() and (meta or p.parent.name != "meta")}

    def record(self, sid, kind="detection"):
        return jsonio.read_json(self.s.file("meta", sid))["annotations"][kind]

    def entries(self, sid):
        return jsonio.read_json(self.s.tracks_json)["boxes"][sid]

    def reasons(self, summary, sid=None):
        return [x["reason"] for x in summary["skipped"] if sid in (None, x["sample_id"])]


class AnnotationTests(unittest.TestCase):
    def test_rle(self):
        # the examples in CVAT's rle-utils.ts
        for flat, rle in (([0, 0, 0, 1], [3, 1]), ([1, 1, 0, 0], [0, 2, 2]), ([0, 0], [2]), ([1], [0, 1])):
            self.assertEqual(encode_rle(np.array([flat])), rle)
        rng = np.random.default_rng(1)
        for _ in range(20):
            m = rng.random((7, 11)) > rng.random()
            self.assertTrue((decode_rle(np.array(encode_rle(m)), 11, 7) == m).all())

    def test_layers(self):
        row = lambda value, z, start, n: (z, value, (np.array([0, n]), start, 0, n, 1))
        frame = annotations.Frame(masks=[row(255, 0, 0, 4), row(1, 0, 2, 4), row(1, 2, 0, 1)])
        self.assertEqual(frame.mask(6, 1, 0).tolist(), [[1, 255, 255, 255, 1, 1]])


class ExportTests(CvatCase):
    def test_contents(self):
        review = self.export()
        path = self.data / "cvat" / self.name
        with zipfile.ZipFile(path / "images.zip") as archive:
            self.assertEqual(archive.namelist(), [f"{n:06d}_{s}.png" for n, s in enumerate((S0, S1, S2))])
            with Image.open(io.BytesIO(archive.read(f"000000_{S0}.png"))) as im:
                got, p = np.asarray(im), review.pad
        self.assertEqual(got.shape, (H + 2 * p, W + 2 * p, 3))
        self.assertTrue((got[p:-p, p:-p] == images.read_rgb(self.s.file("rgb", S0))).all())
        names = [x["name"] for x in jsonio.read_json(path / "labels.json")]
        self.assertEqual(names, ["car", "drivable", "ignore", "done", "flagged"])
        box = review.box(S0, 2)  # the amodal box starts 3 px left of the image
        self.assertEqual(float(box.get("xtl")), p - 3)
        with self.assertRaises(ValueError):  # exports do not overwrite each other, names go up
            export(self.s, data=self.data, samples=["nope"])
        self.assertTrue(self.export() and self.name.endswith("_cvat-02"))

    def test_time_order_not_index(self):
        for i, meta in enumerate(self.s.samples()):  # 000002 is the oldest
            t = 1_800_000_000_000_000_000 - i * 10**9
            meta.update(rgb_timestamp_ns=t, depth_timestamp_ns=t + meta["pair_dt_ns"])
            jsonio.write_json(self.s.file("meta", meta["sample_id"]), meta)
        review = self.export()
        self.assertEqual([e["sample_id"] for e in review.info["samples"]], [S2, S1, S0])
        self.assertEqual([i.get("name") for i in review.root.findall("image")],
                         sorted(i.get("name") for i in review.root.findall("image")))  # CVAT sorts by name
        self.load(review.done())
        self.assertEqual({self.record(s)["status"] for s in (S0, S1, S2)}, {"reviewed"})

    def test_chosen_samples_and_kinds(self):
        review = self.export(samples=[S2, S0], kinds=("segmentation",))
        self.assertEqual([e["sample_id"] for e in review.info["samples"]], [S0, S2])
        self.assertEqual(list(review.root.iter("box")), [])
        self.assertEqual(list(self.export(limit=1).images), [S0])
        meta = jsonio.read_json(self.s.file("meta", S0))
        for kind in meta["annotations"]:
            meta["annotations"][kind] = provenance.apply(meta["annotations"][kind], "excluded", MEMBER,
                                                         exclusion_reason="motion_blur")
        jsonio.write_json(self.s.file("meta", S0), meta)
        self.assertEqual(list(self.export().images), [S1, S2])
        with self.assertRaises(ValueError):
            self.export(statuses=("excluded",))
        with self.assertRaisesRegex(ValueError, "nothing"):
            self.export(statuses=("corrected",))

    def test_flags(self):
        run = self.data / "autolabel" / "r"
        jsonio.write_json(run / "autolabel.json", {"session_id": SESSION_ID})
        jsonio.write_json(run / "flags-detection.json", {S1: [{"track_id": 1, "reasons": ["at_image_edge"]}]})
        jsonio.write_json(run / "flags-segmentation.json", {S2: ["no_floor <&>"]})
        review = self.export(runs=["r"])
        why = {s: [a.text for a in i.iterfind("tag[@label='flagged']/attribute")] for s, i in review.images.items()}
        self.assertEqual(why, {S0: [], S1: ["car 1: at_image_edge"], S2: ["no_floor <&>"]})
        self.assertEqual(list(self.export(runs=["r"], flagged=True).images), [S1, S2])
        jsonio.write_json(run / "autolabel.json", {"session_id": "20261115_e7-hallway_r09"})
        with self.assertRaises(ValueError):
            self.export(runs=["r"])

    def test_invalid_session_is_refused(self):
        self.s.file("depth", S0).unlink()
        with self.assertRaisesRegex(ValueError, "validation"):
            self.export()

    def test_failed_export_leaves_nothing(self):
        with mock.patch("farm.cvat.export._padded", side_effect=OSError("disk")), self.assertRaises(OSError):
            self.export()
        self.assertEqual(list((self.data / "cvat").iterdir()), [])


class ImportTests(CvatCase):
    def test_lossless(self):
        before = self.files()
        summary = self.load(self.export().done())
        self.assertEqual(self.files(), before)  # not one byte of labels, tracks or masks
        self.assertEqual(summary["reviewed"], {"detection": 3, "segmentation": 3})
        self.assertEqual((summary["skipped"], summary["validation_errors"]), ([], []))
        record = self.record(S2, "segmentation")
        self.assertEqual((record["status"], record["generator"]), ("reviewed", TOOL))
        self.assertEqual((record["history"][-1]["by"], record["history"][-1]["note"]), (MEMBER, f"cvat {self.name}"))

    def test_dry_run_writes_nothing(self):
        review = self.export().done()
        review.move(S0, 1, 5, 6, 15, 14)
        before = self.files(meta=True)
        summary = self.load(review, dry_run=True)
        self.assertEqual(summary["corrected"]["detection"], 1)
        self.assertEqual(self.files(meta=True), before)
        export(self.s, data=self.data, dry_run=True)
        self.assertEqual(len(list((self.data / "cvat").iterdir())), 1)

    def test_moved_box(self):
        review = self.export().done()
        review.move(S0, 1, 5, 6, 15, 14)
        old = self.s.file("labels", S0).read_text().splitlines()
        masks = self.s.file("masks", S0).read_bytes()
        summary = self.load(review)
        self.assertEqual(summary["corrected"], {"detection": 1, "segmentation": 0})
        self.assertEqual(self.record(S0)["status"], "corrected")
        self.assertEqual(self.record(S0, "segmentation")["status"], "reviewed")
        new = self.s.file("labels", S0).read_text().splitlines()
        self.assertEqual(new[1], old[1])  # the other car keeps its exact numbers
        self.assertEqual([round(v, 2) for v in labels.read_labels(self.s.file("labels", S0))[0].xyxy_px(W, H)], [5, 6, 15, 14])
        self.assertEqual(self.s.file("masks", S0).read_bytes(), masks)

    def test_tolerance(self):
        for shift, status in ((0.05, "reviewed"), (0.3, "corrected")):
            with self.subTest(shift):
                review = self.export(samples=[S1] if shift < 0.1 else [S2]).done()
                sid = next(iter(review.images))
                box = review.box(sid, 1)
                box.set("xtl", str(float(box.get("xtl")) + shift))
                self.load(review)
                self.assertEqual(self.record(sid)["status"], status)

    def test_amodal_and_truncated(self):
        review = self.export().done()
        review.move(S0, 1, 20, -5.5, 40.25, 10)      # pulled past two edges
        review.move(S0, 2, 0.4, 10, 6, 18)           # was truncated, now inside
        review.move(S1, 1, 25, 5, W + 0.6, 12)       # a sloppy edge, not a truncated car
        self.load(review)
        a, b = self.entries(S0)
        self.assertEqual((a["truncated"], a["unclipped_xyxy_px"]), (True, [20.0, -5.5, 40.25, 10.0]))
        self.assertEqual((b["truncated"], b["unclipped_xyxy_px"]), (False, None))
        self.assertEqual([round(v, 3) for v in labels.read_labels(self.s.file("labels", S0))[0].xyxy_px(W, H)], [20, 0, W, 10])
        self.assertFalse(self.entries(S1)[0]["truncated"])
        self.assertTrue(validate_session(self.s.root).ok)

    def test_occluded_only(self):
        review = self.export().done()
        review.box(S0, 2).set("occluded", "1")
        before = self.s.file("labels", S0).read_bytes()
        self.load(review)
        self.assertEqual(self.record(S0)["status"], "corrected")
        self.assertEqual(self.s.file("labels", S0).read_bytes(), before)
        entry = self.entries(S0)[1]
        self.assertEqual((entry["occluded"], entry["unclipped_xyxy_px"]), (True, [-3.0, 10.0, 6.0, 18.0]))

    def test_deleted_and_added_cars(self):
        review = self.export().done()
        review.images[S0].remove(review.box(S0, 1))
        review.images[S1].remove(review.box(S1, 1))
        review.add_box(S2, 7, 20, 3, 28, 9, "rc_car")
        summary = self.load(review)
        self.assertEqual([(e["line"], e["track_id"]) for e in self.entries(S0)], [(0, 2)])
        self.assertEqual((self.s.file("labels", S1).read_text(), self.entries(S1)), ("", []))
        self.assertEqual([(e["line"], e["track_id"]) for e in self.entries(S2)], [(0, 1), (1, 7)])
        self.assertTrue(self.entries(S2)[0]["occluded"])
        self.assertEqual(jsonio.read_json(self.s.tracks_json)["tracks"]["7"], {"subtype": "rc_car", "note": None})
        self.assertEqual((summary["new_tracks"], summary["validation_errors"]), ([7], []))

    def test_track_ids(self):
        review = self.export().done()
        review.attribute(review.box(S0, 1), "track_id").text = "9"     # renumbered
        review.add_box(S1, 1, 20, 3, 28, 9)                            # the same car twice
        review.add_box(S2, 0, 20, 3, 28, 9)                            # never given an id
        summary = self.load(review)
        self.assertEqual([e["track_id"] for e in self.entries(S0)], [2, 9])
        self.assertIn("same track_id", self.reasons(summary, S1)[0])
        self.assertIn("track_id '0'", self.reasons(summary, S2)[0])
        self.assertEqual([self.record(s)["status"] for s in (S1, S2)], ["generated"] * 2)
        # only detection is held back
        self.assertEqual([self.record(s, "segmentation")["status"] for s in (S1, S2)], ["reviewed"] * 2)

    def test_subtype_is_per_track(self):
        doc = jsonio.read_json(self.s.tracks_json)
        doc["tracks"]["1"]["subtype"] = None
        jsonio.write_json(self.s.tracks_json, doc)
        review = self.export().done()
        review.attribute(review.box(S1, 1), "subtype").text = "rc_car"  # one box is enough
        self.load(review)
        self.assertEqual(jsonio.read_json(self.s.tracks_json)["tracks"]["1"]["subtype"], "rc_car")
        self.assertEqual([self.record(s)["status"] for s in (S0, S1, S2)], ["reviewed", "corrected", "reviewed"])

    def test_subtype_conflict_and_renumbering(self):
        review = self.export().done()
        review.images[S0].remove(review.box(S0, 1))
        review.attribute(review.box(S0, 2), "track_id").text = "1"      # an rc_car box becomes track 1, an f1tenth
        self.assertIn("conflicting", self.reasons(self.load(review), S0)[0])
        self.assertEqual(jsonio.read_json(self.s.tracks_json)["tracks"]["1"]["subtype"], "f1tenth")
        self.assertEqual([self.record(s)["status"] for s in (S0, S1, S2)], ["generated", "reviewed", "reviewed"])
        doc = jsonio.read_json(self.s.tracks_json)
        doc["tracks"]["1"]["subtype"] = None
        jsonio.write_json(self.s.tracks_json, doc)
        review = self.export(statuses=("reviewed",), samples=[S1, S2]).done()
        review.attribute(review.box(S1, 1), "subtype").text = "rc_car"
        review.attribute(review.box(S2, 1), "subtype").text = "f1tenth"
        self.assertEqual(["conflicting" in r for r in self.reasons(self.load(review))], [True, True])
        for s in (S1, S2):  # all boxes agree: that is a change
            review.attribute(review.box(s, 1), "subtype").text = "rc_car"
        self.assertEqual(self.load(review)["corrected"]["detection"], 2)
        self.assertEqual(jsonio.read_json(self.s.tracks_json)["tracks"]["1"]["subtype"], "rc_car")

    def test_edited_mask_keeps_ignore(self):
        review = self.export().done()
        new = np.zeros((H, W), np.uint8)
        new[8:], new[:5, 3:9] = 1, 255
        review.erase(S0, "mask")
        review.paint(S0, "drivable", new == 1)
        review.paint(S0, "ignore", new == 255)
        review.erase(S1, "mask")
        summary = self.load(review)
        got = images.read_mask(self.s.file("masks", S0))
        self.assertTrue((got == new).all())
        self.assertEqual(sorted(np.unique(got)), [0, 1, 255])
        self.assertEqual(self.record(S0, "segmentation")["status"], "corrected")
        self.assertEqual(summary["emptied_masks"], [S1])
        self.assertFalse(images.read_mask(self.s.file("masks", S1)).any())

    def test_one_pixel_is_a_change(self):
        review = self.export().done()
        dot = np.zeros((H, W), bool)
        dot[0, np.flatnonzero(self.mask(1)[0] != 255)[0]] = True
        review.paint(S1, "ignore", dot)
        self.load(review)
        self.assertEqual(int((images.read_mask(self.s.file("masks", S1)) != self.mask(1)).sum()), 1)

    def test_paint_on_the_border_is_dropped(self):
        review = self.export().done()
        full = ElementTree.SubElement(review.images[S0], "mask", label="ignore", z_order="9", left="0", top="0")
        w, h = W + 2 * review.pad, H + 2 * review.pad
        full.set("width", str(w)), full.set("height", str(h)), full.set("rle", f"0, {w * h}")
        self.load(review)
        self.assertTrue((images.read_mask(self.s.file("masks", S0)) == 255).all())

    def test_partial(self):
        review = self.export().done(S1)
        summary = self.load(review)
        self.assertEqual((summary["not_done"], summary["reviewed"]["detection"]), (2, 1))
        self.assertEqual([self.record(s)["status"] for s in (S0, S1, S2)], ["generated", "reviewed", "generated"])
        # a job export holds only its own frames; later the rest
        review.root.remove(review.images[S1])
        summary = self.load(review, all_frames=True)
        self.assertEqual(summary["reviewed"]["detection"], 2)
        review = Review(self.data / "cvat" / self.name).done()
        summary = self.load(review)
        self.assertEqual((summary["already_imported"], summary["skipped"]), (6, []))
        self.assertEqual(len(self.record(S0)["history"]), 2)

    def test_reimport_of_corrections(self):
        review = self.export().done()
        review.add_box(S1, 7, 20, 3, 28, 9, "rc_car")
        self.load(review)
        before = self.files(meta=True)
        summary = self.load(review)
        self.assertEqual((summary["already_imported"], summary["skipped"], self.files(meta=True)), (6, [], before))
        review.move(S1, 7, 10, 3, 28, 9)  # edited again after the import: needs a new export
        self.assertIn("changed since", self.reasons(self.load(review))[0])
        self.assertEqual(self.files(meta=True), before)

    def test_stale(self):
        review = self.export().done()
        for sid, status in ((S0, "corrected"), (S1, "generated")):  # a person, and a generator re-run
            meta = jsonio.read_json(self.s.file("meta", sid))
            meta["annotations"]["detection"] = provenance.apply(
                meta["annotations"]["detection"], status, TOOL if status == "generated" else MEMBER)
            jsonio.write_json(self.s.file("meta", sid), meta)
        images.write_mask(self.s.file("masks", S2), np.ones((H, W), np.uint8))
        review.move(S0, 1, 5, 6, 15, 14)
        before = self.files()
        summary = self.load(review)
        self.assertEqual(self.files(), before)
        self.assertEqual([(x["sample_id"], x["kind"]) for x in summary["skipped"]],
                         [(S0, "detection"), (S1, "detection"), (S2, "segmentation")])
        self.assertTrue(all("changed since the export" in r for r in self.reasons(summary)))
        self.assertEqual(self.record(S2)["status"], "reviewed")

    def test_excluded_since_export(self):
        review = self.export().done()
        meta = jsonio.read_json(self.s.file("meta", S0))
        meta["annotations"]["detection"] = provenance.apply(meta["annotations"]["detection"], "excluded", MEMBER,
                                                            exclusion_reason="duplicate")
        jsonio.write_json(self.s.file("meta", S0), meta)
        self.assertIn("now excluded", self.reasons(self.load(review), S0)[0])
        self.assertEqual(self.record(S0)["status"], "excluded")

    def test_protected_statuses(self):
        self.load(self.export().done())
        review = self.export(statuses=("reviewed",)).done()
        review.move(S0, 1, 5, 6, 15, 14)
        summary = self.load(review)
        self.assertEqual((summary["corrected"]["detection"], summary["unchanged"]), (1, 5))
        self.assertEqual([self.record(s)["status"] for s in (S0, S1)], ["corrected", "reviewed"])
        review = self.export(statuses=("corrected",)).done()
        review.move(S0, 1, 6, 6, 15, 14)
        before = self.files(meta=True)
        self.assertIn("--overwrite-corrected", self.reasons(self.load(review))[0])
        self.assertEqual(self.files(meta=True), before)
        self.load(review, overwrite_corrected=True)
        self.assertEqual([e["status"] for e in self.record(S0)["history"]],
                         ["generated", "reviewed", "corrected", "corrected"])

    def test_labelled_from_nothing(self):
        for kind, path in (("labels", self.s.file("labels", S1)), ("masks", self.s.file("masks", S1))):
            path.unlink()
        doc, meta = jsonio.read_json(self.s.tracks_json), jsonio.read_json(self.s.file("meta", S1))
        del doc["boxes"][S1]
        meta["annotations"] = {k: provenance.empty_record() for k in meta["annotations"]}
        jsonio.write_json(self.s.tracks_json, doc)
        jsonio.write_json(self.s.file("meta", S1), meta)
        review = self.export(statuses=("none", "generated")).done()
        summary = self.load(review)
        self.assertEqual(self.reasons(summary), ["no mask was drawn"])
        self.assertEqual((self.record(S1)["status"], self.s.file("labels", S1).read_text()), ("corrected", ""))
        self.assertEqual(self.record(S1, "segmentation")["status"], "none")
        self.assertEqual(summary["validation_errors"], [])

    def test_kinds_not_exported_are_not_touched(self):
        review = self.export(kinds=("segmentation",)).done()
        review.add_box(S0, 1, 5, 5, 9, 9)
        summary = self.load(review)
        self.assertIn("not exported", self.reasons(summary)[0])
        self.assertEqual(self.record(S0)["status"], "generated")
        self.assertEqual(summary["reviewed"], {"detection": 0, "segmentation": 3})

    def test_bad_shapes_hold_back_their_frame(self):
        review = self.export().done()
        review.box(S0, 1).set("rotation", "12.00")
        review.images[S1].append(ElementTree.Element("polygon", label="drivable", points="1,1;2,2;3,1"))
        ElementTree.SubElement(review.images[S2], "box", label="truck", xtl="1", ytl="1", xbr="5", ybr="5")
        before = self.files()
        summary = self.load(review)
        self.assertEqual(sorted((x["sample_id"], x["kind"]) for x in summary["skipped"]),
                         [(S0, "detection"), (S1, "segmentation"), (S2, "detection"), (S2, "segmentation")])
        self.assertEqual(self.files(), before)
        for edit in ({"rle": "1, 2, x"}, {"rle": f"0, {10**9}"}, {"rle": "5, -2"}, {"left": "9999"}, {"width": "0"},
                     {"rle": str(10**30)}):
            with self.subTest(edit):
                review = self.export(samples=[S2]).done()
                review.images[S2].find("mask").attrib.update(edit)
                self.assertEqual([x["kind"] for x in self.load(review, dry_run=True)["skipped"]], ["segmentation"])
        for edit in ({"xtl": "nan"}, {"xbr": "inf"}, {"xbr": "0"}, {"xtl": "900", "xbr": "950"}, {"ytl": "x"}):
            with self.subTest(edit):
                review = self.export(samples=[S2]).done()
                with mock.patch.object(Review, "zip", lambda r: self.raw(r)):
                    review.box(S2, 1).attrib.update(edit)
                    self.assertEqual([x["kind"] for x in self.load(review, dry_run=True)["skipped"]], ["detection"])

    def raw(self, review, member="annotations.xml"):
        path = self.data / "raw.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(member, ElementTree.tostring(review.root, encoding="utf-8"))
        return path

    def test_annotations_never_uploaded(self):
        review = self.export().done()
        for sid in review.images:
            review.erase(sid, "box", "mask")
        before = self.files(meta=True)
        with self.assertRaisesRegex(ValueError, "uploaded"):
            self.load(review)
        self.assertEqual(self.files(meta=True), before)

    def test_files_that_are_not_this_export(self):
        before = self.files(meta=True)
        review = self.export().done()
        bad = {}
        bad["not a zip"] = self.data / "x.zip"
        bad["not a zip"].write_bytes(b"hello")
        bad["path traversal"] = review.zip("../annotations.xml")
        bad["missing file"] = review.zip("default.xml")
        double = self.data / "double.zip"
        with zipfile.ZipFile(double, "w") as archive, self.assertWarns(UserWarning):
            archive.writestr("annotations.xml", "<annotations/>")
            archive.writestr("annotations.xml", "<annotations/>")
        bad["two files"] = double
        corrupt = review.zip()
        raw = bytearray(corrupt.read_bytes())
        raw[200] ^= 0xFF  # inside the stored data: the CRC no longer fits
        corrupt.write_bytes(raw)
        bad["corrupt"] = corrupt
        deflated = self.data / "deflated.zip"
        with zipfile.ZipFile(deflated, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("annotations.xml", "<annotations/>" * 500)
        raw = bytearray(deflated.read_bytes())
        raw[45:55] = b"\xff" * 10
        deflated.write_bytes(raw)
        bad["broken deflate"] = deflated
        for name, text in (("xml", "<annotations>"), ("root", "<a><image/></a>"), ("video", "<annotations><track/></annotations>"),
                           ("doctype", '<!DOCTYPE a [<!ENTITY b "c">]><annotations><image/></annotations>')):
            bad[name] = self.data / f"{name}.xml"
            bad[name].write_text(text)
        bad["encoding"] = self.data / "utf16.xml"
        bad["encoding"].write_text("<annotations/>", encoding="utf-16")

        def edited(**attrs):
            r = Review(self.data / "cvat" / self.name).done()
            r.images[S0].attrib.update(attrs)
            return r.zip()

        bad["wrong size"] = edited(width="640")
        bad["other session"] = edited(name="000000_20261115_e7-hallway_r02_000000.png")
        bad["escaping name"] = edited(name=f"../000000_{S0}.png")
        bad["repeated"] = edited(name=f"000001_{S1}.png")
        for what, path in bad.items():
            with self.subTest(what), self.assertRaises(ValueError):
                self.load(path, all_frames=True)
        with mock.patch.object(annotations, "MAX_BYTES", 10), self.assertRaisesRegex(ValueError, "larger"):
            self.load(review)
        with self.assertRaises(ValueError):
            import_review(self.name, review.zip(), "not a name!", data=self.data)
        with self.assertRaises(ValueError):
            self.load(review, name="../cvat/" + self.name)
        self.assertEqual(self.files(meta=True), before)
        self.assertFalse((self.data / "annotations.xml").exists())

    def test_xml_without_zip(self):
        review = self.export().done()
        path = self.data / "annotations.xml"
        path.write_bytes(ElementTree.tostring(review.root))
        self.assertEqual(self.load(path)["reviewed"]["detection"], 3)

    def test_a_sample_is_written_whole_or_not_at_all(self):
        review = self.export().done()
        review.add_box(S1, 7, 20, 3, 28, 9)
        review.erase(S1, "mask")
        before = {k: v for k, v in self.files(meta=True).items() if S0 not in k}
        real = jsonio.write_json

        def fail(path, *a, **kw):
            if Path(path) == self.s.file("meta", S1):
                raise OSError("disk full")
            return real(path, *a, **kw)

        with mock.patch.object(importer.jsonio, "write_json", fail), self.assertRaises(OSError):
            self.load(review)
        self.assertEqual({k: v for k, v in self.files(meta=True).items() if S0 not in k}, before)
        self.assertEqual(self.record(S0)["status"], "reviewed")  # the sample before it stays
        self.assertTrue(validate_session(self.s.root).ok)
        self.assertEqual(self.load(review)["corrected"], {"detection": 1, "segmentation": 1})  # and it can go on

    def test_command(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, DATA_DIR=str(self.data)), redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["cvat", "export", SESSION_ID]), 0)
            self.name = json.loads(out.getvalue())["export"]
            file = str(Review(self.data / "cvat" / self.name).done(S0).zip())
            self.assertEqual(cli.main(["cvat", "import", self.name, file, "--by", MEMBER, "--dry-run"]), 0)
            self.assertEqual(self.record(S0)["status"], "generated")
            self.assertEqual(cli.main(["cvat", "import", self.name, file, "--by", MEMBER]), 0)
            self.assertEqual(cli.main(["cvat", "import", self.name, "nothing.zip", "--by", MEMBER]), 1)
            with self.assertRaises(SystemExit):
                cli.main(["cvat", "import", self.name, file])  # --by is required
        self.assertEqual(self.record(S0)["status"], "reviewed")


if __name__ == "__main__":
    unittest.main()
