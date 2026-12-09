"""Bag extraction on tiny bags written here: no ROS, no real recording. Skipped without the extract extra."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from farm.extractor.pair_frames import pair_frames
from farm.standard import images, jsonio
from farm.standard.layout import SessionDir
from farm.standard.validate import validate_session

HAVE_ROSBAGS = importlib.util.find_spec("rosbags") is not None and importlib.util.find_spec("zstandard") is not None
SESSION = "20261201_test-hall_r01"
W, H = 32, 24
K = (40.0, 40.0, 16.0, 12.0)
T0 = 1_796_000_000_000_000_000
MS = 1_000_000


class PairTests(unittest.TestCase):
    """The pairing rules of PR #22, which section 4 asks for."""

    def test_nearest_within_tolerance_inclusive(self):
        pairs = pair_frames([(0, "a"), (100, "b")], [(10, "x"), (111, "y")], 10)
        self.assertEqual(pairs, [((0, "a"), (10, "x"))])

    def test_a_depth_frame_is_used_once_and_the_loser_is_not_rematched(self):
        pairs = pair_frames([(0, "a"), (8, "b")], [(6, "x"), (20, "y")], 15)
        self.assertEqual(pairs, [((8, "b"), (6, "x"))])

    def test_ties_prefer_the_earlier_depth(self):
        self.assertEqual(pair_frames([(10, "a")], [(5, "x"), (15, "y")], 5), [((10, "a"), (5, "x"))])

    def test_negative_tolerance(self):
        self.assertRaises(ValueError, pair_frames, [], [], -1)


def zstd_depth(depth: np.ndarray, use_gzip: bool = False) -> bytes:
    """zstd_image_transport: <IIBII height, width, bigendian, step, len(encoding)>, encoding, compressed pixels."""
    import zstandard

    raw = depth.astype("<u2").tobytes()
    body = gzip.compress(raw) if use_gzip else zstandard.ZstdCompressor().compress(raw)
    return struct.pack("<IIBII", depth.shape[0], depth.shape[1], 0, depth.shape[1] * 2, 5) + b"16UC1" + body


def rgb_of(i: int) -> np.ndarray:
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[..., 0], rgb[..., 1] = i * 20, np.arange(W, dtype=np.uint8)[None, :] * 4
    return rgb


def depth_of(i: int) -> np.ndarray:
    depth = np.full((H, W), 1000 + i, np.uint16)
    depth[0, 0] = 0
    return depth


def write_bag(path: Path, *, aligned: bool = True, frames: int = 6, depth_offsets_ms=None, mcap: bool = True) -> None:
    """RGB (PNG) and depth at 30 Hz with camera_info and /tf_static, like the car's car_data preset."""
    from rosbags.rosbag2 import Writer
    from rosbags.rosbag2.writer import StoragePlugin
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_JAZZY)
    T = ts.types
    stamp = lambda ns: T["builtin_interfaces/msg/Time"](sec=ns // 10**9, nanosec=ns % 10**9)  # noqa: E731
    header = lambda ns, frame: T["std_msgs/msg/Header"](stamp=stamp(ns), frame_id=frame)  # noqa: E731
    depth_name = "aligned_depth_to_color" if aligned else "depth"
    depth_frame = "camera_color_optical_frame" if aligned else "camera_depth_optical_frame"

    def info(frame):
        k = np.array([K[0], 0, K[2], 0, K[1], K[3], 0, 0, 1], float)
        return T["sensor_msgs/msg/CameraInfo"](
            header=header(T0, frame), height=H, width=W, distortion_model="plumb_bob", d=np.zeros(5), k=k,
            r=np.eye(3).ravel(), p=np.zeros(12), binning_x=0, binning_y=0,
            roi=T["sensor_msgs/msg/RegionOfInterest"](x_offset=0, y_offset=0, height=0, width=0, do_rectify=False))

    def transform(parent, child, x=0.0):
        return T["geometry_msgs/msg/TransformStamped"](
            header=header(T0, parent), child_frame_id=child, transform=T["geometry_msgs/msg/Transform"](
                translation=T["geometry_msgs/msg/Vector3"](x=x, y=0.0, z=0.0),
                rotation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0)))

    offsets = depth_offsets_ms or [0] * frames
    with Writer(path, version=8, storage_plugin=StoragePlugin.MCAP if mcap else StoragePlugin.SQLITE3) as bag:
        def add(topic, msgtype):
            return bag.add_connection(topic, msgtype, typestore=ts)

        rgb_c = add("/camera/camera/color/image_raw/compressed", "sensor_msgs/msg/CompressedImage")
        depth_c = add(f"/camera/camera/{depth_name}/image_raw/zstd" if aligned else "/camera/camera/depth/image_rect_raw/zstd",
                      "sensor_msgs/msg/CompressedImage")
        cinfo_c = add("/camera/camera/color/camera_info", "sensor_msgs/msg/CameraInfo")
        dinfo_c = add(f"/camera/camera/{depth_name}/camera_info", "sensor_msgs/msg/CameraInfo")
        tf_c = add("/tf_static", "tf2_msgs/msg/TFMessage")
        tf = T["tf2_msgs/msg/TFMessage"](transforms=[
            transform("base_link", "camera_link", 0.1), transform("camera_link", "camera_color_optical_frame"),
            transform("camera_link", "camera_depth_optical_frame")])
        bag.write(tf_c, T0, ts.serialize_cdr(tf, tf.__msgtype__))
        for c, frame in ((cinfo_c, "camera_color_optical_frame"), (dinfo_c, depth_frame)):
            msg = info(frame)
            bag.write(c, T0, ts.serialize_cdr(msg, msg.__msgtype__))
        for i in range(frames):
            t = T0 + i * 33 * MS
            png = io.BytesIO()
            Image.fromarray(rgb_of(i)).save(png, format="PNG")
            msg = T["sensor_msgs/msg/CompressedImage"](header=header(t, "camera_color_optical_frame"),
                                                       format="rgb8; png compressed rgb8",
                                                       data=np.frombuffer(png.getvalue(), np.uint8))
            bag.write(rgb_c, t + 1, ts.serialize_cdr(msg, msg.__msgtype__))
            td = t + offsets[i] * MS
            msg = T["sensor_msgs/msg/CompressedImage"](header=header(td, depth_frame), format="16UC1; zstd",
                                                       data=np.frombuffer(zstd_depth(depth_of(i), i % 2 == 1), np.uint8))
            bag.write(depth_c, td + 2, ts.serialize_cdr(msg, msg.__msgtype__))


@unittest.skipUnless(HAVE_ROSBAGS, "needs ./setup_env.sh --extras extract")
class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        self.bag = self.data / "recordings" / SESSION

    def tearDown(self):
        self.tmp.cleanup()

    def extract(self, **kw):
        from farm.extractor.extract import extract

        return extract(self.bag, SESSION, "hallway", data=self.data, **kw)

    def test_aligned_bag_to_a_valid_session(self):
        write_bag(self.bag, depth_offsets_ms=[0, 2, 30, 0, -3, 0])  # frame 2 has no depth within 10 ms
        summary = self.extract()
        self.assertEqual((summary["rgb_frames"], summary["paired"], summary["samples"], summary["aligned_by"]),
                         (6, 5, 5, "realsense_driver"))
        s = SessionDir(self.data / "datasets" / SESSION)
        self.assertEqual([str(i) for i in validate_session(s.root).issues], [])
        self.assertEqual(s.sample_ids(), [f"{SESSION}_{i:06d}" for i in range(5)])
        source = [0, 1, 3, 4, 5]  # the unpaired frame is not a sample
        for n, i in enumerate(source):
            sid = f"{SESSION}_{n:06d}"
            np.testing.assert_array_equal(images.read_rgb(s.file("rgb", sid)), rgb_of(i))
            np.testing.assert_array_equal(images.read_depth(s.file("depth", sid)), depth_of(i))
        meta = jsonio.read_json(s.file("meta", f"{SESSION}_000001"))
        self.assertEqual((meta["pair_dt_ns"], meta["annotations"]["detection"]["status"]), (2 * MS, "none"))
        doc = jsonio.read_json(s.session_json)
        self.assertEqual(doc["pairing"], {"max_dt_ns": 10 * MS, "rgb_frames": 6, "paired": 5, "rejected": 1})
        self.assertEqual((doc["source"]["bag_path"], doc["source"]["storage"], doc["source"]["rgb_source_encoding"]),
                         (f"recordings/{SESSION}", "mcap", "png"))
        self.assertEqual(doc["calibration"]["rgb_to_base_link"]["translation_m"], [0.1, 0.0, 0.0])
        self.assertEqual(doc["calibration"]["rgb_intrinsics"], dict(zip(("fx", "fy", "cx", "cy"), K)))
        self.assertFalse(any(p.name.endswith(".part") for p in (self.data / "datasets").iterdir()))

    def test_stride_window_and_limit(self):
        write_bag(self.bag, frames=10, mcap=False)
        self.assertEqual(self.extract(stride=3, dry_run=True)["samples"], 4)  # 0, 3, 6, 9
        self.assertFalse((self.data / "datasets" / SESSION).exists())
        self.assertEqual(self.extract(stride=2, start_s=0.05, end_s=0.25, limit=2)["samples"], 2)
        meta = jsonio.read_json(SessionDir(self.data / "datasets" / SESSION).file("meta", f"{SESSION}_000001"))
        self.assertEqual(meta["rgb_timestamp_ns"], T0 + 4 * 33 * MS)  # frames 2, 4 (6 is cut by the limit)
        self.assertEqual(jsonio.read_json(self.data / "datasets" / SESSION / "session.json")["source"]["storage"],
                         "sqlite3")

    def test_raw_depth_is_aligned_here(self):
        write_bag(self.bag, aligned=False)
        summary = self.extract()
        self.assertEqual(summary["aligned_by"], "extraction")
        s = SessionDir(self.data / "datasets" / SESSION)
        self.assertEqual([str(i) for i in validate_session(s.root).errors], [])
        depth = images.read_depth(s.file("depth", f"{SESSION}_000000"))
        # same intrinsics, same place: every pixel but the hole keeps its depth
        self.assertEqual(int(np.median(depth[depth > 0])), 1000)
        self.assertGreater((depth > 0).mean(), 0.9)

    def test_refusals(self):
        from farm.extractor.extract import extract

        write_bag(self.bag)
        self.assertRaises(ValueError, extract, self.bag, "not-a-session", "hallway", data=self.data)
        self.assertRaises(ValueError, extract, self.bag, SESSION, "garage", data=self.data)
        self.assertRaisesRegex(ValueError, "no messages", self.extract, rgb_topic="/nope/image_raw")
        self.extract()
        self.assertRaises(FileExistsError, self.extract)
        with mock.patch("farm.extractor.extract._write", side_effect=RuntimeError("disk full")):
            other = SESSION.replace("_r01", "_r02")
            self.assertRaises(RuntimeError, extract, self.bag, other, "hallway", data=self.data)
        self.assertEqual(sorted(p.name for p in (self.data / "datasets").iterdir()), [SESSION])  # nothing left over

    def test_cli(self):
        write_bag(self.bag)
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"DATA_DIR": str(self.data)}), redirect_stdout(out), redirect_stderr(out):
            from farm import cli

            code = cli.main(["extract", str(self.bag), "--session", SESSION, "--environment", "hallway", "--stride", "2"])
            again = cli.main(["extract", str(self.bag), "--session", SESSION, "--environment", "hallway"])
        self.assertEqual((code, again), (0, 1))
        self.assertEqual(json.loads(out.getvalue().split("farm extract:")[0])["samples"], 3)


if __name__ == "__main__":
    unittest.main()
