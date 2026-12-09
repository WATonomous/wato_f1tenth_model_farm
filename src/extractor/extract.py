"""A rosbag2 recording -> a Data Standard session in data/datasets/ (sections 2, 4, 5, 6 and 7).

    farm extract data/recordings/20261201_pse5-hallway_r01 --session 20261201_pse5-hallway_r01 \\
        --environment hallway --stride 15

Written by Maggie Wu (magi-wuu, PR #22): the depth decoder and the pairing are theirs. Uses the driver's depth
aligned to colour when the bag has it, otherwise aligns the raw depth here. Reads bags with `rosbags`, without ROS.
"""

from __future__ import annotations

import gzip
import io
import shutil
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from ..standard import ids, images, jsonio, schema
from ..standard.layout import data_dir, datasets_dir
from ..standard.validate import validate_session
from .align import align, chain, matrix, reaches
from .pair_frames import pair_frames

TOOL = "farm-extract@0.2.0"
RGB_TOPIC = "/camera/camera/color/image_raw/compressed"
ALIGNED_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw/zstd"
RAW_TOPIC = "/camera/camera/depth/image_rect_raw/zstd"
IMAGE = "sensor_msgs/msg/CompressedImage"
CAMERA = "Intel RealSense D435i"


def decode_depth(data):
    """Read the zstd_image_transport header, including row stride and endianness."""
    import zstandard

    if len(data) < 17:
        raise ValueError("Truncated Zstd image header")
    height, width, bigendian, step, encoding_size = struct.unpack_from("<IIBII", data)
    offset = 17 + encoding_size
    if offset >= len(data) or not width or not height:
        raise ValueError("Invalid Zstd image dimensions or encoding length")
    encoding = data[17:offset].decode("utf-8")
    if encoding != "16UC1":
        raise ValueError(f"Expected 16UC1 depth, received {encoding!r}")
    if step < width * 2 or bigendian not in (0, 1):
        raise ValueError("Invalid depth row stride or byte order")
    expected_size = height * step
    payload = io.BytesIO(data[offset:])
    if data[offset:offset + 2] == b"\x1f\x8b":
        stream = gzip.GzipFile(fileobj=payload)
    else:
        stream = zstandard.ZstdDecompressor().stream_reader(payload)
    with stream:
        raw = stream.read(expected_size + 1)
    if len(raw) != expected_size:
        raise ValueError("Decompressed depth size does not match its header")
    dtype = np.dtype(">u2" if bigendian else "<u2")
    pixels = np.ndarray((height, width), dtype=dtype, buffer=raw, strides=(step, 2))
    return pixels.astype(np.uint16)


def info_topic(image_topic: str) -> str:
    """/camera/camera/color/image_raw/compressed -> /camera/camera/color/camera_info."""
    parts = image_topic.split("/")
    cut = next((i for i, p in enumerate(parts) if p.startswith("image")), None)
    if cut is None:
        raise ValueError(f"cannot tell the camera_info topic of {image_topic}")
    return "/".join(parts[:cut] + ["camera_info"])


def stamp_ns(message) -> int:
    return int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)


def intrinsics(info) -> tuple[float, float, float, float]:
    return tuple(float(info.k[i]) for i in (0, 4, 2, 5))


def extract(bag: str | Path, session_id: str, environment: str, *, stride: int = 1, start_s: float = 0.0,
            end_s: float | None = None, limit: int | None = None, rgb_topic: str = RGB_TOPIC,
            depth_topic: str | None = None, max_dt_ns: int = schema.MAX_PAIR_DT_NS, camera_model: str = CAMERA,
            data=None, dry_run: bool = False) -> dict:
    """Write data/datasets/<session_id>/ from a bag folder or .mcap file. Refuses a session that exists.

    Every RGB frame is paired (section 4); then every `stride`-th pair between start_s and end_s seconds after the
    first RGB frame becomes a sample, at most `limit`. Samples are numbered 0, 1, ... in time order.
    """
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    if not ids.is_session_id(session_id):
        raise ValueError(f"not a session ID (<YYYYMMDD>_<location>_r<NN>): {session_id!r}")
    if environment not in schema.ENVIRONMENTS:
        raise ValueError(f"environment must be one of {schema.ENVIRONMENTS}")
    if stride < 1 or (limit is not None and limit < 1) or not 0 <= max_dt_ns <= schema.MAX_PAIR_DT_NS:
        raise ValueError(f"stride and limit must be positive, max_dt_ns 0..{schema.MAX_PAIR_DT_NS}")
    target = datasets_dir(data) / session_id
    if target.exists():
        raise FileExistsError(f"{target} exists; a session is never overwritten (Data Standard, section 2)")
    bag = Path(bag)
    typestore = get_typestore(Stores.ROS2_JAZZY)

    with Reader(bag) as reader:
        topics = {c.topic: c for c in reader.connections}
        if depth_topic is None:
            depth_topic = ALIGNED_TOPIC if ALIGNED_TOPIC in topics else RAW_TOPIC
        if rgb_topic == depth_topic:
            raise ValueError("the RGB and depth topics must be different")
        rgb_info, depth_info = info_topic(rgb_topic), info_topic(depth_topic)
        for topic in (rgb_topic, depth_topic, rgb_info, depth_info):
            if not any(c.topic == topic and c.msgcount for c in reader.connections):
                raise ValueError(f"the bag has no messages on {topic}")
        for topic in (rgb_topic, depth_topic):
            if topics[topic].msgtype != IMAGE:
                raise ValueError(f"expected {IMAGE} on {topic}, found {topics[topic].msgtype}")

        # First pass: timestamps, camera_info and /tf_static, to pair and choose before decoding any image.
        stamps: dict[str, list[tuple[int, int]]] = {rgb_topic: [], depth_topic: []}
        info, tf, fmt = {}, {}, None
        wanted = [c for c in reader.connections if c.topic in (rgb_topic, depth_topic, rgb_info, depth_info, "/tf_static")]
        for connection, bag_time, raw in reader.messages(connections=wanted):
            message = typestore.deserialize_cdr(raw, connection.msgtype)
            if connection.topic == "/tf_static":
                for t in message.transforms:
                    tf[t.child_frame_id] = (t.header.frame_id, matrix(t.transform))
            elif connection.topic in (rgb_info, depth_info):
                info.setdefault(connection.topic, message)
            else:
                stamps[connection.topic].append((stamp_ns(message), bag_time))
                if connection.topic == rgb_topic and fmt is None:
                    fmt = message.format
        cinfo, dinfo = info[rgb_info], info[depth_info]
        width, height = int(cinfo.width), int(cinfo.height)
        driver = dinfo.header.frame_id == cinfo.header.frame_id  # the driver already put depth in colour's frame
        if driver and ((int(dinfo.width), int(dinfo.height)) != (width, height) or intrinsics(dinfo) != intrinsics(cinfo)):
            raise ValueError(f"{depth_topic} is in the colour frame but not at the colour camera's size and intrinsics")
        if not driver and any(abs(float(v)) > 1e-6 for v in (*cinfo.d, *dinfo.d)):
            raise ValueError("raw depth with lens distortion: aligning it here assumes none")
        color_frame = cinfo.header.frame_id
        depth_frame = "camera_depth_optical_frame" if driver else dinfo.header.frame_id
        color_from_depth = None
        if depth_frame in tf and color_frame in tf:
            color_from_depth = np.linalg.inv(chain(tf, color_frame)) @ chain(tf, depth_frame)
        if not driver and color_from_depth is None:
            raise ValueError("raw depth needs /tf_static between the depth and colour frames to be aligned")

        rgb_times = sorted(t for t, _ in stamps[rgb_topic])
        pairs = pair_frames([(t, t) for t in rgb_times], [(t, t) for t, _ in stamps[depth_topic]], max_dt_ns)
        if not pairs:
            raise ValueError("no RGB frame has a depth frame within max_dt_ns")
        first = rgb_times[0]
        window = [(r, d) for (r, _), (d, _) in pairs
                  if start_s <= (r - first) / 1e9 and (end_s is None or (r - first) / 1e9 <= end_s)]
        kept = window[::stride][:limit]
        summary = {"session_id": session_id, "rgb_frames": len(rgb_times), "depth_frames": len(stamps[depth_topic]),
                   "paired": len(pairs), "samples": len(kept), "aligned_by": "realsense_driver" if driver else "extraction"}
        if not kept:
            raise ValueError("no pairs between start and end")
        if dry_run:
            return summary

        index = {r: i for i, (r, _) in enumerate(kept)}
        depth_for, depth_of = dict(kept), {d: r for r, d in kept}
        # Written under a temporary parent, then renamed: a session is either whole or not there.
        work = target.with_name(f".{session_id}.part")
        if work.exists():
            raise FileExistsError(f"{work} is left from an interrupted extraction; look at it, then delete it")
        part = work / session_id
        part.mkdir(parents=True)
        try:
            # Second pass: decode only the chosen frames; a pair is written once both halves are in.
            pending_rgb, pending_depth = {}, {}
            wanted = [c for c in reader.connections if c.topic in (rgb_topic, depth_topic)]
            for connection, _, raw in reader.messages(connections=wanted):
                message = typestore.deserialize_cdr(raw, connection.msgtype)
                stamp = stamp_ns(message)
                if connection.topic == rgb_topic and stamp in index:
                    with Image.open(io.BytesIO(bytes(message.data))) as image:
                        pending_rgb[stamp] = np.asarray(image.convert("RGB"))
                    key = stamp
                elif connection.topic == depth_topic and stamp in depth_of:
                    key = depth_of[stamp]
                    pending_depth[key] = decode_depth(bytes(message.data))
                else:
                    continue
                if key in pending_rgb and key in pending_depth:
                    _write(part, session_id, index[key], key, depth_for[key], pending_rgb.pop(key),
                           pending_depth.pop(key), None if driver else (intrinsics(dinfo), intrinsics(cinfo), color_from_depth))
            written = len(list((part / "meta").glob("*.json"))) if (part / "meta").exists() else 0
            if written != len(kept):
                raise ValueError(f"wrote {written} of {len(kept)} samples: some chosen frames could not be read back")

            base = None
            if reaches(tf, color_frame, "base_link"):
                b = chain(tf, color_frame, "base_link")
                base = {"rotation": b[:3, :3].ravel().round(6).tolist(), "translation_m": b[:3, 3].round(6).tolist()}
            try:
                bag_path = bag.resolve().relative_to(data_dir(data).resolve()).as_posix()
            except ValueError:
                bag_path = str(bag.resolve())
            jsonio.write_json(part / "session.json", {
                "schema_version": schema.SCHEMA_VERSION, "session_id": session_id, "environment": environment,
                "location": ids.parse_session_id(session_id)[1],
                "recorded_start_ns": rgb_times[0], "recorded_end_ns": rgb_times[-1],
                "source": {"bag_path": bag_path, "storage": _storage(bag),
                           "rgb_topic": rgb_topic, "rgb_source_encoding": _encoding(fmt), "rgb_info_topic": rgb_info,
                           "depth_topic": depth_topic, "depth_info_topic": depth_info},
                "camera": {"model": camera_model, "serial": None, "firmware": None},
                "image": {"width": width, "height": height},
                "depth": {"units": "mm", "invalid_value": 0, "source_depth_scale_m": 0.001, "aligned_to_rgb": True,
                          "aligned_by": summary["aligned_by"]},
                "calibration": {
                    "source": "camera_info", "rgb_intrinsics": dict(zip(("fx", "fy", "cx", "cy"), intrinsics(cinfo))),
                    "distortion_model": cinfo.distortion_model, "distortion_coeffs": [float(x) for x in cinfo.d],
                    "depth_to_rgb": None if color_from_depth is None else {
                        "rotation": color_from_depth[:3, :3].ravel().round(6).tolist(),
                        "translation_m": color_from_depth[:3, 3].round(6).tolist()},
                    "rgb_to_base_link": base},
                "pairing": {"max_dt_ns": max_dt_ns, "rgb_frames": len(rgb_times), "paired": len(pairs),
                            "rejected": len(rgb_times) - len(pairs)},
                "extraction": {"tool": TOOL, "date": jsonio.utc_now(), "stride": stride}})
            report = validate_session(part)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
    if not report.ok:
        raise ValueError(f"the session does not validate (left in {part}): {[str(i) for i in report.errors[:5]]}")
    part.rename(target)
    work.rmdir()
    return {**summary, "path": str(target), "warnings": [str(i) for i in report.warnings]}


def _storage(bag: Path) -> str | None:
    """mcap or sqlite3, from the bag's files."""
    files = [bag] if bag.is_file() else list(bag.iterdir())
    kinds = {{".mcap": "mcap", ".db3": "sqlite3"}.get(f.suffix) for f in files} - {None}
    return kinds.pop() if len(kinds) == 1 else None


def _encoding(fmt: str | None) -> str | None:
    """CompressedImage.format ("rgb8; jpeg compressed bgr8") -> jpeg or png."""
    if fmt is None:
        return None
    return next((name for name in ("jpeg", "png") if name in fmt.lower()), fmt)


def _write(root: Path, session_id: str, frame_index: int, rgb_time: int, depth_time: int, rgb: np.ndarray,
           depth: np.ndarray, geometry) -> None:
    height, width = rgb.shape[:2]
    if geometry is not None:
        depth = align(depth, geometry[0], geometry[1], geometry[2], width, height)
    elif depth.shape != (height, width):
        raise ValueError(f"depth is {depth.shape[1]}x{depth.shape[0]}, RGB {width}x{height}: not aligned")
    sid = ids.make_sample_id(session_id, frame_index)
    images.write_rgb(root / "rgb" / f"{sid}.png", rgb, overwrite=False)
    images.write_depth(root / "depth" / f"{sid}.png", depth, overwrite=False)
    meta = schema.new_meta(session_id, frame_index, rgb_time, depth_time, width, height,
                           round(images.depth_valid_fraction(depth), 4))
    jsonio.write_json(root / "meta" / f"{sid}.json", meta, overwrite=False)
