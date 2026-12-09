"""CVAT's annotations.xml: written for its "CVAT 1.1" importer, read from its "CVAT for images 1.1" exporter.

Images in CVAT have a grey border of `pad` pixels on every side, because CVAT clamps an edited box to the image and
amodal boxes must reach past it. In here, boxes and masks are in original image pixels.
"""

from __future__ import annotations

import io
import math
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from ..standard.images import DRIVABLE, IGNORE, NOT_DRIVABLE

CAR, DONE, FLAGGED = "car", "done", "flagged"
MASK_LABELS = {"drivable": DRIVABLE, "ignore": IGNORE}
LABEL_KIND = {CAR: "detection", **{name: "segmentation" for name in MASK_LABELS}}
NO_SUBTYPE = "unknown"
SUBTYPES = (NO_SUBTYPE, "rc_car", "f1tenth")
MAX_BYTES = 512 * 2**20
SHAPES = {"box", "mask", "polygon", "polyline", "points", "ellipse", "cuboid", "skeleton"}


def labels(kinds) -> list[dict]:
    """The task's labels, for CVAT's "Raw" label editor."""
    def attribute(name, input_type, default, values):
        return {"name": name, "mutable": False, "input_type": input_type, "default_value": default, "values": values}

    out = []
    if "detection" in kinds:
        out.append({"name": CAR, "color": "#ff6037", "type": "rectangle", "attributes": [
            attribute("track_id", "number", "0", ["0", "999999", "1"]),
            attribute("subtype", "select", NO_SUBTYPE, list(SUBTYPES))]})
    if "segmentation" in kinds:
        out.append({"name": "drivable", "color": "#2bd94f", "type": "mask", "attributes": []})
        out.append({"name": "ignore", "color": "#8a5cff", "type": "mask", "attributes": []})
    out.append({"name": DONE, "color": "#33ddff", "type": "tag", "attributes": []})
    out.append({"name": FLAGGED, "color": "#fafa37", "type": "tag",
                "attributes": [attribute("why", "text", "", [""])]})
    return out


@dataclass
class CarBox:
    track_id: int
    xyxy: tuple[float, float, float, float]  # the whole car, may reach past the image
    occluded: bool = False
    subtype: str | None = None


@dataclass
class Frame:
    """One <image>. `cars` and `masks` hold what was drawn, `problems` what could not be read, per kind."""

    cars: list[CarBox] = field(default_factory=list)
    masks: list[tuple[int, int, tuple]] = field(default_factory=list)  # (z_order, value, (runs, left, top, w, h))
    tags: set[str] = field(default_factory=set)
    problems: dict[str, list[str]] = field(default_factory=dict)

    def drawn(self, kind: str) -> bool:
        return bool(self.cars if kind == "detection" else self.masks) or kind in self.problems

    def mask(self, width: int, height: int, pad: int) -> np.ndarray:
        """0/1/255 at image size. A higher layer wins; on one layer, ignore wins."""
        full = np.full((height + 2 * pad, width + 2 * pad), NOT_DRIVABLE, np.uint8)
        for _, value, (runs, left, top, w, h) in sorted(self.masks, key=lambda m: m[:2]):
            full[top:top + h, left:left + w][decode_rle(runs, w, h)] = value
        return full[pad:pad + height, pad:pad + width].copy()


def encode_rle(mask: np.ndarray) -> list[int]:
    """CVAT's run lengths of a row-major mask, starting with the zeros."""
    flat = np.concatenate([[False], np.asarray(mask, bool).ravel()])
    edges = np.flatnonzero(np.diff(flat)) if flat.size > 1 else np.array([], int)
    return np.diff(np.concatenate([[0], edges, [flat.size - 1]])).tolist()


def decode_rle(runs: np.ndarray, w: int, h: int) -> np.ndarray:
    values = np.repeat(np.arange(len(runs)) % 2 == 1, runs)
    out = np.zeros(w * h, bool)
    out[:values.size] = values
    return out.reshape(h, w)


# ---- write

def frame_xml(number: int, name: str, width: int, height: int, pad: int, *, cars: list[CarBox] = (),
              mask: np.ndarray | None = None, why: list[str] = ()) -> str:
    out = [f'  <image id="{number}" name={quoteattr(name)} width="{width + 2 * pad}" height="{height + 2 * pad}">\n']
    for z, (label, value) in enumerate(MASK_LABELS.items()):
        ys, xs = np.nonzero(mask == value) if mask is not None else ((), ())
        if len(ys):
            top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            rle = ", ".join(map(str, encode_rle(mask[top:bottom, left:right] == value)))
            out.append(f'    <mask label="{label}" source="file" occluded="0" rle="{rle}" left="{left + pad}" '
                       f'top="{top + pad}" width="{right - left}" height="{bottom - top}" z_order="{z}"></mask>\n')
    for car in cars:
        x1, y1, x2, y2 = (f"{v + pad:.3f}" for v in car.xyxy)
        out.append(f'    <box label="{CAR}" source="file" occluded="{int(car.occluded)}" xtl="{x1}" ytl="{y1}" '
                   f'xbr="{x2}" ybr="{y2}" z_order="{len(MASK_LABELS)}">\n'
                   f'      <attribute name="track_id">{car.track_id}</attribute>\n'
                   f'      <attribute name="subtype">{car.subtype or NO_SUBTYPE}</attribute>\n    </box>\n')
    if why:
        out.append(f'    <tag label="{FLAGGED}" source="file">\n'
                   f'      <attribute name="why">{escape("; ".join(why))}</attribute>\n    </tag>\n')
    return "".join(out) + "  </image>\n"


def document(frames: list[str]) -> str:
    return ('<?xml version="1.0" encoding="utf-8"?>\n<annotations>\n  <version>1.1</version>\n'
            + "".join(frames) + "</annotations>\n")


# ---- read

def read_bytes(path: str | Path) -> bytes:
    """annotations.xml from a CVAT export zip (nothing is extracted to disk), or the xml itself."""
    path = Path(path)
    if path.suffix.lower() == ".xml":
        if path.stat().st_size > MAX_BYTES:
            raise ValueError(f"{path.name}: larger than {MAX_BYTES} bytes")
        return path.read_bytes()
    try:
        with zipfile.ZipFile(path) as archive:
            found = [i for i in archive.infolist() if i.filename == "annotations.xml"]
            if len(found) != 1:
                raise ValueError(f"{path.name}: {len(found)} annotations.xml at the top of the zip, expected 1; "
                                 "export as 'CVAT for images 1.1'")
            if found[0].file_size > MAX_BYTES:
                raise ValueError(f"{path.name}: annotations.xml is larger than {MAX_BYTES} bytes")
            return archive.read(found[0])  # checks the size and the CRC
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError, EOFError) as e:
        raise ValueError(f"{path.name}: not a readable zip: {e}") from e


def read(data: bytes, width: int, height: int, pad: int, names: set[str]) -> dict[str, Frame]:
    """{image name: Frame}. Raises when the file is not an export of this task; one frame's trouble goes in its problems."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"annotations.xml is not UTF-8: {e}") from e
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("annotations.xml has a DOCTYPE; CVAT does not write one")
    try:
        root = ElementTree.parse(io.BytesIO(data)).getroot()
    except ElementTree.ParseError as e:
        raise ValueError(f"annotations.xml is not XML: {e}") from e
    if root.tag != "annotations" or root.find("track") is not None or root.find("image") is None:
        raise ValueError("annotations.xml has no images, or has tracks; export as 'CVAT for images 1.1'")
    size = (str(width + 2 * pad), str(height + 2 * pad))
    frames: dict[str, Frame] = {}
    for image in root.findall("image"):
        name = image.get("name", "")
        if name not in names:
            raise ValueError(f"image {name!r} is not in this export")
        if name in frames:
            raise ValueError(f"image {name!r} is there twice")
        if (image.get("width"), image.get("height")) != size:
            raise ValueError(f"image {name!r} is {image.get('width')}x{image.get('height')}, not {size[0]}x{size[1]}")
        frame = frames[name] = Frame()
        for el in image:
            label = el.get("label", "")
            if el.tag == "tag":
                frame.tags.add(label)
                continue
            try:
                if el.tag == "box" and label == CAR:
                    frame.cars.append(_car(el, pad))
                elif el.tag == "mask" and label in MASK_LABELS:
                    frame.masks.append((int(el.get("z_order", "0")), MASK_LABELS[label], _mask(el, size)))
                elif el.tag in SHAPES or label:
                    raise ValueError(f"unexpected {el.tag} labelled {label!r}")
            except (ValueError, TypeError, KeyError, OverflowError) as e:
                for kind in [LABEL_KIND[label]] if label in LABEL_KIND else sorted(set(LABEL_KIND.values())):
                    frame.problems.setdefault(kind, []).append(str(e))
    return frames


def _car(el, pad: int) -> CarBox:
    if float(el.get("rotation", "0")) != 0:
        raise ValueError("a car box is rotated")
    x1, y1, x2, y2 = (float(el.attrib[k]) - pad for k in ("xtl", "ytl", "xbr", "ybr"))
    if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
        raise ValueError("a car box has no area")
    values = {a.get("name"): (a.text or "").strip() for a in el.iter("attribute")}
    track, subtype = values.get("track_id", ""), values.get("subtype", NO_SUBTYPE)
    if not (track.isascii() and track.isdigit() and int(track) > 0):
        raise ValueError(f"a car box has track_id {track!r}; give it a positive number")
    if subtype not in SUBTYPES:
        raise ValueError(f"a car box has subtype {subtype!r}")
    return CarBox(int(track), (x1, y1, x2, y2), el.get("occluded") == "1", None if subtype == NO_SUBTYPE else subtype)


def _mask(el, size: tuple[str, str]):
    runs = np.array([int(v) for v in el.attrib["rle"].split(",")], dtype=np.int64)
    left, top, w, h = (int(el.attrib[k]) for k in ("left", "top", "width", "height"))
    if min(left, top) < 0 or min(w, h) < 1 or left + w > int(size[0]) or top + h > int(size[1]):
        raise ValueError("a mask reaches outside the image")
    if (runs < 0).any() or (runs > w * h).any() or runs.sum() > w * h:
        raise ValueError("a mask has a broken rle")
    return runs, left, top, w, h
