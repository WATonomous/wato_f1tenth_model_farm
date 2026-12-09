"""Drivable-area mask of one frame (Data Standard, section 9).

Distances on the floor come from a plane fitted to the near floor, not from raw depth: on the E7 floors, reflections
make 30-60% of the floor within 5 m read more than 5 m (measured 2026-12-01).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ..standard.images import DRIVABLE, IGNORE, NOT_DRIVABLE


def polygons_mask(polygons, height: int, width: int) -> np.ndarray:
    image = Image.new("L", (width, height))
    for polygon in polygons:
        ImageDraw.Draw(image).polygon([(x * width, y * height) for x, y in polygon], fill=1)
    return np.asarray(image).astype(bool)


def fit_plane(depth_mm: np.ndarray, k: dict, floor: np.ndarray, *, min_points: int = 1500, tol_m: float = 0.02,
              min_inliers: float = 0.6) -> tuple[np.ndarray, float] | None:
    """(normal, camera height) of the floor in the camera frame, from near floor pixels; None when it doesn't fit."""
    h, _ = depth_mm.shape
    v, u = np.nonzero(floor & (depth_mm > 300) & (depth_mm < 2500) & (np.arange(h)[:, None] > 0.7 * h))
    if len(v) < min_points:
        return None
    rng = np.random.default_rng(0)
    pick = rng.choice(len(v), min(4000, len(v)), replace=False)
    z = depth_mm[v[pick], u[pick]] / 1000.0
    points = np.stack([(u[pick] - k["cx"]) / k["fx"] * z, (v[pick] - k["cy"]) / k["fy"] * z, z], 1)
    best = None
    for _ in range(150):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal = normal / length * (1 if normal[1] > 0 else -1)
        if normal[1] < 0.8:  # y is down: the floor's normal is close to it
            continue
        inliers = np.abs(points @ normal - normal @ a) < tol_m
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.mean() < min_inliers:
        return None
    centre = points[best].mean(0)
    normal = np.linalg.svd(points[best] - centre)[2][-1]
    normal = normal if normal[1] > 0 else -normal
    return normal, float(normal @ centre)


def plane_distance(plane: tuple[np.ndarray, float], k: dict, height: int, width: int) -> np.ndarray:
    """Forward distance (m) to the floor plane at every pixel; inf at and above the horizon."""
    normal, offset = plane
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    slope = normal[0] * (u - k["cx"]) / k["fx"] + normal[1] * (v - k["cy"]) / k["fy"] + normal[2]
    return np.where(slope > 1e-6, offset / np.maximum(slope, 1e-6), np.inf)


def _pieces(mask: np.ndarray, min_area: int) -> np.ndarray:
    labels, n = ndimage.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = sizes >= min_area
    keep[0] = False
    return keep[labels]


def inside_tubes(floor: np.ndarray, tubes: np.ndarray, ego: np.ndarray, gap: int) -> np.ndarray | None:
    """The floor the recording car stands on, bounded by the tubes: flood fill from the bottom centre (above the ego
    car). Tubes are thickened by `gap` px for the fill so it can't leak between them. None without a seed."""
    ball = ndimage.generate_binary_structure(2, 2)
    open_floor = floor & ~ndimage.binary_dilation(tubes, ball, iterations=gap)
    h, w = floor.shape
    labels, _ = ndimage.label(open_floor)
    band = slice(w // 2 - w // 20, w // 2 + w // 20 + 1)
    for row in range(h - 1, h // 2, -1):
        if ego[row, band].any():
            continue
        seeds = labels[row, band]
        seeds = seeds[seeds > 0]
        if len(seeds):
            core = labels == np.bincount(seeds).argmax()
            return ndimage.binary_dilation(core, ball, iterations=gap, mask=floor & ~tubes)
    return None


def compose(groups: dict[str, list[np.ndarray]], cars: list[np.ndarray], plane, k: dict, environment: str,
            ego: np.ndarray, cfg: dict) -> tuple[np.ndarray | None, list[str]]:
    """(mask or None, flags). groups: {"floor" | "tube" | "fixed" | "thing": [region masks]}."""
    h, w = ego.shape
    blank = np.zeros((h, w), bool)

    def merged(masks):
        return np.logical_or.reduce(masks) if len(masks) else blank.copy()

    flags: list[str] = []
    floor = merged(groups.get("floor", []))
    if floor.mean() < cfg["min_floor"]:
        return None, ["no_floor"]
    if plane is None:
        return None, ["no_ground_plane"]
    things, cut = list(cars), [*cars]
    for name in ("fixed", "thing"):
        for region in groups.get(name, []):
            if (region & floor).sum() > cfg["max_overlap"] * floor.sum():
                flags.append(f"ignored_{name}_region_over_floor")
                continue
            cut.append(region)
            if name == "thing":
                things.append(region)
    tubes = merged(groups.get("tube", []))
    found = merged(cut) | tubes
    holes = ndimage.binary_fill_holes(floor) & ~floor
    holes &= ~_pieces(holes, cfg["fill_holes"])  # only small ones, enclosed by floor
    holes &= ~found
    drivable = (floor | holes) & ~found & ~ego
    if environment == "tube_track":
        if not tubes.any():
            return None, flags + ["no_tubes"]
        inner = inside_tubes(drivable, tubes, ego, cfg["tube_gap"])
        if inner is None:
            return None, flags + ["no_seed"]
        drivable = inner
    drivable = _pieces(drivable, cfg["min_area"])

    distance = plane_distance(plane, k, h, w)
    mask = np.full((h, w), NOT_DRIVABLE, np.uint8)
    mask[drivable] = DRIVABLE
    far = (floor | holes) & (distance > cfg["far_m"])
    mask[far & ~found] = IGNORE
    # A thing is judged where it meets the floor. One that doesn't touch it (a wall sign, an object cut off above the
    # floor) has no known distance and stays 0.
    near_floor = ndimage.binary_dilation(floor, iterations=cfg["touch"])
    for thing in things:
        foot = thing & near_floor
        if foot.any() and distance[foot].min() > cfg["far_m"]:
            mask[thing & (mask != DRIVABLE)] = IGNORE
    mask[tubes & ~merged(things)] = NOT_DRIVABLE
    mask[ego] = IGNORE
    return mask, flags
