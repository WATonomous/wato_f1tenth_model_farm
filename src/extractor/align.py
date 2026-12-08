"""Camera geometry for bags without the driver's aligned depth: TF chains and depth re-projected into the RGB image.

    >>> color_from_depth = np.linalg.inv(chain(tf, "camera_color_optical_frame")) @ chain(tf, "camera_depth_optical_frame")
    >>> aligned = align(depth_mm, depth_k, rgb_k, color_from_depth, 640, 480)
"""

from __future__ import annotations

import numpy as np


def matrix(transform) -> np.ndarray:
    """4x4 from a geometry_msgs/Transform."""
    q, t = transform.rotation, transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = t.x, t.y, t.z
    return m


def chain(tf: dict[str, tuple[str, np.ndarray]], frame: str, root: str | None = None) -> np.ndarray:
    """root <- frame, following {child: (parent, parent <- child)}. Without root, up to the top of the tree."""
    m, seen = np.eye(4), set()
    while frame != root and frame in tf:
        if frame in seen:
            raise ValueError(f"/tf_static has a loop at {frame}")
        seen.add(frame)
        parent, step = tf[frame]
        m, frame = step @ m, parent
    if root is not None and frame != root:
        raise ValueError(f"/tf_static does not connect {frame} to {root}")
    return m


def reaches(tf: dict, frame: str, root: str) -> bool:
    try:
        chain(tf, frame, root)
        return True
    except ValueError:
        return False


def align(depth: np.ndarray, depth_k, color_k, color_from_depth: np.ndarray, width: int, height: int) -> np.ndarray:
    """Depth (mm) re-projected into the colour image. Each depth pixel fills the colour pixels its footprint covers
    (as librealsense does); the nearest depth wins. depth_k and color_k are (fx, fy, cx, cy); no lens distortion."""
    fx, fy, cx, cy = depth_k
    gx, gy, gcx, gcy = color_k
    v, u = np.nonzero(depth)
    z = depth[v, u].astype(np.float64) / 1000.0

    def project(du, dv):
        p = np.stack([(u + du - cx) / fx * z, (v + dv - cy) / fy * z, z, np.ones_like(z)])
        q = color_from_depth @ p
        return q[0] / q[2] * gx + gcx, q[1] / q[2] * gy + gcy, q[2]

    x0, y0, _ = project(-.5, -.5)
    x1, y1, _ = project(.5, .5)
    _, _, zc = project(0, 0)
    xa, ya = np.floor(np.minimum(x0, x1) + .5).astype(int), np.floor(np.minimum(y0, y1) + .5).astype(int)
    xb, yb = np.floor(np.maximum(x0, x1) + .5).astype(int), np.floor(np.maximum(y0, y1) + .5).astype(int)
    mm = np.rint(zc * 1000).astype(np.int64)
    best = np.full((height, width), 1 << 30, np.int64)
    for dy in range(int(min(6, (yb - ya).max(initial=0))) + 1):
        for dx in range(int(min(6, (xb - xa).max(initial=0))) + 1):
            x, y = xa + dx, ya + dy
            ok = (x <= xb) & (y <= yb) & (x >= 0) & (y >= 0) & (x < width) & (y < height) & (mm > 0) & (mm < 65536)
            layer = np.full((height, width), 1 << 30, np.int64)
            np.minimum.at(layer, (y[ok], x[ok]), mm[ok])
            best = np.minimum(best, layer)
    out = np.zeros((height, width), np.uint16)
    hit = best < (1 << 30)
    out[hit] = best[hit]
    return out
