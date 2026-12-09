"""Pair RGB and depth frames by nearest capture time, each depth frame used once (Data Standard, section 4)."""

from __future__ import annotations

from bisect import bisect_left
from typing import Hashable, Sequence

Frame = tuple[int, Hashable]  # (header.stamp in ns, anything that names the frame)


def pair_frames(rgb: Sequence[Frame], depth: Sequence[Frame], max_dt_ns: int) -> list[tuple[Frame, Frame]]:
    """[(rgb frame, depth frame)] in RGB time order. A shared depth frame goes to the closest RGB candidate.

    Each RGB frame takes its nearest depth frame within max_dt_ns (inclusive). Ties prefer the earlier depth
    timestamp, then the earlier RGB timestamp, then the name. Rejected RGB frames are not rematched to another depth.
    """
    if max_dt_ns < 0:
        raise ValueError("Pairing tolerance must be nonnegative")
    depth = sorted(depth)
    depth_times = [stamp for stamp, _ in depth]
    winners: dict = {}
    for rgb_time, rgb_name in sorted(rgb):
        index = bisect_left(depth_times, rgb_time)
        candidates = depth[max(0, index - 1):index + 1]
        if not candidates:
            continue
        depth_time, depth_name = min(candidates, key=lambda frame: (abs(frame[0] - rgb_time), frame))
        delta = depth_time - rgb_time
        if abs(delta) > max_dt_ns:
            continue
        candidate = (abs(delta), rgb_time, rgb_name, depth_time, depth_name)
        if depth_name not in winners or candidate < winners[depth_name]:
            winners[depth_name] = candidate
    pairs = sorted(winners.values(), key=lambda pair: (pair[1], pair[2]))
    return [((rgb_time, rgb_name), (depth_time, depth_name)) for _, rgb_time, rgb_name, depth_time, depth_name in pairs]
