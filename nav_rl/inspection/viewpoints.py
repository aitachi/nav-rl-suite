"""Viewpoint sampling for zone inspection (pure logic, no ROS).

Strategy ported from the upstream zone_inspector viewpoint stage: sample a
grid over the zone polygon, keep points that stay a safety margin away from
the polygon boundary, prefer points close to the robot, cap the count.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

XY = Tuple[float, float]


def point_in_polygon(x: float, y: float, polygon: Sequence[XY]) -> bool:
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            t = (y - y1) / (y2 - y1)
            if x < x1 + t * (x2 - x1):
                inside = not inside
    return inside


def distance_to_segment(px: float, py: float, a: XY, b: XY) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    if length2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def polygon_centroid(polygon: Sequence[XY]) -> XY:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _distance_to_boundary(x: float, y: float,
                          polygon: Sequence[XY]) -> float:
    return min(distance_to_segment(x, y, polygon[i],
                                   polygon[(i + 1) % len(polygon)])
               for i in range(len(polygon)))


def sample_viewpoints(polygon: Sequence[XY],
                      robot_xy: Optional[XY] = None,
                      spacing_m: float = 3.0,
                      safety_margin_m: float = 0.5,
                      max_viewpoints: int = 4) -> List[XY]:
    """Grid-sample safe viewpoints inside the polygon, robot-nearest first."""
    if len(polygon) < 3:
        centroid = polygon_centroid(list(polygon) or [(0.0, 0.0)])
        return [centroid]
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    candidates: List[XY] = []
    nx = max(1, int((max(xs) - min(xs)) / spacing_m) + 1)
    ny = max(1, int((max(ys) - min(ys)) / spacing_m) + 1)
    for i in range(nx):
        for j in range(ny):
            x = min(xs) + spacing_m * (i + 0.5)
            y = min(ys) + spacing_m * (j + 0.5)
            if not point_in_polygon(x, y, polygon):
                continue
            if _distance_to_boundary(x, y, polygon) < safety_margin_m:
                continue
            candidates.append((x, y))
    if not candidates:
        centroid = polygon_centroid(polygon)
        return [centroid]
    if robot_xy is not None:
        candidates.sort(
            key=lambda p: (p[0] - robot_xy[0]) ** 2 + (p[1] - robot_xy[1]) ** 2)
    return candidates[:max(1, max_viewpoints)]


def spin_duration(angular_speed: float = 0.4,
                  extra_rad: float = 0.35) -> float:
    """Time needed to rotate 2*pi + overlap at the given angular speed."""
    return (2.0 * math.pi + extra_rad) / max(angular_speed, 1e-6)
