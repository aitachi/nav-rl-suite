"""Zone segmentation core: occupancy grid in, zones out.

Algorithm ported from go2_zones zone_segmenter.py:
1. small isolated obstacle islands (area < island_max_m2, span < wall_span_m)
   are re-marked as free so they do not cut rooms apart;
2. free-space distance transform; cells deeper than core_dist_m become room
   cores; 8-connected components of the cores seed a watershed;
3. watershed labels split the free space into zones; each zone exposes area,
   centroid, a deepest-point navigation goal and a boundary polygon.

Grid convention: row index equals the OccupancyGrid y index (row 0 at the
bottom), matching inspection_exploration.frontiers_core.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

WATERSHED_BOUNDARY = -1
BACKGROUND_LABEL = 1


@dataclass
class ZoneParams:
    free_threshold: int = 25
    island_max_m2: float = 2.5
    wall_span_m: float = 3.0
    core_dist_m: float = 1.6
    min_area_m2: float = 6.0
    contour_epsilon_m: float = 0.3


@dataclass
class ZoneData:
    zone_id: int
    label: str
    area_m2: float
    center_xy: Tuple[float, float]
    nav_point_xy: Tuple[float, float]
    polygon_xy: List[Tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'zone_id': self.zone_id,
            'label': self.label,
            'area_m2': round(self.area_m2, 2),
            'center': [round(v, 3) for v in self.center_xy],
            'nav_point': [round(v, 3) for v in self.nav_point_xy],
            'polygon': [[round(x, 3), round(y, 3)]
                        for x, y in self.polygon_xy],
        }


def free_mask(grid: np.ndarray, free_threshold: int) -> np.ndarray:
    return (grid >= 0) & (grid <= free_threshold)


def fill_obstacle_islands(grid: np.ndarray, free: np.ndarray,
                          resolution: float,
                          params: ZoneParams) -> np.ndarray:
    """Turn small isolated obstacle blobs into free space."""
    obstacle = (grid > params.free_threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        obstacle, connectivity=8)
    out = free.copy()
    for i in range(1, count):
        area_m2 = stats[i, cv2.CC_STAT_AREA] * resolution * resolution
        span_m = max(stats[i, cv2.CC_STAT_WIDTH],
                     stats[i, cv2.CC_STAT_HEIGHT]) * resolution
        if area_m2 < params.island_max_m2 and span_m < params.wall_span_m:
            out |= (labels == i)
    return out


def _polygon_from_mask(mask: np.ndarray, resolution: float, origin,
                       epsilon_px: float) -> List[Tuple[float, float]]:
    padded = np.pad(mask.astype(np.uint8), 1)
    contours, _ = cv2.findContours(
        padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return []
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        contour = np.array([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]],
                           dtype=np.int32)
    else:
        contour = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(contour, epsilon_px, True)
    polygon = []
    for pt in approx.reshape(-1, 2):
        col, row = int(pt[0]) - 1, int(pt[1]) - 1  # undo the pad
        polygon.append((origin[0] + (col + 0.5) * resolution,
                        origin[1] + (row + 0.5) * resolution))
    return polygon


def segment(grid: np.ndarray, resolution: float, origin,
            params: Optional[ZoneParams] = None) -> List[ZoneData]:
    params = params or ZoneParams()
    free = free_mask(grid, params.free_threshold)
    free = fill_obstacle_islands(grid, free, resolution, params)

    dist_m = cv2.distanceTransform(
        free.astype(np.uint8), cv2.DIST_L2, 5) * resolution
    cores = ((dist_m >= params.core_dist_m) & free).astype(np.uint8)
    n_cores, core_labels = cv2.connectedComponents(cores, connectivity=8)

    markers = np.full(grid.shape, BACKGROUND_LABEL, dtype=np.int32)
    if n_cores <= 1:
        # No room is deeper than core_dist_m: keep a single zone.
        markers[free] = 2
        ws_labels = markers
    else:
        for i in range(1, n_cores):
            markers[core_labels == i] = i + 1
        gray = np.where(free, 255, 0).astype(np.uint8)
        image = cv2.merge((gray, gray, gray))
        ws_labels = cv2.watershed(image, markers)

    raw = []
    for lab in range(BACKGROUND_LABEL + 1, n_cores + 1):
        zmask = (ws_labels == lab) & free
        count = int(zmask.sum())
        if count == 0:
            continue
        area_m2 = count * resolution * resolution
        if area_m2 < params.min_area_m2:
            continue
        ys, xs = np.nonzero(zmask)
        center_col, center_row = float(xs.mean()), float(ys.mean())
        deepest = int(np.argmax(np.where(zmask, dist_m, -1.0)))
        d_row, d_col = divmod(deepest, grid.shape[1])
        raw.append((area_m2, zmask, center_row, center_col, d_row, d_col))

    raw.sort(key=lambda item: item[0], reverse=True)
    zones: List[ZoneData] = []
    for idx, (area_m2, zmask, c_row, c_col, d_row, d_col) in enumerate(raw):
        polygon = _polygon_from_mask(
            zmask, resolution, origin,
            params.contour_epsilon_m / resolution)
        zones.append(ZoneData(
            zone_id=idx + 1,
            label=f'zone_{idx + 1:02d}',
            area_m2=area_m2,
            center_xy=(origin[0] + (c_col + 0.5) * resolution,
                       origin[1] + (c_row + 0.5) * resolution),
            nav_point_xy=(origin[0] + (d_col + 0.5) * resolution,
                          origin[1] + (d_row + 0.5) * resolution),
            polygon_xy=polygon,
        ))
    return zones


def zones_to_json(zones: Sequence[ZoneData]) -> dict:
    return {'zone_count': len(zones),
            'zones': [z.to_dict() for z in zones]}


def point_in_polygon(x: float, y: float,
                     polygon: Sequence[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        crosses = (y1 > y) != (y2 > y)
        if crosses:
            t = (y - y1) / (y2 - y1)
            if x < x1 + t * (x2 - x1):
                inside = not inside
    return inside


def zone_of_point(zones: Sequence[ZoneData], x: float, y: float) -> str:
    """Zone label containing the point; falls back to the nearest centre."""
    for z in zones:
        if z.polygon_xy and point_in_polygon(x, y, z.polygon_xy):
            return z.label
    if zones:
        best = min(zones, key=lambda z: (z.center_xy[0] - x) ** 2
                   + (z.center_xy[1] - y) ** 2)
        return best.label
    return 'unknown'
