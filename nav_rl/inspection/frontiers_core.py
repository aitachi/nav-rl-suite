"""Pure-logic frontier utilities for occupancy-grid exploration.

Behaviour ported from the upstream go2_exploration frontier_explorer.cpp:
free-cell / unknown-adjacency frontier definition, BFS clustering with a
minimum size, size-vs-distance goal scoring, blacklisted goals with TTL, and
the watchdog thresholds. No CHAMP or Go2 specific coupling; only numpy is
required (cv2 is used for the distance transform when available, with a pure
numpy/BFS fallback).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

try:  # optional fast path
    import cv2  # type: ignore
    _HAS_CV2 = True
except ImportError:  # pragma: no cover - exercised only without cv2
    cv2 = None
    _HAS_CV2 = False

Cells = np.ndarray  # (N, 2) array of (row, col)


@dataclass
class ExplorerParams:
    # Frontier definition / clustering
    free_threshold: int = 25        # occupancy value <= this counts as free
    min_frontier_size: int = 8      # cells; smaller clusters are dropped
    # Goal selection
    goal_clearance_m: float = 0.6   # goal must be this far from occupied cells
    max_goal_distance_m: float = 3.0  # preferred short goal steps
    gain_scale: float = 1.0         # weight of frontier size in the score
    potential_scale: float = 3.0    # weight of goal distance in the score
    # Blacklist
    blacklist_radius_m: float = 0.5
    blacklist_ttl_s: float = 30.0
    blacklist_retry_limit: int = 3
    # Watchdog
    arrival_radius_m: float = 0.55
    dwell_s: float = 3.0
    progress_dist_m: float = 0.25
    progress_timeout_s: float = 18.0
    goal_timeout_s: float = 60.0
    done_confirm_cycles: int = 3


@dataclass
class BlacklistEntry:
    x: float
    y: float
    until: float


@dataclass
class Blacklist:
    radius_m: float = 0.5
    ttl_s: float = 30.0
    entries: List[BlacklistEntry] = field(default_factory=list)

    def add(self, x: float, y: float, now: float) -> None:
        self.entries.append(BlacklistEntry(x, y, now + self.ttl_s))

    def purge(self, now: float) -> None:
        self.entries = [e for e in self.entries if e.until > now]

    def is_blocked(self, x: float, y: float, now: float) -> bool:
        for e in self.entries:
            if e.until <= now:
                continue
            if (e.x - x) ** 2 + (e.y - y) ** 2 <= self.radius_m ** 2:
                return True
        return False

    def clear(self) -> None:
        self.entries.clear()

    def __len__(self) -> int:
        return len(self.entries)


def occupancy_to_array(data, width: int, height: int) -> np.ndarray:
    """Reshape OccupancyGrid.data into a (height, width) array.

    Row index equals the grid y index (row 0 is the bottom row), matching the
    OccupancyGrid memory layout data[y * width + x].
    """
    return np.asarray(data, dtype=np.int16).reshape(height, width)


def _shift_or(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Boolean array shifted by (dr, dc); vacated cells are False."""
    out = np.zeros_like(a)
    h, w = a.shape
    r0, r1 = max(0, -dr), h - max(0, dr)
    c0, c1 = max(0, -dc), w - max(0, dc)
    out[r0:r1, c0:c1] = a[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return out


def frontier_mask(grid: np.ndarray, free_threshold: int) -> np.ndarray:
    """Free cells with at least one unknown (-1) 8-neighbour."""
    free = (grid >= 0) & (grid <= free_threshold)
    unknown = grid < 0
    neighbour_unknown = np.zeros_like(free)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            neighbour_unknown |= _shift_or(unknown, dr, dc)
    return free & neighbour_unknown


def cluster_frontiers(mask: np.ndarray, min_size: int) -> List[Cells]:
    """8-connected BFS clustering of the frontier mask."""
    visited = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    clusters: List[Cells] = []
    rows, cols = np.nonzero(mask)
    for r, c in zip(rows.tolist(), cols.tolist()):
        if visited[r, c]:
            continue
        cells = []
        queue = deque([(r, c)])
        visited[r, c] = True
        while queue:
            rr, cc = queue.popleft()
            cells.append((rr, cc))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w \
                            and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        queue.append((nr, nc))
        if len(cells) >= min_size:
            clusters.append(np.asarray(cells, dtype=np.int32))
    return clusters


def _bfs_distance_cells(blocked: np.ndarray, cap_cells: int) -> np.ndarray:
    """Multi-source BFS cell distance from blocked cells (fallback path)."""
    h, w = blocked.shape
    dist = np.full((h, w), cap_cells, dtype=np.int32)
    queue = deque()
    rows, cols = np.nonzero(blocked)
    for r, c in zip(rows.tolist(), cols.tolist()):
        dist[r, c] = 0
        queue.append((r, c))
    while queue:
        r, c = queue.popleft()
        d = dist[r, c] + 1
        if d >= cap_cells:
            continue
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and dist[nr, nc] > d:
                    dist[nr, nc] = d
                    queue.append((nr, nc))
    return dist


def clearance_map(grid: np.ndarray, free_threshold: int,
                  resolution: float, max_m: float = 10.0) -> np.ndarray:
    """Distance to the nearest occupied cell, in metres (unknown is open)."""
    blocked = grid > free_threshold
    if _HAS_CV2:
        free_u8 = (~blocked).astype(np.uint8)
        dist_px = cv2.distanceTransform(free_u8, cv2.DIST_L2, 3)
        return dist_px * resolution
    cap = int(max_m / max(resolution, 1e-6)) + 1
    return _bfs_distance_cells(blocked, cap).astype(np.float64) * resolution


def cells_to_world(cells: Cells, origin_xy, resolution: float) -> np.ndarray:
    """(N, 2) map-frame coordinates of cell centres."""
    origin = np.asarray(origin_xy, dtype=np.float64).reshape(1, 2)
    return origin + (cells[:, :2].astype(np.float64) + 0.5) * resolution


@dataclass
class GoalSelection:
    goal_xy: Tuple[float, float]
    score: float
    cluster_size: int


def select_goal(clusters: List[Cells],
                clearance: np.ndarray,
                robot_xy,
                origin_xy,
                resolution: float,
                blacklist: Blacklist,
                now: float,
                params: ExplorerParams) -> Optional[GoalSelection]:
    """Rank clusters by size-vs-distance score, pick the safest close cell."""
    robot = np.asarray(robot_xy, dtype=np.float64).reshape(2)
    best: Optional[GoalSelection] = None
    best_relaxed: Optional[GoalSelection] = None
    for cells in clusters:
        world = cells_to_world(cells, origin_xy, resolution)
        dist = np.hypot(world[:, 0] - robot[0], world[:, 1] - robot[1])
        clearance_ok = clearance[cells[:, 0], cells[:, 1]] \
            >= params.goal_clearance_m
        not_blacklisted = np.asarray([
            not blacklist.is_blocked(x, y, now)
            for x, y in zip(world[:, 0].tolist(), world[:, 1].tolist())
        ], dtype=bool)
        eligible = clearance_ok & not_blacklisted
        if not eligible.any():
            eligible = not_blacklisted  # relax clearance, keep blacklist
            if not eligible.any():
                continue
        idx = int(np.argmin(np.where(eligible, dist, np.inf)))
        d = float(dist[idx])
        score = params.gain_scale * len(cells) - params.potential_scale * d
        relaxed = not clearance_ok[idx]
        pick = GoalSelection(
            goal_xy=(float(world[idx, 0]), float(world[idx, 1])),
            score=score,
            cluster_size=len(cells),
        )
        if relaxed:
            if best_relaxed is None or pick.score > best_relaxed.score:
                best_relaxed = pick
        else:
            if best is None or pick.score > best.score:
                best = pick
    return best if best is not None else best_relaxed


def unknown_ratio(grid: np.ndarray) -> float:
    """Fraction of cells still unknown; coarse exploration coverage proxy."""
    return float((grid < 0).sum()) / float(grid.size)
