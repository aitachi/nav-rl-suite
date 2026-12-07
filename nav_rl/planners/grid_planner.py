"""Occupancy-grid global planners: A*, Dijkstra, Greedy, Theta*-lite.

Grids follow the ROS OccupancyGrid convention used across the suite:
row index == y index, cell values: -1 unknown, 0 free, 100 occupied
(anything > FREE_THR is treated as occupied).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

FREE_THR = 25
NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1),
             (0, 1), (1, -1), (1, 0), (1, 1))


def _occupied(grid: np.ndarray) -> np.ndarray:
    return grid > FREE_THR


def _octile(dr: int, dc: int) -> float:
    dr, dc = abs(dr), abs(dc)
    return max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc)


def plan(grid: np.ndarray, start: Tuple[int, int],
         goal: Tuple[int, int], algo: str = 'astar',
         line_of_sight_pass: bool = False
         ) -> Optional[List[Tuple[int, int]]]:
    """Plan on the grid; returns cells (row, col) start->goal or None.

    algo: astar | dijkstra | greedy. line_of_sight_pass applies a Theta*
    style shortcutting post-pass (any-angle paths).
    """
    h, w = grid.shape
    blocked = _occupied(grid)
    sr, sc = start
    gr, gc = goal
    if not (0 <= sr < h and 0 <= sc < w and 0 <= gr < h and 0 <= gc < w):
        return None
    if blocked[sr, sc] or blocked[gr, gc]:
        return None

    g_cost = np.full((h, w), np.inf)
    came = {}
    if algo == 'dijkstra':
        def priority(cost, r, c):
            return cost
    elif algo == 'greedy':
        def priority(cost, r, c):
            return _octile(gr - r, gc - c)
    elif algo == 'astar':
        def priority(cost, r, c):
            return cost + _octile(gr - r, gc - c)
    else:
        raise ValueError(f'unknown algo {algo}')

    g_cost[sr, sc] = 0.0
    open_heap = [(priority(0.0, sr, sc), 0, 0.0, sr, sc)]
    tie = 0
    while open_heap:
        _, _, cost, r, c = heapq.heappop(open_heap)
        if cost > g_cost[r, c]:
            continue
        if (r, c) == (gr, gc):
            path = [(r, c)]
            while path[-1] != (sr, sc):
                path.append(came[path[-1]])
            path.reverse()
            if line_of_sight_pass:
                path = _shortcut(grid, path)
            return path
        for dr, dc in NEIGHBORS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or blocked[nr, nc]:
                continue
            if dr and dc:
                # No corner cutting: a diagonal step is only legal when both
                # orthogonal cells are free (otherwise the path squeezes
                # between two diagonally-touching obstacles).
                if blocked[r + dr, c] or blocked[r, c + dc]:
                    continue
            step = 1.41421356 if dr and dc else 1.0
            new_cost = cost + step
            if new_cost < g_cost[nr, nc]:
                g_cost[nr, nc] = new_cost
                came[(nr, nc)] = (r, c)
                tie += 1
                heapq.heappush(open_heap,
                               (priority(new_cost, nr, nc), tie,
                                new_cost, nr, nc))
    return None


def _los_free(grid: np.ndarray, blocked: np.ndarray,
              a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    """Supercover line check between two cells (samples both flank cells of
    diagonal crossings, so shortcuts cannot squeeze obstacle corners)."""
    (r0, c0), (r1, c1) = a, b
    steps = int(max(abs(r1 - r0), abs(c1 - c0))) * 2 + 1
    pr = pc = None
    for i in range(steps + 1):
        t = i / steps
        r = int(round(r0 + t * (r1 - r0)))
        c = int(round(c0 + t * (c1 - c0)))
        if blocked[r, c]:
            return False
        if pr is not None and abs(r - pr) == 1 and abs(c - pc) == 1:
            if blocked[r, pc] or blocked[pr, c]:
                return False
        pr, pc = r, c
    return True


def _shortcut(grid: np.ndarray,
              path: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    blocked = _occupied(grid)
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _los_free(grid, blocked, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def path_length_world(path: List[Tuple[int, int]],
                      resolution: float) -> float:
    if len(path) < 2:
        return 0.0
    arr = np.asarray(path, dtype=np.float64)
    return float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1))
                 * resolution)


def waypoints_from_path(path: List[Tuple[int, int]], origin_xy,
                        resolution: float,
                        spacing_cells: int = 40) -> List[Tuple[float, float]]:
    """Decimate the path into sparse map-frame waypoints."""
    out = []
    for idx in range(0, len(path), spacing_cells):
        r, c = path[idx]
        out.append((origin_xy[0] + (c + 0.5) * resolution,
                    origin_xy[1] + (r + 0.5) * resolution))
    if path and out[-1] != path[-1]:
        r, c = path[-1]
        out.append((origin_xy[0] + (c + 0.5) * resolution,
                    origin_xy[1] + (r + 0.5) * resolution))
    return out


def grid_from_world(world, resolution: float = 0.1) -> np.ndarray:
    """Rasterise a nav_rl.envs.world.World into an occupancy grid."""
    size_cells = int(world.size / resolution)
    grid = np.zeros((size_cells, size_cells), dtype=np.int8)
    for r in range(size_cells):
        for c in range(size_cells):
            x = c * resolution
            y = r * resolution
            if world.collision_distance(x, y, resolution):
                grid[r, c] = 100
    return grid
