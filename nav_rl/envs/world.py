"""Procedural 2D worlds for navigation RL: axis-aligned box obstacles.

Worlds are fully seeded and reproducible. Every episode can re-sample a world
(domain randomization over layouts) with a guaranteed free spawn / goal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

WORLD_SIZE = 10.0
WALL_MARGIN = 0.3


@dataclass
class World:
    """A square world with outer walls and rectangular obstacles."""

    size: float = WORLD_SIZE
    boxes: List[Tuple[float, float, float, float]] = field(default_factory=list)
    """Each box is (x_min, y_min, x_max, y_max)."""

    # ------------------------------------------------------------------ geom
    def collision_distance(self, x: float, y: float, radius: float) -> bool:
        """True when the disc (x, y, radius) intersects any box or wall."""
        if (x - radius < WALL_MARGIN or y - radius < WALL_MARGIN
                or x + radius > self.size - WALL_MARGIN
                or y + radius > self.size - WALL_MARGIN):
            return True
        for (x0, y0, x1, y1) in self.boxes:
            dx = max(x0 - x, 0.0, x - x1)
            dy = max(y0 - y, 0.0, y - y1)
            if dx * dx + dy * dy < radius * radius:
                return True
        return False

    def free_sample(self, radius: float, rng: np.random.Generator,
                    away_from: Optional[Sequence[float]] = None,
                    min_dist: float = 3.0) -> Tuple[float, float]:
        """Sample a collision-free point, optionally far from `away_from`."""
        for _ in range(2000):
            x = float(rng.uniform(WALL_MARGIN + radius + 0.2,
                                  self.size - WALL_MARGIN - radius - 0.2))
            y = float(rng.uniform(WALL_MARGIN + radius + 0.2,
                                  self.size - WALL_MARGIN - radius - 0.2))
            if self.collision_distance(x, y, radius):
                continue
            if away_from is not None:
                if np.hypot(x - away_from[0], y - away_from[1]) < min_dist:
                    continue
            return x, y
        raise RuntimeError('failed to sample a free point')

    def raycast(self, x: float, y: float, theta: float,
                max_range: float) -> float:
        """Distance from (x, y) along heading theta to the nearest geometry."""
        return float(self.raycast_all(x, y, np.array([theta]),
                                       max_range)[0])

    def _boxes_array(self) -> np.ndarray:
        cached = getattr(self, '_boxes_np', None)
        if cached is None or cached.shape[0] != len(self.boxes):
            self._boxes_np = (np.asarray(self.boxes, dtype=np.float64)
                              .reshape(-1, 4))
        return self._boxes_np

    def raycast_all(self, x: float, y: float, thetas: np.ndarray,
                    max_range: float) -> np.ndarray:
        """Vectorized ray distances for many headings at once."""
        thetas = np.asarray(thetas, dtype=np.float64)
        dx = np.cos(thetas)
        dy = np.sin(thetas)
        dx[np.abs(dx) < 1e-12] = 1e-12
        dy[np.abs(dy) < 1e-12] = 1e-12
        best = np.full(thetas.shape, max_range, dtype=np.float64)

        boxes = self._boxes_array()
        if boxes.shape[0]:
            tx1 = (boxes[None, :, 0] - x) / dx[:, None]
            tx2 = (boxes[None, :, 2] - x) / dx[:, None]
            ty1 = (boxes[None, :, 1] - y) / dy[:, None]
            ty2 = (boxes[None, :, 3] - y) / dy[:, None]
            tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
            tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
            valid = (tmin <= tmax) & (tmax > 0.0)
            hit = np.where(valid, np.clip(tmin, 0.0, max_range), max_range)
            best = np.minimum(best, hit.min(axis=1))

        m, size = WALL_MARGIN, self.size
        for value, is_vertical in ((m, True), (size - m, True),
                                   (m, False), (size - m, False)):
            if is_vertical:
                t = (value - x) / dx
                other = y + t * dy
            else:
                t = (value - y) / dy
                other = x + t * dx
            ok = (t > 0.0) & (t < best) & (other >= m) & (other <= size - m)
            best = np.where(ok, t, best)
        return np.minimum(best, max_range)

    def segment_free(self, x0: float, y0: float, x1: float, y1: float,
                     radius: float, samples: int = 24) -> bool:
        """Coarse straight-line clearance check (used for goal validation)."""
        for t in np.linspace(0.0, 1.0, samples):
            if self.collision_distance(x0 + t * (x1 - x0),
                                       y0 + t * (y1 - y0), radius):
                return False
        return True


def _ray_box(ox: float, oy: float, dx: float, dy: float,
             x0: float, y0: float, x1: float, y1: float,
             max_range: float) -> Optional[float]:
    """Slab-method ray/AABB intersection distance."""
    tmin, tmax = 0.0, max_range
    for origin, direction, low, high in ((ox, dx, x0, x1), (oy, dy, y0, y1)):
        if abs(direction) < 1e-12:
            if origin < low or origin > high:
                return None
        else:
            t1 = (low - origin) / direction
            t2 = (high - origin) / direction
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    return float(tmin) if tmin > 0.0 else 0.0


def _ray_walls(ox: float, oy: float, dx: float, dy: float,
               size: float, max_range: float):
    """Intersections with the four outer walls."""
    out = []
    candidates = ((WALL_MARGIN, 'v'), (size - WALL_MARGIN, 'v'),
                  (WALL_MARGIN, 'h'), (size - WALL_MARGIN, 'h'))
    for value, kind in candidates:
        if kind == 'v':
            if abs(dx) < 1e-12:
                continue
            t = (value - ox) / dx
            y_hit = oy + t * dy
            if 0.0 <= t <= max_range and WALL_MARGIN <= y_hit <= size - WALL_MARGIN:
                out.append(float(t))
        else:
            if abs(dy) < 1e-12:
                continue
            t = (value - oy) / dy
            x_hit = ox + t * dx
            if 0.0 <= t <= max_range and WALL_MARGIN <= x_hit <= size - WALL_MARGIN:
                out.append(float(t))
    return out


def random_world(rng: np.random.Generator,
                 min_boxes: int = 3,
                 max_boxes: int = 8,
                 robot_radius: float = 0.25,
                 corridor: bool = False) -> World:
    """Sample a solvable random world (boxes never fully block the arena)."""
    for _ in range(50):
        world = World()
        n = int(rng.integers(min_boxes, max_boxes + 1))
        for _ in range(n):
            w = float(rng.uniform(0.4, 1.6))
            h = float(rng.uniform(0.4, 1.6))
            x0 = float(rng.uniform(WALL_MARGIN + 0.4,
                                   WORLD_SIZE - WALL_MARGIN - 0.4 - w))
            y0 = float(rng.uniform(WALL_MARGIN + 0.4,
                                   WORLD_SIZE - WALL_MARGIN - 0.4 - h))
            world.boxes.append((x0, y0, x0 + w, y0 + h))
        if corridor:
            world.boxes.append((WORLD_SIZE / 2 - 0.15, WALL_MARGIN + 0.8,
                                WORLD_SIZE / 2 + 0.15, WORLD_SIZE - 2.6))
            world.boxes.append((WORLD_SIZE / 2 - 0.15 + 2.5,
                                2.6, WORLD_SIZE / 2 + 0.15 + 2.5,
                                WORLD_SIZE - WALL_MARGIN - 0.8))
        start = world.free_sample(robot_radius, rng)
        goal = world.free_sample(robot_radius, rng, away_from=start,
                                 min_dist=4.0)
        if world.segment_free(*start, *goal, robot_radius * 0.8):
            continue  # too easy: straight line is clear, retry sometimes
        return world
    return World()  # fallback: empty world
