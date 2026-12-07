"""Grid planner unit tests."""
import numpy as np
import pytest

from nav_rl.planners.grid_planner import (
    path_length_world,
    plan,
    waypoints_from_path,
)


def random_grid(rng, size=64, density=0.25):
    grid = np.zeros((size, size), dtype=np.int8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 100
    mask = rng.random((size - 2, size - 2)) < density
    grid[1:-1, 1:-1][mask] = 100
    return grid


def free_cells(grid):
    return [tuple(p) for p in zip(*np.nonzero(grid <= 25))]


def _connected_pair(grid, rng, tries=30):
    cells = free_cells(grid)
    for _ in range(tries):
        start = cells[int(rng.integers(0, len(cells)))]
        goal = cells[int(rng.integers(0, len(cells)))]
        if plan(grid, start, goal, 'astar') is not None:
            return start, goal
    raise AssertionError('no connected pair found')


def test_astar_reaches_goal_and_is_valid():
    rng = np.random.default_rng(0)
    grid = random_grid(rng)
    start, goal = _connected_pair(grid, rng)
    path = plan(grid, start, goal, 'astar')
    assert path is not None and path[0] == start and path[-1] == goal
    for (r, c) in path:
        assert grid[r, c] <= 25
    for (r0, c0), (r1, c1) in zip(path, path[1:]):
        assert abs(r0 - r1) <= 1 and abs(c0 - c1) <= 1


def test_astar_matches_dijkstra_cost():
    rng = np.random.default_rng(1)
    for _ in range(5):
        grid = random_grid(rng, density=0.15)
        start, goal = _connected_pair(grid, rng)
        pa = plan(grid, start, goal, 'astar')
        pd = plan(grid, start, goal, 'dijkstra')
        assert abs(path_length_world(pa, 0.1)
                   - path_length_world(pd, 0.1)) < 1e-6


def test_theta_star_not_longer_than_astar():
    rng = np.random.default_rng(2)
    grid = random_grid(rng, density=0.12)
    start, goal = _connected_pair(grid, rng)
    pa = plan(grid, start, goal, 'astar', line_of_sight_pass=False)
    pt = plan(grid, start, goal, 'astar', line_of_sight_pass=True)
    assert path_length_world(pt, 1.0) <= path_length_world(pa, 1.0) + 1e-9
    assert pt[0] == start and pt[-1] == goal


def test_unreachable_returns_none():
    grid = np.zeros((20, 20), dtype=np.int8)
    grid[:, 10] = 100  # full wall
    assert plan(grid, (5, 5), (5, 15), 'astar') is None
    assert plan(grid, (5, 5), (5, 10), 'astar') is None  # goal on wall
    assert plan(grid, (5, 5), (5, 99), 'astar') is None  # out of bounds


def test_waypoints_in_map_frame():
    path = [(0, 0), (0, 5), (0, 10)]
    wps = waypoints_from_path(path, (1.0, 2.0), 0.5, spacing_cells=5)
    assert wps[0] == pytest.approx((1.25, 2.25))
    assert wps[-1] == pytest.approx((6.25, 2.25))


def test_no_corner_cutting_through_diagonal_squeeze():
    """Two obstacles touching diagonally must not be squeezed through."""
    grid = np.zeros((7, 7), dtype=np.int8)
    grid[2, 2] = 100
    grid[3, 3] = 100
    path = plan(grid, (3, 1), (3, 5), 'astar', line_of_sight_pass=True)
    assert path is not None
    for (r0, c0), (r1, c1) in zip(path, path[1:]):
        if abs(r0 - r1) == 1 and abs(c0 - c1) == 1:
            flank_a = grid[r0, c1] <= 25
            flank_b = grid[r1, c0] <= 25
            assert flank_a or flank_b, \
                f'diagonal squeeze at {(r0, c0)}->{(r1, c1)}'


def test_shortcut_cannot_cross_diagonal_corner():
    grid = np.zeros((9, 9), dtype=np.int8)
    grid[4, 4] = 100
    grid[5, 5] = 100
    from nav_rl.planners.grid_planner import _los_free, _occupied
    blocked = _occupied(grid)
    # Straight through the diagonal pair (3,3)->(6,6) must be rejected.
    assert not _los_free(grid, blocked, (3, 3), (6, 6))
    # A clear line away from obstacles stays passable.
    assert _los_free(grid, blocked, (0, 0), (3, 0))


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
