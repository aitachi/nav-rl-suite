"""Inspection demo pipeline tests (ROS-free)."""
import json
import os

import numpy as np
import pytest

from nav_rl.inspection.demo import synthetic_slam_map
from nav_rl.inspection.frontiers_core import (
    ExplorerParams,
    clearance_map,
    cluster_frontiers,
    frontier_mask,
    select_goal,
)
from nav_rl.inspection.zones_core import ZoneParams, segment, zone_of_point
from nav_rl.inspection.viewpoints import sample_viewpoints

RES = 0.05
ORIGIN = (-2.0, -3.0)


def test_demo_map_has_frontiers_and_two_zones():
    grid = synthetic_slam_map(0)
    mask = frontier_mask(grid, 25)
    clusters = cluster_frontiers(mask, 8)
    assert len(clusters) >= 2
    zones = segment(grid, RES, ORIGIN, ZoneParams())
    assert len(zones) == 2
    # wall sits at world x = 4.0 (col 120); sample one room each side
    assert zone_of_point(zones, -1.0, 0.0) != zone_of_point(zones, 8.0, 0.0)


def test_frontier_goal_selection_uses_clearance():
    grid = synthetic_slam_map(1)
    params = ExplorerParams()
    clusters = cluster_frontiers(
        frontier_mask(grid, params.free_threshold),
        params.min_frontier_size)
    clearance = clearance_map(grid, params.free_threshold, RES)
    goal = select_goal(clusters, clearance, (0.0, 0.0), ORIGIN, RES,
                       __import__('nav_rl.inspection.frontiers_core',
                                  fromlist=['Blacklist']).Blacklist(),
                       0.0, params)
    assert goal is not None
    assert goal.goal_xy[0] > ORIGIN[0]
    assert goal.goal_xy[1] > ORIGIN[1]


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
