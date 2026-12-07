"""End-to-end offline SLAM-inspection demo (no ROS required).

Pipeline: synthetic occupancy map (frontier-worthy, unknown border)
  -> frontier clusters + goal selection (exploration core)
  -> zone segmentation (island fill + distance transform + watershed)
  -> per-zone viewpoints (safety margin + spacing + cap)
  -> mock detection accumulation (cross-view dedup core)
  -> markdown + JSON report under results/inspection_demo/

Usage:
  python -m nav_rl.inspection.demo [--out results/inspection_demo]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from nav_rl.inspection.frontiers_core import (
    ExplorerParams,
    Blacklist,
    clearance_map,
    cluster_frontiers,
    frontier_mask,
    select_goal,
    unknown_ratio,
)
from nav_rl.inspection.zones_core import (
    ZoneParams,
    segment,
    zones_to_json,
    zone_of_point,
)
from nav_rl.inspection.viewpoints import sample_viewpoints, spin_duration
from nav_rl.inspection.report_utils import write_report
from nav_rl.perception.dedup import AccumParams, DetectionAccumulator

RES = 0.05
ORIGIN = (-2.0, -3.0)


def synthetic_slam_map(seed: int = 0) -> np.ndarray:
    """A mapped facility: known rooms + unknown surroundings."""
    rng = np.random.default_rng(seed)
    grid = np.full((240, 240), -1, dtype=np.int16)  # 12 m x 12 m
    grid[20:220, 20:220] = 0
    grid[20:220, 120] = 100                      # dividing wall
    grid[100:140, 120] = 0                       # doorway
    for _ in range(6):                           # furniture islands
        r = int(rng.integers(40, 200))
        c = int(rng.integers(30, 200))
        grid[r:r + 8, c:c + 8] = 100
    return grid


def cells_to_world(cells, resolution: float, origin):
    origin = np.asarray(origin).reshape(1, 2)
    return origin + (np.asarray(cells)[:, :2] + 0.5) * resolution


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='results/inspection_demo')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    grid = synthetic_slam_map(args.seed)
    params = ExplorerParams()
    blacklist = Blacklist(params.blacklist_radius_m,
                          params.blacklist_ttl_s)

    # 1) exploration: frontier clusters and the selected first goal
    mask = frontier_mask(grid, params.free_threshold)
    clusters = cluster_frontiers(mask, params.min_frontier_size)
    clearance = clearance_map(grid, params.free_threshold, RES)
    centre_cell = (120, 60)
    centre_world = cells_to_world([centre_cell], RES, ORIGIN)[0]
    goal = select_goal(clusters, clearance, centre_world, ORIGIN, RES,
                       blacklist, 0.0, params)

    # 2) zone segmentation
    zones = segment(grid, RES, ORIGIN, ZoneParams())
    zone_payload = zones_to_json(zones)

    # 3) viewpoints per zone (robot starts at the west room centre)
    robot_xy = centre_world
    zone_plans = []
    for zone in zones:
        polygon = [(p[0], p[1]) for p in zone.polygon_xy]
        vps = sample_viewpoints(polygon, robot_xy, spacing_m=3.0,
                                safety_margin_m=0.5, max_viewpoints=4)
        zone_plans.append({
            'zone': zone.label,
            'area_m2': round(zone.area_m2, 1),
            'nav_point': [round(v, 2) for v in zone.nav_point_xy],
            'viewpoints': [[round(x, 2), round(y, 2)] for x, y in vps],
            'spin_s': round(spin_duration(0.4), 1),
        })

    # 4) mock detections through the real dedup core
    rng = np.random.default_rng(args.seed + 1)
    accum = DetectionAccumulator(AccumParams(dedup_radius_m=0.6,
                                             min_observations=2))
    labels = ['fire_extinguisher', 'exit_sign', 'toolcart']
    for zone in zone_plans:
        base = np.array([zone['nav_point'][0], zone['nav_point'][1], 0.8])
        for _ in range(4):
            xyz = base + rng.normal(0.0, 1.2, 3)
            xyz[2] = abs(xyz[2]) % 1.8
            accum.add(rng.choice(labels), round(rng.uniform(0.6, 0.95), 2),
                      tuple(xyz), 100.0 + rng.uniform(0, 60))
    detections = {'detections': accum.snapshot(min_observations=1)}

    # 5) report
    paths = write_report(args.out, zone_payload, detections, meta={
        'map': 'synthetic SLAM occupancy grid 12m x 12m @ 0.05m',
        'frontier_clusters': len(clusters),
        'first_goal': [round(v, 2) for v in goal.goal_xy] if goal else None,
        'unknown_ratio': round(unknown_ratio(grid), 3),
        'zones': len(zones),
        'spin_speed_rad_s': 0.4,
    })
    summary = {
        'unknown_ratio': round(unknown_ratio(grid), 3),
        'frontier_clusters': len(clusters),
        'zones': len(zone_plans),
        'viewpoints_total': sum(len(z['viewpoints'])
                                for z in zone_plans),
        'deduplicated_detections': len(detections['detections']),
        'report': paths,
    }
    with open(os.path.join(args.out, 'demo_summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
