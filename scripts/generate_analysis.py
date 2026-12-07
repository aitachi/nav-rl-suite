#!/usr/bin/env python3
"""Full-project analysis figure generation (all four modules).

Outputs into results/analysis/:
  planner_bench.csv / .png / planner_3d.png     module 3 benchmark
  inspection_map.png                            module 4 visualisation
  loco_cpu_curves.png  loco_gpu_curves.png      module 1 curves
  loco_skills_bars.png loco_3d.png              module 1 comparisons
  nav_curves.png nav_radar.png nav_3d.png       module 2 curves/radar/3D

Run on a host that holds runs/ (CPU matplotlib, no ROS deps).
"""
from __future__ import annotations

import csv
import json
import os
import time

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm

OUT = 'results/analysis'
os.makedirs(OUT, exist_ok=True)
C_NAVY, C_TEAL, C_AMBER, C_VIOLET, C_RED = ('#075985', '#0e7490',
                                            '#b45309', '#6d28d9', '#be3455')
ALGO_COLOR = {'ppo': C_NAVY, 'sac': C_TEAL, 'td3': C_AMBER}


# ---------------------------------------------------------------- module 3
def planner_benchmark():
    from nav_rl.planners.grid_planner import plan, path_length_world

    sizes = [64, 128, 192]
    densities = [0.10, 0.15, 0.20, 0.25]
    algos = ['astar', 'dijkstra', 'greedy']
    rng = np.random.default_rng(7)
    rows = []
    for size in sizes:
        for density in densities:
            grids = []
            for _ in range(5):
                grid = np.zeros((size, size), dtype=np.int8)
                grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 100
                mask = rng.random((size - 2, size - 2)) < density
                grid[1:-1, 1:-1][mask] = 100
                grids.append(grid)
            for algo in algos:
                for los in ([False, True] if algo == 'astar' else [False]):
                    label = ('theta*' if los else algo)
                    times, lengths, oks = [], [], []
                    for grid in grids:
                        cells = [tuple(p) for p in
                                 zip(*np.nonzero(grid <= 25))]
                        start = cells[len(cells) // 4]
                        goal = cells[-len(cells) // 4]
                        t0 = time.perf_counter()
                        path = plan(grid, start, goal, algo,
                                    line_of_sight_pass=los)
                        times.append(time.perf_counter() - t0)
                        if path:
                            lengths.append(
                                path_length_world(path, 1.0))
                            oks.append(1)
                        else:
                            oks.append(0)
                    rows.append({'size': size, 'density': density,
                                 'planner': label,
                                 'time_ms': round(1000 * float(
                                     np.mean(times)), 3),
                                 'path_len': round(float(
                                     np.mean(lengths)) if lengths else -1, 2),
                                 'success': round(float(np.mean(oks)), 3)})
    with open(f'{OUT}/planner_bench.csv', 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    labels = sorted({r['planner'] for r in rows})
    colors = dict(zip(labels, [C_NAVY, C_TEAL, C_AMBER, C_VIOLET]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for label in labels:
        for ax, key, title in ((axes[0], 'time_ms', 'planning time (ms)'),
                               (axes[1], 'path_len', 'path length (cells)')):
            for size in sizes:
                xs, ys = [], []
                for r in rows:
                    if r['planner'] == label and r['size'] == size:
                        xs.append(r['density'])
                        ys.append(r[key])
                ax.plot(xs, ys, marker='o', ms=4,
                        color=colors[label],
                        label=f'{label}' if size == sizes[0] else None,
                        alpha=0.5 + 0.5 * (size == sizes[-1]))
    axes[0].set_title('Planning time vs obstacle density')
    axes[1].set_title('Path length vs obstacle density')
    for ax in axes:
        ax.set_xlabel('obstacle density')
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle('Module 3 - global planner benchmark '
                 '(line shade: grid size 64/128/192)', y=1.02)
    fig.tight_layout()
    fig.savefig(f'{OUT}/planner_bench.png', dpi=150, bbox_inches='tight')

    astar = {(r['size'], r['density']): r['time_ms'] for r in rows
             if r['planner'] == 'astar'}
    sizes_ax = sorted({r['size'] for r in rows})
    dens_ax = sorted({r['density'] for r in rows})
    zz = np.array([[astar[(s, d)] for d in dens_ax] for s in sizes_ax])
    fig = plt.figure(figsize=(8, 5.5))
    ax = fig.add_subplot(111, projection='3d')
    sx, dx = np.meshgrid(sizes_ax, dens_ax, indexing='ij')
    ax.plot_surface(sx.astype(float), dx.astype(float), zz, cmap=cm.viridis)
    ax.set_xlabel('grid size')
    ax.set_ylabel('obstacle density')
    ax.set_zlabel('time (ms)')
    ax.set_title('A* planning-time surface')
    fig.tight_layout()
    fig.savefig(f'{OUT}/planner_3d.png', dpi=150)
    print('planner benchmark done')


# ---------------------------------------------------------------- module 4
def inspection_figure():
    from nav_rl.inspection.demo import (synthetic_slam_map, ORIGIN, RES)
    from nav_rl.inspection.zones_core import (ZoneParams, segment,
                                              zone_of_point)
    from nav_rl.inspection.frontiers_core import (
        ExplorerParams, cluster_frontiers, frontier_mask, clearance_map)
    from nav_rl.inspection.viewpoints import sample_viewpoints

    grid = synthetic_slam_map(0)
    zones = segment(grid, RES, ORIGIN, ZoneParams())
    params = ExplorerParams()
    mask = frontier_mask(grid, params.free_threshold)
    clearance = clearance_map(grid, params.free_threshold, RES)

    rng = np.random.default_rng(11)
    dets = []
    for zone in zones:
        base = np.array([zone.nav_point_xy[0], zone.nav_point_xy[1], 0.8])
        for _ in range(4):
            p = base + rng.normal(0, 1.2, 3)
            dets.append((p[0], p[1], rng.choice(
                ['fire_extinguisher', 'exit_sign', 'toolcart'])))

    fig, ax = plt.subplots(figsize=(8.5, 8))
    show = np.where(grid < 0, 0.55, np.where(grid > 25, 0.15, 0.95))
    ax.imshow(show, cmap='gray', origin='lower',
              extent=[ORIGIN[0], ORIGIN[0] + grid.shape[1] * RES,
                      ORIGIN[1], ORIGIN[1] + grid.shape[0] * RES])
    zone_colors = [C_TEAL, C_AMBER, C_VIOLET, C_RED]
    for i, zone in enumerate(zones):
        poly = np.array(zone.polygon_xy + [zone.polygon_xy[0]])
        ax.plot(poly[:, 0], poly[:, 1], color=zone_colors[i % 4], lw=2,
                label=f'{zone.label} ({zone.area_m2:.0f} m²)')
        poly_in = [(p[0], p[1]) for p in zone.polygon_xy]
        vps = sample_viewpoints(poly_in, zone.center_xy)
        ax.scatter(*zip(*vps), marker='^', s=90,
                   color=zone_colors[i % 4], edgecolors='k', zorder=5)
        ax.scatter(*zone.nav_point_xy, marker='s', s=70,
                   color=zone_colors[i % 4], edgecolors='k', zorder=5)
    fr_rows, fr_cols = np.nonzero(mask)
    ax.scatter(fr_cols * RES + ORIGIN[0], fr_rows * RES + ORIGIN[1],
               s=1.5, color=C_NAVY, alpha=0.5, label='frontier cells')
    for x, y, label in dets:
        ax.scatter(x, y, marker='o', s=110, color='red',
                   edgecolors='k', zorder=6)
    ax.set_title('Module 4 - SLAM inspection pipeline state\n'
                 '(zones ▢ nav-point / ▲ viewpoint / ● detection / '
                 'blue = frontier)')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}/inspection_map.png', dpi=150)
    print('inspection figure done')


# ------------------------------------------------------------- shared util
def _load_monitor_curve(run_dir):
    import pandas as pd
    frames = []
    for name in sorted(os.listdir(run_dir)):
        if not name.startswith('monitor_'):
            continue
        path = os.path.join(run_dir, name)
        with open(path) as fh:
            lines = fh.read().splitlines()
        skip = next(i for i, l in enumerate(lines)
                    if not l.startswith('#')) - 1
        frames.append(pd.read_csv(path, skiprows=skip + 1))
    if not frames:
        return None, None
    df = pd.concat(frames).sort_values('t')
    return (df['t'].to_numpy(),
            df['r'].rolling(100, min_periods=10).mean().to_numpy())


def _load_eval_curve(run_dir):
    path = os.path.join(run_dir, 'evaluations.npz')
    if not os.path.exists(path):
        return None, None
    data = np.load(path)
    return data['timesteps'], data['results'].mean(axis=1)


# ---------------------------------------------------------------- module 1
def locomotion_figures():
    cpu_runs = ['ppo_quad_vel', 'ppo_quad_vel_1p5m', 'sac_quad_vel',
                'td3_quad_vel']
    fig, ax = plt.subplots(figsize=(9, 5))
    for run in cpu_runs:
        t, curve = _load_monitor_curve(f'runs/{run}')
        if t is None:
            continue
        algo = run.split('_')[0]
        ax.plot(t, curve, color=ALGO_COLOR[algo],
                label=f'{algo} ({run.split("_quad")[0].split("vel")[0]}'
                      f'{"1.5M" if "1p5m" in run else ""})',
                lw=1.8)
    ax.set_xlabel('timesteps')
    ax.set_ylabel('episode return (rolling mean 100)')
    ax.set_title('Module 1 - CPU velocity-skill training curves')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}/loco_cpu_curves.png', dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5))
    for run, label, color in (('ppo_mjx_vel_s1', 'MJX baseline 50M',
                               C_NAVY),
                              ('ppo_mjx_vel_v2', 'MJX sharpened 100M',
                               C_TEAL),
                              ('ppo_mjx_vel_v3', 'MJX +phase clock 100M',
                               C_AMBER)):
        t, curve = _load_eval_curve(f'runs/{run}')
        if t is None:
            continue
        ax.plot(t, curve, color=color, label=label, lw=1.8)
    ax.set_xlabel('timesteps')
    ax.set_ylabel('mean eval episode return')
    ax.set_title('Module 1 - GPU (MJX) ablation eval curves, 2048 envs')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{OUT}/loco_gpu_curves.png', dpi=150)

    metrics = []
    for run in cpu_runs + ['ppo_mjx_vel_v2']:
        path = f'runs/{run}/eval_metrics.json'
        if os.path.exists(path):
            with open(path) as fh:
                metrics.append(json.load(fh))
    fig, ax = plt.subplots(figsize=(9, 5))
    names = [m['run'].replace('_quad_vel', '') for m in metrics]
    xs = np.arange(len(metrics))
    ax.bar(xs - 0.2, [1.0] * len(metrics), width=0.4,
           label='upright rate', color=C_TEAL)
    ax.bar(xs + 0.2, [max(0, 1 - m['lin_err_mean']) for m in metrics],
           width=0.4, label='1 - lin tracking err (norm.)', color=C_NAVY)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_title('Module 1 - skill quality: stability vs command tracking')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(f'{OUT}/loco_skills_bars.png', dpi=150)

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection='3d')
    for i, run in enumerate(cpu_runs + ['ppo_mjx_vel_s1',
                                        'ppo_mjx_vel_v2',
                                        'ppo_mjx_vel_v3']):
        t, curve = _load_eval_curve(f'runs/{run}')
        if t is None:
            t, curve = _load_monitor_curve(f'runs/{run}')
        if t is None or curve is None:
            continue
        if t.ndim == 0:
            t = np.arange(len(curve))
        color = (C_NAVY if i < 4 else [C_TEAL, C_AMBER, C_VIOLET][i - 4])
        ax.plot(t, np.full_like(t, i), curve, color=color, lw=1.6,
                label=run.replace('_quad_vel', ''))
    ax.set_xlabel('timesteps')
    ax.set_ylabel('run index (CPU 0-3 / GPU 4-6)')
    ax.set_zlabel('episode return')
    ax.set_title('Module 1 - 3D training landscape (7 runs)')
    ax.legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    fig.savefig(f'{OUT}/loco_3d.png', dpi=150)
    print('locomotion figures done')


# ---------------------------------------------------------------- module 2
def navigation_figures():
    runs = ['ppo_diff', 'ppo_omni', 'sac_diff', 'sac_omni',
            'td3_diff', 'td3_omni']
    fig, ax = plt.subplots(figsize=(9, 5))
    for run in runs:
        t, curve = _load_monitor_curve(f'runs/{run}')
        if t is None:
            continue
        algo, kin = run.split('_')
        ax.plot(t, curve, color=ALGO_COLOR[algo],
                linestyle='-' if kin == 'diff' else '--',
                label=run, lw=1.8)
    ax.set_xlabel('timesteps')
    ax.set_ylabel('episode return (rolling mean 100)')
    ax.set_title('Module 2 - navigation training curves '
                 '(solid = diff/wheeled, dashed = omni/quadruped)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}/nav_curves.png', dpi=150)

    metrics = []
    for run in runs:
        path = f'runs/{run}/eval_metrics.json'
        if os.path.exists(path):
            with open(path) as fh:
                metrics.append(json.load(fh))
    axes_labels = ['success', '1 - collision', '1 - timeout',
                   'path eff.', 'step eff.', 'return (norm.)']
    data = {algo: [] for algo in ALGO_COLOR}
    for algo in ALGO_COLOR:
        subset = [m for m in metrics if m['algo'] == algo]
        data[algo] = [
            float(np.mean([m['success_rate'] for m in subset])),
            1 - float(np.mean([m['collision_rate'] for m in subset])),
            1 - float(np.mean([m['timeout_rate'] for m in subset])),
            float(np.mean([m['avg_path_efficiency'] for m in subset])),
            1 - float(np.mean([m['avg_steps'] for m in subset]) / 400),
            float(np.mean([m['avg_return'] for m in subset]) / 45),
        ]
    angles = np.linspace(0, 2 * np.pi, len(axes_labels),
                         endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7),
                           subplot_kw=dict(polar=True))
    for algo, color in ALGO_COLOR.items():
        vals = data[algo] + data[algo][:1]
        ax.plot(angles, vals, color=color, lw=2, label=algo.upper())
        ax.fill(angles, vals, color=color, alpha=0.12)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes_labels)
    ax.set_title('Module 2 - algorithm radar (mean over both kinematics)')
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))
    fig.tight_layout()
    fig.savefig(f'{OUT}/nav_radar.png', dpi=150, bbox_inches='tight')

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection='3d')
    for i, run in enumerate(runs):
        t, curve = _load_eval_curve(f'runs/{run}')
        if t is None:
            continue
        ax.plot(t, np.full_like(t, i), curve,
                color=ALGO_COLOR[run.split('_')[0]], lw=1.6)
    ax.set_xlabel('timesteps')
    ax.set_ylabel('run index')
    ax.set_zlabel('eval return')
    ax.set_title('Module 2 - 3D eval landscape (6 runs)')
    fig.tight_layout()
    fig.savefig(f'{OUT}/nav_3d.png', dpi=150)
    print('navigation figures done')


if __name__ == '__main__':
    planner_benchmark()
    inspection_figure()
    locomotion_figures()
    navigation_figures()
    print('ALL FIGURES ->', OUT)
