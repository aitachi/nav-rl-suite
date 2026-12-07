"""Hierarchical navigation experiment: A* global + RL local vs pure RL.

For each seeded episode the same NavEnv world is rasterised to a grid; the
hierarchical agent chains A* waypoints and feeds each waypoint to the trained
RL policy as its goal observation, while the pure-RL agent receives only the
final goal. Reports success / collision / timeout / path efficiency.

Usage (on a host holding trained runs):
  python -m nav_rl.planners.hierarchical_eval \
      --run runs/sac_diff --episodes 50 --out results/hierarchical.json
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List, Tuple

import numpy as np
from stable_baselines3 import PPO, SAC, TD3

from nav_rl.envs.nav_env import NavEnv
from nav_rl.planners.grid_planner import (
    grid_from_world,
    plan,
    waypoints_from_path,
)

ALGO_CLS = {'ppo': PPO, 'sac': SAC, 'td3': TD3}
EVAL_SEED_BASE = 30_000


def world_to_cell(world, xy: Tuple[float, float],
                  resolution: float) -> Tuple[int, int]:
    return int(xy[1] / resolution), int(xy[0] / resolution)


def run_episode(env: NavEnv, model, seed: int,
                hierarchical: bool) -> dict:
    obs, info = env.reset(seed=seed)
    start_xy = tuple(env.pos)
    goal_xy = tuple(env.goal)
    waypoints: List[Tuple[float, float]] = []
    if hierarchical:
        grid = grid_from_world(env.world, resolution=0.1)
        start_cell = world_to_cell(env.world, start_xy, 0.1)
        goal_cell = world_to_cell(env.world, goal_xy, 0.1)
        path = plan(grid, start_cell, goal_cell, algo='astar',
                    line_of_sight_pass=True)
        waypoints = waypoints_from_path(path, (0.0, 0.0), 0.1,
                                        spacing_cells=25) if path else []

    wp_idx = 0
    done = False
    while not done:
        if hierarchical and waypoints:
            current_wp = waypoints[wp_idx]
            if np.hypot(env.pos[0] - current_wp[0],
                        env.pos[1] - current_wp[1]) < 0.6 \
                    and wp_idx < len(waypoints) - 1:
                wp_idx += 1
            env.goal = np.array(waypoints[wp_idx])
        obs = env._observe(env.np_random)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
    env.goal = np.array(goal_xy)
    info = env._info(info['success'])
    info['planner'] = 'astar+rl' if hierarchical else 'pure-rl'
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--out', default='results/hierarchical.json')
    args = parser.parse_args()

    with open(os.path.join(args.run, 'config.json')) as fh:
        config = json.load(fh)
    model_path = os.path.join(args.run, 'best_model')
    if not os.path.exists(model_path + '.zip'):
        model_path = os.path.join(args.run, 'final_model')
    model = ALGO_CLS[config['algo']].load(model_path)
    env = NavEnv(kinematics=config['kinematics'])

    rows = []
    for mode in (False, True):
        successes = collisions = timeouts = 0
        steps, eff = [], []
        for ep in range(args.episodes):
            info = run_episode(env, model, EVAL_SEED_BASE + ep, mode)
            if info['success']:
                successes += 1
                eff.append(info['path_efficiency'])
            elif info['steps'] < env.max_steps:
                collisions += 1
            else:
                timeouts += 1
            steps.append(info['steps'])
        n = args.episodes
        rows.append({
            'planner': 'astar+rl' if mode else 'pure-rl',
            'success_rate': round(successes / n, 3),
            'collision_rate': round(collisions / n, 3),
            'timeout_rate': round(timeouts / n, 3),
            'avg_steps': round(float(np.mean(steps)), 1),
            'avg_path_efficiency_success': round(
                float(np.mean(eff)) if eff else 0.0, 3),
        })
    payload = {'run': os.path.basename(args.run.rstrip('/')),
               'algo': config['algo'],
               'kinematics': config['kinematics'],
               'episodes': args.episodes,
               'eval_seed_base': EVAL_SEED_BASE,
               'results': rows}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(payload, fh, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
