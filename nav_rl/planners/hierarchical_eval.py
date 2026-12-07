"""Hierarchical navigation experiment: A* global + RL local vs pure RL.

Corrected success accounting (supersedes the withdrawn v1 numbers):
  * driving towards a waypoint temporarily swaps env.goal; reaching that
    waypoint does NOT count as success -- stepping continues;
  * final success == distance to the FINAL goal below goal_radius at the
    end of the episode (also reported as final_goal_dist for auditing);
  * collision == the env terminated away from its (current) goal.

Usage (on a host holding trained runs):
  python -m nav_rl.planners.hierarchical_eval \
      --run runs/ppo_diff --episodes 50 --out results/hierarchical.json
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional, Tuple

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
WAYPOINT_REACHED_M = 0.6


def world_to_cell(world, xy: Tuple[float, float],
                  resolution: float) -> Tuple[int, int]:
    return int(xy[1] / resolution), int(xy[0] / resolution)


def plan_waypoints(env: NavEnv) -> List[Tuple[float, float]]:
    grid = grid_from_world(env.world, resolution=0.1)
    start_cell = world_to_cell(env.world, tuple(env.pos), 0.1)
    goal_cell = world_to_cell(env.world, tuple(env.goal), 0.1)
    path = plan(grid, start_cell, goal_cell, algo='astar',
                line_of_sight_pass=True)
    if not path:
        return []
    wps = waypoints_from_path(path, (0.0, 0.0), 0.1, spacing_cells=25)
    wps[-1] = (float(env.goal[0]), float(env.goal[1]))  # exact final goal
    return wps


def run_episode(env: NavEnv, model, seed: int,
                hierarchical: bool) -> dict:
    obs, _ = env.reset(seed=seed)
    final_goal = np.array(env.goal, dtype=float)
    waypoints = plan_waypoints(env) if hierarchical else []

    wp_idx = 0
    steps = 0
    collided = False
    while True:
        if waypoints:
            wp = waypoints[wp_idx]
            if np.hypot(env.pos[0] - wp[0], env.pos[1] - wp[1]) \
                    < WAYPOINT_REACHED_M and wp_idx < len(waypoints) - 1:
                wp_idx += 1
            env.goal = np.array(waypoints[wp_idx], dtype=float)
            obs = env._observe(env.np_random)

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(action)
        steps += 1
        if term:
            dist_to_goal = float(np.hypot(env.goal[0] - env.pos[0],
                                          env.goal[1] - env.pos[1]))
            if dist_to_goal > env.goal_radius + 1e-9:
                collided = True
                break
            if not waypoints or wp_idx >= len(waypoints) - 1:
                break
            # reached an intermediate waypoint: keep the episode running
            wp_idx += 1
            env.goal = np.array(waypoints[wp_idx], dtype=float)
            obs = env._observe(env.np_random)
            continue
        if trunc:
            break
        if steps > env.max_steps * 4:  # hard guard for waypoint chaining
            break

    env.goal = final_goal
    final_dist = float(np.hypot(final_goal[0] - env.pos[0],
                                final_goal[1] - env.pos[1]))
    success = final_dist < env.goal_radius and not collided
    return {
        'success': success,
        'collided': collided,
        'steps': steps,
        'final_goal_dist': final_dist,
        'path_efficiency': info.get('path_efficiency', 0.0),
        'planner': 'astar+rl' if hierarchical else 'pure-rl',
    }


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
            elif info['collided']:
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
               'accounting': 'final-goal only (v2, supersedes v1)',
               'results': rows}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(payload, fh, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
