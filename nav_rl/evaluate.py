"""Held-out evaluation: fixed eval seeds, 100 episodes, metric summary.

Usage:
  python -m nav_rl.evaluate --run runs/ppo_diff [--episodes 100]
Writes <run>/eval_metrics.json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from stable_baselines3 import PPO, SAC, TD3

from nav_rl.envs.nav_env import NavEnv

ALGO_CLS = {'ppo': PPO, 'sac': SAC, 'td3': TD3}
EVAL_SEED_BASE = 10_000


def evaluate(run_dir: str, episodes: int = 100) -> dict:
    with open(os.path.join(run_dir, 'config.json')) as fh:
        config = json.load(fh)
    model_path = os.path.join(run_dir, 'best_model')
    if not os.path.exists(model_path + '.zip'):
        model_path = os.path.join(run_dir, 'final_model')
    algo = str(config.get('algo', run_dir.split('_')[0].split('/')[-1]))
    model = ALGO_CLS[algo].load(model_path)

    env = NavEnv(kinematics=config['kinematics'], randomize_world=True)
    successes, steps, eff, returns, collisions = [], [], [], [], 0
    for ep in range(episodes):
        obs, info = env.reset(seed=EVAL_SEED_BASE + ep)
        done, total = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(action)
            total += float(reward)
            done = term or trunc
        successes.append(bool(info['success']))
        steps.append(info['steps'])
        if info['success']:
            eff.append(info['path_efficiency'])
        returns.append(total)
        if not info['success'] and info['steps'] < env.max_steps:
            collisions += 1

    metrics = {
        'run': os.path.basename(run_dir.rstrip('/')),
        'algo': algo,
        'kinematics': config['kinematics'],
        'episodes': episodes,
        'eval_seed_base': EVAL_SEED_BASE,
        'success_rate': round(float(np.mean(successes)), 4),
        'collision_rate': round(collisions / episodes, 4),
        'timeout_rate': round(
            (episodes - sum(successes) - collisions) / episodes, 4),
        'avg_steps': round(float(np.mean(steps)), 1),
        'avg_return': round(float(np.mean(returns)), 2),
        'avg_path_efficiency': round(float(np.mean(eff)), 4),
    }
    with open(os.path.join(run_dir, 'eval_metrics.json'), 'w') as fh:
        json.dump(metrics, fh, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--runs', nargs='*', default=[],
                        help='evaluate several runs and print a table')
    args = parser.parse_args()

    targets = args.runs or [args.run]
    rows = []
    for run in targets:
        metrics = evaluate(run, args.episodes)
        rows.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False))
    if len(rows) > 1:
        print('\n=== summary ===')
        header = f"{'run':<18}{'success':>9}{'coll':>7}{'steps':>8}{'eff':>7}"
        print(header)
        for row in rows:
            print(f"{row['run']:<18}{row['success_rate']:>9.2%}"
                  f"{row['collision_rate']:>7.2%}{row['avg_steps']:>8.1f}"
                  f"{row['avg_path_efficiency']:>7.2f}")


if __name__ == '__main__':
    main()
