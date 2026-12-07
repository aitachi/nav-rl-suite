"""Held-out evaluation for locomotion skills (Go2 / MuJoCo).

Usage:
  python -m nav_rl.locomotion.evaluate_quad --run runs/ppo_quad_vel \
      [--episodes 20]
Writes <run>/eval_metrics.json with task-specific metrics:
  vel  : command tracking errors (m/s, rad/s), upright rate, mean height
  jump : mean/max apex gain over home height (cm)
  roll : mean/max |rotation| (deg), share of episodes >= 300 deg
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np
from stable_baselines3 import PPO, SAC, TD3

from nav_rl.locomotion.quad_base import HOME_BASE_Z
from nav_rl.locomotion.quad_tasks import (
    QuadJumpEnv,
    QuadRollEnv,
    QuadVelEnv,
)

ALGO_CLS = {'ppo': PPO, 'sac': SAC, 'td3': TD3}
EVAL_SEED_BASE = 20_000


def make_env(task: str, backend: str = 'cpu'):
    clock = backend == 'mjx-gpu' and task == 'vel'
    return {'vel': lambda: QuadVelEnv(with_clock=clock),
            'jump': QuadJumpEnv, 'roll': QuadRollEnv}[task]()


def evaluate_run(run_dir: str, episodes: int) -> Dict:
    with open(os.path.join(run_dir, 'config.json')) as fh:
        config = json.load(fh)
    task = config['task']
    model_path = os.path.join(run_dir, 'best_model')
    if not os.path.exists(model_path + '.zip'):
        model_path = os.path.join(run_dir, 'final_model')
    model = ALGO_CLS[config['algo']].load(model_path)

    env = make_env(task, config.get('backend', 'cpu'))
    metrics: List[Dict] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        done = False
        rows = []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            rows.append(info)
        metrics.append(_episode_summary(task, rows))
    return _aggregate(config, run_dir, episodes, metrics)


def _episode_summary(task: str, rows) -> Dict:
    if task == 'vel':
        return {
            'lin_err': float(np.mean([abs(r.get('vx', 0) - r['cmd'][0])
                                      for r in rows if 'cmd' in r])),
            'ang_err': float(np.mean([abs(r.get('wz', 0) - r['cmd'][2])
                                      for r in rows if 'cmd' in r])),
            'height': float(np.mean([r.get('height', 0) for r in rows])),
            'upright': float(rows[-1].get('height', 0) > 0.2),
        }
    if task == 'jump':
        apexes = [r.get('apex', HOME_BASE_Z) for r in rows]
        return {'apex_gain_m': max(0.0, max(apexes) - HOME_BASE_Z),
                'final_height': rows[-1].get('apex', HOME_BASE_Z)}
    if task == 'roll':
        return {'roll_deg': abs(rows[-1].get('roll_deg', 0.0))}
    raise ValueError(task)


def _aggregate(config, run_dir, episodes, metrics) -> Dict:
    task = config['task']
    out = {'run': os.path.basename(run_dir.rstrip('/')),
           'algo': config['algo'], 'task': task, 'episodes': episodes,
           'eval_seed_base': EVAL_SEED_BASE}
    if task == 'vel':
        out.update({
            'lin_err_mean': round(float(np.mean(
                [m['lin_err'] for m in metrics])), 4),
            'ang_err_mean': round(float(np.mean(
                [m['ang_err'] for m in metrics])), 4),
            'height_mean': round(float(np.mean(
                [m['height'] for m in metrics])), 3),
            'upright_rate': round(float(np.mean(
                [m['upright'] for m in metrics])), 3),
        })
    elif task == 'jump':
        out.update({
            'apex_gain_mean_cm': round(100 * float(np.mean(
                [m['apex_gain_m'] for m in metrics])), 1),
            'apex_gain_max_cm': round(100 * float(np.max(
                [m['apex_gain_m'] for m in metrics])), 1),
        })
    elif task == 'roll':
        out.update({
            'roll_mean_deg': round(float(np.mean(
                [m['roll_deg'] for m in metrics])), 1),
            'roll_max_deg': round(float(np.max(
                [m['roll_deg'] for m in metrics])), 1),
            'roll_300deg_rate': round(float(np.mean(
                [m['roll_deg'] >= 300 for m in metrics])), 3),
        })
    with open(os.path.join(run_dir, 'eval_metrics.json'), 'w') as fh:
        json.dump(out, fh, indent=2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--runs', nargs='*', default=[])
    parser.add_argument('--episodes', type=int, default=20)
    args = parser.parse_args()
    for run in (args.runs or [args.run]):
        print(json.dumps(evaluate_run(run, args.episodes),
                         ensure_ascii=False))


if __name__ == '__main__':
    main()
