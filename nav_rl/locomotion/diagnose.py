"""Quadruped policy diagnostics: the debugging loop's instrument panel.

For a trained run this produces per-episode and aggregate diagnostics:
  upright rate / mean height / command tracking errors / action smoothness
  / joint-limit hits / termination cause breakdown -- the numbers you look
  at BEFORE touching a real robot.

Usage:
  python -m nav_rl.locomotion.diagnose --run runs/sac_quad_vel \
      [--episodes 10] [--json-out results/diagnose_sac_vel.json]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np
from stable_baselines3 import PPO, SAC, TD3

from nav_rl.locomotion.quad_tasks import QuadJumpEnv, QuadRollEnv, QuadVelEnv

ALGO_CLS = {'ppo': PPO, 'sac': SAC, 'td3': TD3}
EVAL_SEED_BASE = 40_000
JOINT_LOWER = np.array([-1.0472, -1.5708, -2.7227] * 4)
JOINT_UPPER = np.array([1.0472, 3.4907, -0.83776] * 4)
HOME = np.array([0.0, 0.9, -1.8] * 4)
ACTION_SCALE = 0.25


def diagnose_run(run_dir: str, episodes: int) -> dict:
    with open(os.path.join(run_dir, 'config.json')) as fh:
        config = json.load(fh)
    task = config['task']
    model_path = os.path.join(run_dir, 'best_model')
    if not os.path.exists(model_path + '.zip'):
        model_path = os.path.join(run_dir, 'final_model')
    model = ALGO_CLS[config['algo']].load(model_path)
    env = {'vel': QuadVelEnv, 'jump': QuadJumpEnv,
           'roll': QuadRollEnv}[task]()

    per_episode = []
    terminations = Counter()
    for ep in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        rows, term_cause = [], 'timeout'
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            q = HOME + ACTION_SCALE * action
            rows.append({
                'height': info.get('height', env.data.qpos[2]),
                'action_abs': float(np.mean(np.abs(action))),
                'action_delta': float(np.mean(np.abs(
                    env._last_action_delta))),
                'limit_hits': int(np.sum((q < JOINT_LOWER)
                                         | (q > JOINT_UPPER))),
            })
            if term:
                term_cause = ('fall' if rows[-1]['height'] < 0.16
                              else 'terminated')
        terminations[term_cause] += 1
        episode = {
            'ep': ep,
            'height_mean': round(float(np.mean(
                [r['height'] for r in rows])), 3),
            'height_min': round(float(np.min(
                [r['height'] for r in rows])), 3),
            'action_abs_mean': round(float(np.mean(
                [r['action_abs'] for r in rows])), 3),
            'action_delta_mean': round(float(np.mean(
                [r['action_delta'] for r in rows])), 4),
            'limit_hits_total': int(sum(r['limit_hits'] for r in rows)),
            'termination': term_cause,
        }
        if task == 'vel':
            episode.update({
                'lin_err': round(abs(info.get('vx', 0) - info['cmd'][0]), 3),
                'ang_err': round(abs(info.get('wz', 0) - info['cmd'][2]), 3),
            })
        elif task == 'jump':
            episode['apex_gain_cm'] = round(
                100 * (info.get('apex', 0.27) - 0.27), 1)
        elif task == 'roll':
            episode['roll_deg'] = round(abs(info.get('roll_deg', 0.0)), 1)
        per_episode.append(episode)

    summary = {
        'run': os.path.basename(run_dir.rstrip('/')),
        'algo': config['algo'], 'task': task, 'episodes': episodes,
        'upright_rate': round(sum(
            1 for e in per_episode if e['termination'] != 'fall')
            / episodes, 3),
        'height_mean': round(float(np.mean(
            [e['height_mean'] for e in per_episode])), 3),
        'action_smoothness': round(float(np.mean(
            [e['action_delta_mean'] for e in per_episode])), 4),
        'limit_hits_total': sum(e['limit_hits_total']
                                for e in per_episode),
        'terminations': dict(terminations),
        'per_episode': per_episode,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--json-out', default='')
    args = parser.parse_args()
    report = diagnose_run(args.run, args.episodes)
    compact = {k: v for k, v in report.items() if k != 'per_episode'}
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or '.', exist_ok=True)
        with open(args.json_out, 'w') as fh:
            json.dump(report, fh, indent=2)


if __name__ == '__main__':
    main()
