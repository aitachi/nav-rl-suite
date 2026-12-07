#!/usr/bin/env python3
"""Interactive MuJoCo debug player for a trained quadruped policy.

The single-step debugging entry of the locomotion loop:
  train -> evaluate -> [THIS] step/inspect -> diagnose -> export -> deploy

Controls (stdin commands, one per line, Enter to repeat the last):
  vx 0.5        set commanded forward speed  [-0.8, 1.0]
  vy 0.2        set commanded lateral speed  [-0.3, 0.3]
  wz 0.0        set commanded yaw rate       [-1.0, 1.0]
  cmd 0.5 0 0   set all three at once
  step 200      roll N policy steps and print telemetry
  run           run until episode end (max 8 s) with live telemetry every 50 steps
  quit

Telemetry: base height, command vs actual velocity, |action|, action
delta (smoothness), joint-limit hits, fall flag.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List

import numpy as np
from stable_baselines3 import PPO, SAC, TD3

from nav_rl.locomotion.quad_tasks import QuadVelEnv

ALGO_CLS = {'ppo': PPO, 'sac': SAC, 'td3': TD3}
HOME = np.array([0.0, 0.9, -1.8] * 4)
JOINT_LOWER = np.array([-1.0472, -1.5708, -2.7227] * 4)
JOINT_UPPER = np.array([1.0472, 3.4907, -0.83776] * 4)


def telemetry(env: QuadVelEnv, action: np.ndarray, step: int) -> str:
    pos, _, _ = env._base_state()
    body_lin, body_ang = env._body_velocities()
    q_ref = HOME + 0.25 * action
    hits = int(np.sum((q_ref < JOINT_LOWER) | (q_ref > JOINT_UPPER)))
    return (f"[{step:4d}] z={pos[2]:.3f} "
            f"cmd=({env._cmd[0]:+.2f},{env._cmd[1]:+.2f},{env._cmd[2]:+.2f}) "
            f"act=({body_lin[0]:+.2f},{body_lin[1]:+.2f},{body_ang[2]:+.2f}) "
            f"|a|={np.mean(np.abs(action)):.2f} "
            f"da={np.mean(np.abs(env._last_action_delta)):.3f} "
            f"limit_hits={hits}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True,
                        help='training run dir (e.g. runs/sac_quad_vel)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    import json
    with open(os.path.join(args.run, 'config.json')) as fh:
        config = json.load(fh)
    model_path = os.path.join(args.run, 'best_model')
    if not os.path.exists(model_path + '.zip'):
        model_path = os.path.join(args.run, 'final_model')
    model = ALGO_CLS[config['algo']].load(model_path)

    env = QuadVelEnv(domain_rand=False)
    obs, _ = env.reset(seed=args.seed)
    env._cmd = np.array([0.0, 0.0, 0.0])
    obs = env._observe()
    step = 0
    print(__doc__)
    print(f"loaded {config['algo']} from {args.run}\n")
    last = 'step 100'
    for line in sys.stdin:
        line = line.strip() or last
        last = line
        parts: List[str] = line.split()
        if not parts:
            continue
        cmd = parts[0]
        try:
            if cmd == 'quit':
                break
            if cmd == 'vx':
                env._cmd[0] = float(np.clip(float(parts[1]), -0.8, 1.0))
            elif cmd == 'vy':
                env._cmd[1] = float(np.clip(float(parts[1]), -0.3, 0.3))
            elif cmd == 'wz':
                env._cmd[2] = float(np.clip(float(parts[1]), -1.0, 1.0))
            elif cmd == 'cmd':
                env._cmd = np.clip(np.array([float(parts[1]),
                                             float(parts[2]),
                                             float(parts[3])]),
                                   [-0.8, -0.3, -1.0], [1.0, 0.3, 1.0])
            elif cmd == 'step':
                n = int(parts[1]) if len(parts) > 1 else 100
                for _ in range(n):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, r, term, trunc, info = env.step(action)
                    step += 1
                    if step % 25 == 0 or term or trunc:
                        print(telemetry(env, action, step))
                    if term:
                        print('  -> FELL (episode terminated)')
                        obs, _ = env.reset(seed=args.seed + step)
                        break
                    if trunc:
                        obs, _ = env.reset(seed=args.seed + step)
                        break
            elif cmd == 'run':
                while True:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, r, term, trunc, info = env.step(action)
                    step += 1
                    if step % 50 == 0:
                        print(telemetry(env, action, step))
                    if term or trunc:
                        print(telemetry(env, action, step))
                        print('  -> episode end'
                              + (' (FELL)' if term else ' (timeout)'))
                        obs, _ = env.reset(seed=args.seed + step)
                        break
            else:
                print(f'unknown command: {cmd}')
            if cmd in ('vx', 'vy', 'wz', 'cmd'):
                obs = env._observe()
                print(f'cmd set to ({env._cmd[0]:+.2f}, '
                      f'{env._cmd[1]:+.2f}, {env._cmd[2]:+.2f})')
        except (IndexError, ValueError) as exc:
            print(f'bad command: {exc}')


if __name__ == '__main__':
    main()
