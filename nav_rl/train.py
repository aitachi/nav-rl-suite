"""Unified SB3 training entry point.

Protocol used for the reported experiments:
  PPO : 600k steps, 8 parallel envs
  SAC : 250k steps, 1 env (sample-efficient off-policy)
  TD3 : 250k steps, 1 env

Usage:
  python -m nav_rl.train --algo ppo --kinematics diff --steps 600000 \
      --n-envs 8 --seed 1 --out runs/ppo_diff
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from nav_rl.envs.nav_env import NavEnv

ALGOS = ('ppo', 'sac', 'td3')


def make_env(kinematics: str, seed: int, rank: int, monitor_dir: str):
    def _init():
        env = NavEnv(kinematics=kinematics)
        env.reset(seed=seed + rank)
        return Monitor(env, os.path.join(monitor_dir, f'monitor_{rank}'))
    set_random_seed(seed + rank)
    return _init


def build_model(algo: str, env, seed: int, device: str):
    if algo == 'ppo':
        return PPO('MlpPolicy', env, seed=seed, device=device,
                   n_steps=2048, batch_size=256, n_epochs=10,
                   learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                   ent_coef=0.005, verbose=1)
    if algo == 'sac':
        return SAC('MlpPolicy', env, seed=seed, device=device,
                   learning_rate=3e-4, buffer_size=300_000, batch_size=256,
                   learning_starts=5_000, train_freq=1, tau=0.005,
                   gamma=0.99, verbose=1)
    if algo == 'td3':
        n_actions = env.action_space.shape[-1]
        return TD3('MlpPolicy', env, seed=seed, device=device,
                   learning_rate=3e-4, buffer_size=300_000, batch_size=256,
                   learning_starts=5_000, train_freq=1, tau=0.005,
                   gamma=0.99,
                   action_noise=NormalActionNoise(
                       np.zeros(n_actions), 0.1 * np.ones(n_actions)),
                   verbose=1)
    raise ValueError(f'unknown algo {algo}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--algo', required=True, choices=ALGOS)
    parser.add_argument('--kinematics', default='diff',
                        choices=['diff', 'omni'])
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--out', default=None)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--progress-bar', action='store_true',
                        help='rich/tqdm progress bar (needs sb3 extras)')
    args = parser.parse_args()

    # Tiny MLPs: many BLAS threads just thrash each other (measured ~10x
    # slowdown with the default thread count on 28-core hosts).
    torch.set_num_threads(int(os.environ.get('NAVRTL_TORCH_THREADS', '4')))

    default_steps = {'ppo': 600_000, 'sac': 250_000, 'td3': 250_000}
    steps = args.steps or default_steps[args.algo]
    out = args.out or f'runs/{args.algo}_{args.kinematics}'
    os.makedirs(out, exist_ok=True)

    if args.algo == 'ppo' and args.n_envs > 1:
        train_env = SubprocVecEnv([make_env(args.kinematics, args.seed, r, out)
                                   for r in range(args.n_envs)],
                                  start_method='forkserver')
    else:
        train_env = DummyVecEnv([make_env(args.kinematics, args.seed, 0, out)])

    eval_env = Monitor(NavEnv(kinematics=args.kinematics,
                              randomize_world=True),
                       os.path.join(out, 'eval_monitor'))
    eval_callback = EvalCallback(
        eval_env, best_model_save_path=out, log_path=out,
        eval_freq=max(steps // 60, 2048) if args.algo != 'ppo'
        else steps // (60 * args.n_envs),
        n_eval_episodes=20, deterministic=True)

    model = build_model(args.algo, train_env, args.seed, args.device)
    config = {'algo': args.algo, 'kinematics': args.kinematics,
              'steps': steps, 'seed': args.seed, 'n_envs': args.n_envs,
              'sb3': model.__class__.__name__,
              'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(os.path.join(out, 'config.json'), 'w') as fh:
        json.dump(config, fh, indent=2)

    t0 = time.time()
    model.learn(total_timesteps=steps, callback=eval_callback,
                progress_bar=bool(args.progress_bar))
    model.save(os.path.join(out, 'final_model'))
    config['wall_time_s'] = round(time.time() - t0, 1)
    config['fps'] = round(steps / config['wall_time_s'], 1)
    with open(os.path.join(out, 'config.json'), 'w') as fh:
        json.dump(config, fh, indent=2)
    print(f'done -> {out} ({config["wall_time_s"]}s, {config["fps"]} fps)')


if __name__ == '__main__':
    main()
