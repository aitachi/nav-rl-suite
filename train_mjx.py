"""GPU PPO training for the Go2 velocity task (MuJoCo MJX batched env).

One batched env step advances ALL parallel environments on the GPU in a
single jitted call; SB3 sees it as a (large) VecEnv. Policies transfer
zero-drift to the CPU MuJoCo env (same obs/PD/reward definition).

Usage:
  python -m train_mjx --num-envs 1024 --steps 50000000 \
      --out runs/ppo_mjx_vel
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

import jax
import jax.numpy as jp
from gymnasium import spaces

from nav_rl.locomotion.quad_mjx import make_batch_env


class MJXVecEnv(VecEnv):

    def __init__(self, num_envs: int, seed: int = 1):
        (self._mjx_model, self._reset, self._step, self._auto_reset,
         self._observe, _) = make_batch_env(num_envs, seed)
        self.num_envs = num_envs
        probe = self._reset(jax.random.PRNGKey(0))
        obs_dim = int(probe[1].shape[-1])
        obs_space = spaces.Box(-10.0, 10.0, (obs_dim,), np.float32)
        act_space = spaces.Box(-1.0, 1.0, (12,), np.float32)
        super().__init__(num_envs, obs_space, act_space)
        self.state = None
        self._pending = None
        self._reset_jit = jax.jit(self._reset)
        self._step_jit = jax.jit(self._step)
        self._auto_reset_jit = jax.jit(self._auto_reset)

    def reset(self):
        self.state, obs = self._reset_jit(
            jax.random.PRNGKey(1234))
        jax.block_until_ready(obs)
        return np.asarray(obs, dtype=np.float32)

    def step_async(self, actions):
        self._pending = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        state, obs, rew, done, info = self._step_jit(
            self.state, jp.asarray(self._pending))
        jax.block_until_ready(done)
        terminal = np.asarray(obs, dtype=np.float32).copy()
        self.state, obs = self._auto_reset_jit(state, done)
        obs_np = np.asarray(obs, dtype=np.float32)
        rew_np = np.asarray(rew, dtype=np.float32)
        done_np = np.asarray(done, dtype=bool)
        infos = []
        for i in range(self.num_envs):
            if done_np[i]:
                infos.append({'terminal_observation': terminal[i]})
            else:
                infos.append({})
        return obs_np, rew_np, done_np, infos

    def close(self):
        pass

    def env_is_wrapped(self, class_type, indices=None):
        return [False] * self.num_envs

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * self.num_envs

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-envs', type=int, default=1024)
    parser.add_argument('--steps', type=int, default=50_000_000)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--out', default='runs/ppo_mjx_vel')
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()

    os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.85')
    import torch
    torch.set_num_threads(4)

    env = MJXVecEnv(args.num_envs, args.seed)
    rollout = args.num_envs * 32
    model = PPO('MlpPolicy', env, seed=args.seed, device='cpu',
                n_steps=32, batch_size=min(4096, rollout),
                n_epochs=4, learning_rate=args.lr, gamma=0.99,
                gae_lambda=0.95, ent_coef=0.001, max_grad_norm=0.5,
                target_kl=0.05, verbose=1)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'config.json'), 'w') as fh:
        json.dump({'algo': 'ppo', 'task': 'vel', 'kinematics': '',
                   'steps': args.steps, 'seed': args.seed,
                   'n_envs': args.num_envs, 'backend': 'mjx-gpu',
                   'started': time.strftime('%Y-%m-%d %H:%M:%S')},
                  fh, indent=2)

    t0 = time.time()
    model.learn(total_timesteps=args.steps, progress_bar=False)
    model.save(os.path.join(args.out, 'final_model'))
    wall = time.time() - t0
    with open(os.path.join(args.out, 'config.json')) as fh:
        config = json.load(fh)
    config['wall_time_s'] = round(wall, 1)
    config['fps'] = round(args.steps / wall, 1)
    with open(os.path.join(args.out, 'config.json'), 'w') as fh:
        json.dump(config, fh, indent=2)
    print(f'done -> {args.out} ({wall:.0f}s, {config["fps"]} fps)')


if __name__ == '__main__':
    main()
