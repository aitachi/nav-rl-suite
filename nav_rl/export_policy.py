"""Export a trained policy to TorchScript / ONNX for deployment.

Works for both navigation runs (rl_nav_bridge ROS 2 node) and quadruped
locomotion runs (go2_loco_bridge / debug player): the exported metadata
records the action decoding (nav: velocity scaling; quad: joint offsets
q_ref = HOME + 0.25 * action, 50 Hz).

Usage:
  python -m nav_rl.export_policy --run runs/ppo_diff --out exports/
  python -m nav_rl.export_policy --run runs/sac_quad_vel --out exports/
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3

from nav_rl.envs.nav_env import NavEnv

ALGO_CLS = {'ppo': PPO, 'sac': SAC, 'td3': TD3}


def _make_env(config):
    if config.get('task') in ('vel', 'jump', 'roll'):
        from nav_rl.locomotion.quad_tasks import (
            QuadJumpEnv, QuadRollEnv, QuadVelEnv)
        return {'vel': QuadVelEnv, 'jump': QuadJumpEnv,
                'roll': QuadRollEnv}[config['task']]()
    return NavEnv(kinematics=config['kinematics'])


class PolicyModule(torch.nn.Module):
    """Wraps the SB3 policy as obs-in / raw-action-out for deployment."""

    def __init__(self, model) -> None:
        super().__init__()
        self.policy_net = model.policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.policy_net(obs, deterministic=True)
        if isinstance(out, tuple):  # on-policy nets return (a, v, logp)
            return out[0]
        return out


def export(run_dir: str, out_dir: str) -> dict:
    with open(os.path.join(run_dir, 'config.json')) as fh:
        config = json.load(fh)
    model_path = os.path.join(run_dir, 'best_model')
    if not os.path.exists(model_path + '.zip'):
        model_path = os.path.join(run_dir, 'final_model')
    model = ALGO_CLS[config['algo']].load(model_path)

    env = _make_env(config)
    obs, _ = env.reset(seed=0)
    module = PolicyModule(model).eval()
    example = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)

    os.makedirs(out_dir, exist_ok=True)
    task = config.get('task', 'nav')
    name = (f"{config['algo']}_{config['kinematics']}" if task == 'nav'
            else f"{config['algo']}_quad_{task}")
    ts_path = os.path.join(out_dir, f'{name}.ts')
    traced = torch.jit.trace(module, example)
    traced.save(ts_path)

    onnx_path = ''
    try:
        import onnx  # noqa: F401
        onnx_path = os.path.join(out_dir, f'{name}.onnx')
        torch.onnx.export(module, example, onnx_path,
                          input_names=['obs'], output_names=['action'],
                          opset_version=17)
    except ImportError:
        pass

    meta = {
        'source_run': os.path.basename(run_dir.rstrip('/')),
        'algo': config['algo'],
        'task': task,
        'kinematics': config.get('kinematics', ''),
        'obs_dim': int(example.shape[-1]),
        'act_dim': int(model.action_space.shape[-1]),
        'torchscript': ts_path,
        'onnx': onnx_path or None,
    }
    if task == 'nav':
        meta['action_scaling'] = (
            ('diff', 0.55, 1.60) if config['kinematics'] == 'diff'
            else ('omni', 0.50, 0.35, 1.00))
    else:
        meta['action_decoding'] = {
            'type': 'joint_position_offsets',
            'rate_hz': 50,
            'q_ref': 'home_joints + 0.25 * action',
            'home_joints': [0.0, 0.9, -1.8] * 4,
            'joint_order': [f'{leg}_{part}_joint'
                            for leg in ('FL', 'FR', 'RL', 'RR')
                            for part in ('hip', 'thigh', 'calf')],
            'note': 'apply with computed-torque PD (Kp 60 / Kd 2, MJCF '
                    'torque limits) or the platform low-level servo',
        }
    with open(os.path.join(out_dir, f'{name}_meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--out', default='exports')
    args = parser.parse_args()
    print(json.dumps(export(args.run, args.out), indent=2))


if __name__ == '__main__':
    main()
