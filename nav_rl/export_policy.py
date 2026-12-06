"""Export a trained policy to TorchScript / ONNX for the ROS 2 bridge.

Usage:
  python -m nav_rl.export_policy --run runs/ppo_diff --out exports/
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

    env = NavEnv(kinematics=config['kinematics'])
    obs, _ = env.reset(seed=0)
    module = PolicyModule(model).eval()
    example = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)

    os.makedirs(out_dir, exist_ok=True)
    name = f"{config['algo']}_{config['kinematics']}"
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
        'kinematics': config['kinematics'],
        'obs_dim': int(example.shape[-1]),
        'act_dim': int(model.action_space.shape[-1]),
        'torchscript': ts_path,
        'onnx': onnx_path or None,
        'action_scaling': ('diff', 0.55, 1.60) if config['kinematics'] == 'diff'
        else ('omni', 0.50, 0.35, 1.00),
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
