"""Aggregate learning curves and cross-run comparison charts.

Usage:
  python -m nav_rl.plots --runs runs/ppo_diff runs/sac_diff ... \
      --out results/
Produces learning_curves.png, success_bars.png, summary.md.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def load_curve(run_dir: str):
    """Rolling episode reward from the SB3 Monitor logs."""
    import pandas as pd
    frames = []
    for name in sorted(os.listdir(run_dir)):
        if not name.startswith('monitor_'):
            continue
        path = os.path.join(run_dir, name)
        with open(path) as fh:
            lines = fh.read().splitlines()
        skip = next(i for i, l in enumerate(lines)
                    if not l.startswith('#')) - 1
        df = pd.read_csv(path, skiprows=skip + 1)
        frames.append(df)
    if not frames:
        return None, None
    df = pd.concat(frames).sort_values('t')
    reward = df['r'].rolling(100, min_periods=10).mean()
    return df['t'].to_numpy(), reward.to_numpy()


def main() -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--out', default='results')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    metrics_rows = []
    for run in args.runs:
        label = os.path.basename(run.rstrip('/'))
        t, curve = load_curve(run)
        if t is not None:
            ax.plot(t, curve, label=label, lw=1.8)
        metrics_path = os.path.join(run, 'eval_metrics.json')
        if os.path.exists(metrics_path):
            with open(metrics_path) as fh:
                metrics_rows.append(json.load(fh))
    ax.set_xlabel('timesteps')
    ax.set_ylabel('episode reward (rolling mean 100)')
    ax.set_title('nav-rl-suite learning curves')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'learning_curves.png'), dpi=150)

    if metrics_rows:
        fig2, axes = plt.subplots(1, 3, figsize=(13, 4))
        labels = [m['run'] for m in metrics_rows]
        for ax_i, key, title in zip(
                axes, ('success_rate', 'collision_rate', 'avg_steps'),
                ('success rate', 'collision rate', 'avg steps')):
            values = [m[key] for m in metrics_rows]
            ax_i.bar(labels, values, color='#0e7490')
            ax_i.set_title(title)
            ax_i.tick_params(axis='x', rotation=45)
            if key in ('success_rate', 'collision_rate'):
                ax_i.set_ylim(0, 1)
            ax_i.grid(alpha=0.3, axis='y')
        fig2.tight_layout()
        fig2.savefig(os.path.join(args.out, 'success_bars.png'), dpi=150)

        lines = ['# nav-rl-suite evaluation summary', '',
                 '| run | algo | kinematics | success | collision | timeout '
                 '| avg steps | path eff | return |',
                 '|-----|------|------------|---------|-----------|---------|'
                 '-----------|----------|--------|']
        for m in metrics_rows:
            lines.append(
                f"| {m['run']} | {m['algo']} | {m['kinematics']} "
                f"| {m['success_rate']:.2%} | {m['collision_rate']:.2%} "
                f"| {m['timeout_rate']:.2%} | {m['avg_steps']} "
                f"| {m['avg_path_efficiency']:.3f} | {m['avg_return']} |")
        with open(os.path.join(args.out, 'summary.md'), 'w',
                  encoding='utf-8') as fh:
            fh.write('\n'.join(lines) + '\n')
        print('\n'.join(lines))


if __name__ == '__main__':
    main()
