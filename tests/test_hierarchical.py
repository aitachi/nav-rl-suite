"""Corrected hierarchical-accounting tests (review regression guards).

Guards the withdrawn-v1 failure mode: reaching an intermediate waypoint
far from the final goal must NOT be reported as success.
"""
import numpy as np
import pytest

gymnasium = pytest.importorskip('gymnasium')

from nav_rl.envs.nav_env import NavEnv  # noqa: E402
from nav_rl.planners.hierarchical_eval import run_episode  # noqa: E402


class BearingSeeker:
    """Duck-typed 'model': drives at the goal encoded in the observation."""

    def predict(self, obs, deterministic=True):
        bearing = float(obs[17])            # rays(16) + [range, bearing]
        return np.array([1.0, np.clip(2.5 * bearing, -1.0, 1.0)],
                        dtype=np.float32), None


def test_waypoint_reached_far_from_goal_is_not_success():
    env = NavEnv(kinematics='diff', randomize_world=True)
    info = run_episode(env, BearingSeeker(), seed=1234, hierarchical=True)
    dist = info['final_goal_dist']
    assert info['success'] == (dist < env.goal_radius)
    if dist > 1.0:  # far from the final goal at the end
        assert not info['success']


def test_pure_rl_accounting_consistent():
    env = NavEnv(kinematics='diff', randomize_world=True)
    info = run_episode(env, BearingSeeker(), seed=1235, hierarchical=False)
    assert info['success'] == (info['final_goal_dist'] < env.goal_radius
                               and not info['collided'])


def test_multiple_seeds_never_lie_about_success():
    env = NavEnv(kinematics='diff', randomize_world=True)
    for seed in (2000, 2001, 2002):
        info = run_episode(env, BearingSeeker(), seed=seed, hierarchical=True)
        assert info['success'] == (info['final_goal_dist'] < env.goal_radius
                                   and not info['collided'])


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
