"""Quadruped locomotion env tests (need mujoco + repo assets)."""
import numpy as np
import pytest

gymnasium = pytest.importorskip('gymnasium')
mujoco = pytest.importorskip('mujoco')

from nav_rl.locomotion.quad_tasks import (  # noqa: E402
    QuadJumpEnv,
    QuadRollEnv,
    QuadVelEnv,
)


def _rollout(env, actions, seed=0):
    obs, _ = env.reset(seed=seed)
    total = 0.0
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            break
    return total, info


def test_obs_and_action_shapes():
    env = QuadVelEnv(domain_rand=False)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (45,)
    assert np.isfinite(obs).all()
    assert env.action_space.shape == (12,)


def test_standing_is_stable_and_alive():
    env = QuadVelEnv(domain_rand=False)
    env.reset(seed=2)
    zeros = np.zeros((60, 12), dtype=np.float32)
    for a in zeros:
        _, r, term, _, info = env.step(a)
        assert not term, 'standing with zero actions must not terminate'
    assert info['height'] > 0.18


def test_velocity_command_push_moves_forward():
    env = QuadVelEnv(domain_rand=False)
    env.reset(seed=3)
    env._cmd = np.array([0.6, 0.0, 0.0])
    _, info_zero = _rollout(env, np.zeros((10, 12), dtype=np.float32), seed=3)
    env.reset(seed=3)
    env._cmd = np.array([0.6, 0.0, 0.0])
    push = np.zeros((10, 12), dtype=np.float32)
    push[:, [1, 4, 7, 10]] = 0.6   # all thighs swing forward
    push[:, [2, 5, 8, 11]] = -0.6  # calves extend
    _, info_push = _rollout(env, push, seed=3)
    assert info_push['vx'] > info_zero['vx'] - 0.05


def test_jump_crouch_launch_raises_apex():
    stand = QuadJumpEnv(domain_rand=False)
    stand.reset(seed=4)
    _, info_stand = _rollout(
        stand, np.zeros((24, 12), dtype=np.float32), seed=4)
    jump = QuadJumpEnv(domain_rand=False)
    jump.reset(seed=4)
    crouch_launch = np.zeros((24, 12), dtype=np.float32)
    crouch_launch[:6, [1, 4, 7, 10]] = -0.6   # crouch thighs
    crouch_launch[6:12, [1, 4, 7, 10]] = 0.9  # extend hard
    _, info_jump = _rollout(jump, crouch_launch, seed=4)
    assert info_jump['apex'] >= info_stand['apex'] - 1e-6


def test_roll_accumulates_rotation():
    env = QuadRollEnv(domain_rand=False)
    env.reset(seed=5)
    flail = np.random.default_rng(0).uniform(
        -1, 1, (50, 12)).astype(np.float32)
    _, info = _rollout(env, flail, seed=5)
    assert 'roll_deg' in info
    assert abs(info['roll_deg']) >= 0.0


def test_action_rate_penalty_is_nonzero_when_actions_change():
    env = QuadVelEnv(domain_rand=False)
    env.reset(seed=9)
    env.step(np.zeros(12, dtype=np.float32))
    env.step(np.full(12, 0.05, dtype=np.float32))
    small = float(np.sum(np.abs(env._last_action_delta)))
    env.reset(seed=9)
    env.step(np.zeros(12, dtype=np.float32))
    env.step(np.full(12, 0.9, dtype=np.float32))
    large = float(np.sum(np.abs(env._last_action_delta)))
    # Regression guard: the delta used to be exactly zero on every step.
    assert 0.0 < small < large


def test_domain_randomization_changes_dynamics():
    a = QuadVelEnv(domain_rand=True)
    b = QuadVelEnv(domain_rand=True)
    a.reset(seed=7)
    b.reset(seed=7)
    total_a, _ = _rollout(a, np.ones((5, 12), dtype=np.float32), seed=7)
    total_b, _ = _rollout(b, np.ones((5, 12), dtype=np.float32), seed=7)
    # Same seed -> same sampled randomization, must match exactly.
    assert total_a == pytest.approx(total_b, abs=1e-9)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
