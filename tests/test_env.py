"""Environment correctness tests (fast, CPU-only)."""
import numpy as np
import pytest

gymnasium = pytest.importorskip('gymnasium')

from nav_rl.envs.nav_env import NavEnv  # noqa: E402
from nav_rl.envs.world import World, random_world  # noqa: E402


def test_gymnasium_checker_both_kinematics():
    from gymnasium.utils.env_checker import check_env
    check_env(NavEnv(kinematics='diff', randomize_world=False))
    check_env(NavEnv(kinematics='omni', randomize_world=False))


def test_obs_and_action_shapes():
    for kin, act_dim in (('diff', 2), ('omni', 3)):
        env = NavEnv(kinematics=kin)
        obs, info = env.reset(seed=7)
        assert obs.shape == (env.ray_count + 4,)
        assert np.isfinite(obs).all()
        assert env.action_space.shape == (act_dim,)
        obs2, reward, term, trunc, info2 = env.step(
            env.action_space.sample())
        assert np.isfinite(obs2).all() and np.isfinite(reward)


def test_determinism_with_same_seed():
    env_a, env_b = NavEnv(randomize_world=True), NavEnv(randomize_world=True)
    obs_a, _ = env_a.reset(seed=42)
    obs_b, _ = env_b.reset(seed=42)
    actions = [env_a.action_space.sample() for _ in range(5)]
    for a in actions:
        out_a = env_a.step(a)
        out_b = env_b.step(a)
        assert np.allclose(out_a[0], out_b[0], atol=1e-6)
        assert abs(out_a[1] - out_b[1]) < 1e-9


def test_goal_reached_reward_and_flag():
    env = NavEnv(randomize_world=False, goal_radius=0.5)
    env.reset(seed=1)
    env.goal = env.pos + np.array([0.30, 0.0])  # inside goal radius
    _, reward, term, _, info = env.step(
        np.zeros(env.action_space.shape))
    assert term and info['success'] and reward > 10.0


def test_collision_terminates_with_penalty():
    env = NavEnv(kinematics='diff', randomize_world=False)
    env.reset(seed=3)
    env.world.boxes.append((env.pos[0] + 0.10, env.pos[1] - 1.0,
                            env.pos[0] + 0.16, env.pos[1] + 1.0))
    _, reward, term, _, info = env.step(
        np.array([1.0, 0.0], dtype=np.float32))
    assert term and not info['success'] and reward < -15.0


def test_raycast_distance_accuracy():
    world = World(boxes=[(5.0, 4.0, 6.0, 6.0)])
    # Robot at (2, 5) looking +x: box face at x=5 -> 3.0 m.
    assert world.raycast(2.0, 5.0, 0.0, 10.0) == pytest.approx(3.0, abs=1e-9)
    # Looking -x hits the wall margin at 0.3.
    assert world.raycast(2.0, 5.0, np.pi, 10.0) == pytest.approx(1.7, abs=1e-9)
    # Looking +y (parallel, offset): box spans y 4..6 so it hits at x=5 only
    # along +x; along +y at x=2 there is no box -> hits top wall.
    d = world.raycast(2.0, 5.0, np.pi / 2, 10.0)
    assert d == pytest.approx(10.0 - 0.3 - 5.0, abs=1e-9)


def test_random_world_solvability():
    rng = np.random.default_rng(0)
    for _ in range(5):
        world = random_world(rng)
        assert len(world.boxes) >= 3
        start = world.free_sample(0.25, rng)
        goal = world.free_sample(0.25, rng, away_from=start, min_dist=4.0)
        assert np.hypot(*(np.array(goal) - np.array(start))) >= 4.0


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
