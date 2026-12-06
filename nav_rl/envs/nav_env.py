"""Gymnasium navigation environment with two kinematics modes.

- ``diff`` : differential-drive wheeled robot, action = (v_cmd, w_cmd)
- ``omni`` : omnidirectional quadruped velocity interface, action =
  (vx_cmd, vy_cmd, w_cmd) — matches the Spot/Go2 policy command space
  (vx, vy, wz) used by RL locomotion stacks.

Observation (normalized): N lidar rays + goal polar (range, bearing) +
current velocities. Rewards: progress shaping + goal bonus - collision -
time. Domain randomization: per-episode random worlds, lidar noise and
dropout, velocity-limit jitter.
"""
from __future__ import annotations

from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .world import World, random_world

KINEMATICS = {
    'diff': {'vel': (0.55, 1.60), 'robot_radius': 0.22},
    'omni': {'vel': (0.50, 1.00), 'robot_radius': 0.25},
}
DIFF_VMAX, DIFF_WMAX = 0.55, 1.60
OMNI_VMAX, OMNI_VYMAX, OMNI_WMAX = 0.50, 0.35, 1.00


class NavEnv(gym.Env):
    """2D point-robot navigation with raycast lidar.

    Parameters
    ----------
    kinematics : 'diff' | 'omni'
    ray_count : number of lidar rays spread over 360 degrees
    max_steps : episode truncation length
    lidar_range : sensor range in metres
    lidar_noise : gaussian sigma on normalized readings
    lidar_dropout : probability a ray reads max range (sensor fault)
    randomize_world : re-sample obstacles every episode (domain rand.)
    fixed_world_seed : when set, always uses this world (for evaluation)
    """

    metadata = {'render_modes': []}

    def __init__(self,
                 kinematics: str = 'diff',
                 ray_count: int = 16,
                 max_steps: int = 400,
                 lidar_range: float = 3.0,
                 lidar_noise: float = 0.02,
                 lidar_dropout: float = 0.02,
                 randomize_world: bool = True,
                 fixed_world_seed: Optional[int] = None,
                 goal_radius: float = 0.35) -> None:
        super().__init__()
        if kinematics not in KINEMATICS:
            raise ValueError(f'unknown kinematics: {kinematics}')
        self.kinematics = kinematics
        self.ray_count = ray_count
        self.max_steps = max_steps
        self.lidar_range = lidar_range
        self.lidar_noise = lidar_noise
        self.lidar_dropout = lidar_dropout
        self.randomize_world = randomize_world
        self.fixed_world_seed = fixed_world_seed
        self.goal_radius = goal_radius
        self.dt = 0.1

        obs_low = np.zeros(ray_count + 4, dtype=np.float32)
        obs_low[ray_count + 1:] = -1.0  # bearing and velocities signed
        self.observation_space = spaces.Box(low=obs_low,
                                            high=np.ones_like(obs_low),
                                            dtype=np.float32)
        if kinematics == 'diff':
            self.action_space = spaces.Box(low=-1.0, high=1.0,
                                           shape=(2,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0,
                                           shape=(3,), dtype=np.float32)

        self.world = World()
        self.robot_radius = KINEMATICS[kinematics]['robot_radius']
        self.pos = np.zeros(2)
        self.theta = 0.0
        self.vel = np.zeros(3)  # (vx, vy, wz), body frame for obs
        self.goal = np.zeros(2)
        self._steps = 0
        self._prev_goal_dist = 0.0
        self._path_length = 0.0
        self._vel_limit = 1.0  # per-episode velocity scale jitter

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict] = None):
        super().reset(seed=seed)
        rng = self.np_random or np.random.default_rng()
        if self.fixed_world_seed is not None:
            self.world = random_world(
                np.random.default_rng(self.fixed_world_seed),
                robot_radius=self.robot_radius)
        elif self.randomize_world:
            self.world = random_world(rng, robot_radius=self.robot_radius)
        else:
            # Deterministic fixed world: a fresh fixed-seed generator every
            # reset keeps the world (and the rng consumption) identical.
            self.world = random_world(
                np.random.default_rng(2024),
                robot_radius=self.robot_radius)
        self.pos = np.array(self.world.free_sample(self.robot_radius, rng))
        self._start_pos = self.pos.copy()
        self.goal = np.array(self.world.free_sample(
            self.robot_radius, rng, away_from=self.pos, min_dist=4.0))
        self.theta = float(rng.uniform(-np.pi, np.pi))
        self.vel = np.zeros(3)
        self._steps = 0
        self._path_length = 0.0
        self._vel_limit = float(rng.uniform(0.85, 1.0))  # payload/battery
        self._prev_goal_dist = float(np.linalg.norm(self.goal - self.pos))
        return self._observe(rng), self._info()

    def step(self, action: np.ndarray):
        rng = self.np_random or np.random.default_rng()
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self.kinematics == 'diff':
            v = action[0] * DIFF_VMAX * self._vel_limit
            w = action[1] * DIFF_WMAX
            next_theta = _wrap(self.theta + w * self.dt)
            move = np.array([v * np.cos(self.theta),
                             v * np.sin(self.theta)]) * self.dt
            self.vel = np.array([v, 0.0, w])
        else:
            vx = action[0] * OMNI_VMAX * self._vel_limit
            vy = action[1] * OMNI_VYMAX * self._vel_limit
            w = action[2] * OMNI_WMAX
            next_theta = _wrap(self.theta + w * self.dt)
            c, s = np.cos(self.theta), np.sin(self.theta)
            world_v = np.array([c * vx - s * vy, s * vx + c * vy])
            move = world_v * self.dt
            self.vel = np.array([vx, vy, w])
        new_pos = self.pos + move
        self._path_length += float(np.linalg.norm(move))

        collided = self.world.collision_distance(new_pos[0], new_pos[1],
                                                 self.robot_radius)
        if collided:
            reward, terminated, success = -20.0, True, False
        else:
            self.pos = new_pos
            self.theta = next_theta
            goal_dist = float(np.linalg.norm(self.goal - self.pos))
            reward = 5.0 * (self._prev_goal_dist - goal_dist) - 0.01
            self._prev_goal_dist = goal_dist
            if goal_dist < self.goal_radius:
                reward, terminated, success = 20.0, True, True
            else:
                terminated, success = False, False

        self._steps += 1
        truncated = self._steps >= self.max_steps and not terminated
        return self._observe(rng), float(reward), bool(terminated), \
            bool(truncated), self._info(success)

    # -------------------------------------------------------------- helpers
    def _observe(self, rng) -> np.ndarray:
        angles = np.linspace(0.0, 2.0 * np.pi, self.ray_count,
                             endpoint=False) + self.theta
        readings = self.world.raycast_all(
            self.pos[0], self.pos[1], angles, self.lidar_range) \
            / self.lidar_range
        if self.lidar_dropout > 0.0:
            drop = rng.random(self.ray_count) < self.lidar_dropout
            readings[drop] = 1.0
        if self.lidar_noise > 0.0:
            readings = readings + rng.normal(0.0, self.lidar_noise,
                                             self.ray_count)
        readings = np.clip(readings, 0.0, 1.0)
        delta = self.goal - self.pos
        rng_obs = float(np.linalg.norm(delta)) / np.hypot(
            self.world.size, self.world.size)
        bearing = _wrap(np.arctan2(delta[1], delta[0]) - self.theta) / np.pi
        vel = np.array([self.vel[0] / DIFF_VMAX,
                        self.vel[-1] / DIFF_WMAX]) if self.kinematics == 'diff' \
            else np.array([self.vel[0] / OMNI_VMAX,
                           self.vel[1] / OMNI_VYMAX])
        return np.concatenate([readings, [rng_obs, bearing],
                               vel]).astype(np.float32)

    def _info(self, success: Optional[bool] = None) -> dict:
        goal_dist = float(np.linalg.norm(self.goal - self.pos))
        if success is None:
            success = goal_dist < self.goal_radius
        straight = float(np.linalg.norm(self.goal - self._start_pos))
        return {
            'success': bool(success),
            'goal_dist': goal_dist,
            'steps': self._steps,
            'path_length': self._path_length,
            'path_efficiency': straight / max(self._path_length, 1e-6),
        }

    def render(self):  # pragma: no cover
        return None


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)
