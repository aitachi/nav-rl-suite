"""Locomotion skill tasks: velocity tracking (forward/backward/turn),
jump (airborne apex), roll (somersault about the body x-axis).

Rewards follow the legged-RL convention: exp-kernel command tracking +
posture bonuses - action regularisation; termination on falls.
"""
from __future__ import annotations

import numpy as np

from .quad_base import CTRL_DT, HOME_BASE_Z, QuadBaseEnv


class QuadVelEnv(QuadBaseEnv):
    """Track (vx, vy, wz) commands incl. an explicit backward band.

    with_clock=True appends a 3 Hz sin/cos gait-phase observation, matching
    the MJX GPU training recipe (legged_gym-style phase clock) so GPU-trained
    policies evaluate zero-drift here.
    """

    CMD_RESAMPLE_STEPS = int(5.0 / CTRL_DT)
    PHASE_FREQ_HZ = 3.0

    def __init__(self, backward_prob: float = 0.4, with_clock: bool = False,
                 **kwargs) -> None:
        kwargs.setdefault('episode_len_s', 8.0)
        super().__init__(**kwargs)
        self.backward_prob = backward_prob
        self.with_clock = with_clock
        self._cmd_steps = 0
        self._phase = 0.0
        if with_clock:
            self.observation_space = __import__('gymnasium').spaces.Box(
                low=-10.0, high=10.0, shape=(47,), dtype=np.float32)

    def _sample_command(self, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < self.backward_prob:
            vx = rng.uniform(-0.8, -0.15)      # explicit backward band
        else:
            vx = rng.uniform(0.15, 1.0)
        vy = rng.uniform(-0.3, 0.3)
        wz = rng.uniform(-1.0, 1.0)
        return np.array([vx, vy, wz])

    def _observe(self, rng=None):
        obs = super()._observe()
        if self.with_clock:
            clock = np.array([np.sin(self._phase), np.cos(self._phase)],
                             dtype=np.float32)
            obs = np.concatenate([obs, clock]).astype(np.float32)
        return obs

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._cmd_steps = 0
        self._phase = 0.0
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        self._cmd_steps += 1
        self._phase = (self._phase + 2 * np.pi * self.PHASE_FREQ_HZ
                       * 0.008) % (2 * np.pi)
        if self._cmd_steps >= self.CMD_RESAMPLE_STEPS:
            rng = self.np_random or np.random.default_rng()
            self._cmd = self._sample_command(rng)
            self._cmd_steps = 0
            obs = self._observe()
        pos, _, _ = self._base_state()
        body_lin, body_ang = self._body_velocities()
        info.update({'vx': body_lin[0], 'vy': body_lin[1],
                     'wz': body_ang[2], 'cmd': self._cmd.tolist(),
                     'height': pos[2]})
        return obs, reward, term, trunc, info

    def _reward_termination(self, action):
        pos, _, _ = self._base_state()
        body_lin, body_ang = self._body_velocities()
        lin_err = np.linalg.norm(body_lin[:2] - self._cmd[:2])
        ang_err = abs(body_ang[2] - self._cmd[2])
        reward = (1.5 * np.exp(-4.0 * lin_err ** 2)
                  + 0.5 * np.exp(-2.0 * ang_err ** 2))
        reward += 0.3 if pos[2] > 0.2 else -0.5
        reward -= 0.01 * np.sum(action ** 2)
        reward -= 0.002 * np.sum(np.abs(self._last_action_delta))
        roll_abs, pitch_abs = self._orientation_errors()
        terminated = pos[2] < 0.16 or roll_abs > 1.0 or pitch_abs > 1.0
        if terminated:
            reward -= 5.0
        return reward, terminated, {'height': pos[2]}


class QuadJumpEnv(QuadBaseEnv):
    """Maximise airborne apex height, land upright. Short episodes."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault('episode_len_s', 1.2)
        super().__init__(**kwargs)
        self._apex = HOME_BASE_Z

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._apex = HOME_BASE_Z
        return obs, info

    def _reward_termination(self, action):
        pos, _, _ = self._base_state()
        if self.airborne:
            self._apex = max(self._apex, pos[2])
        reward = 6.0 * max(0.0, self._apex - HOME_BASE_Z)
        reward -= 0.01 * np.sum(action ** 2)
        terminated = pos[2] < 0.10
        if terminated:
            reward -= 3.0
        return reward, terminated, {'apex': self._apex}


class QuadRollEnv(QuadBaseEnv):
    """Somersault: maximise cumulative rotation about the body x-axis."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault('episode_len_s', 2.5)
        super().__init__(**kwargs)
        self._roll_accum = 0.0
        self._prev_roll = 0.0

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._roll_accum = 0.0
        self._prev_roll = 0.0
        return obs, info

    def _roll_angle(self) -> float:
        _, quat, _ = self._base_state()
        w, x, y, z = quat
        return float(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))

    def _reward_termination(self, action):
        roll = self._roll_angle()
        delta = roll - self._prev_roll
        if delta > np.pi:
            delta -= 2 * np.pi
        elif delta < -np.pi:
            delta += 2 * np.pi
        self._prev_roll = roll
        self._roll_accum += delta

        reward = 2.0 * abs(delta)
        if abs(self._roll_accum) >= 2 * np.pi:
            reward += 15.0
        reward -= 0.01 * np.sum(action ** 2)
        pos, _, _ = self._base_state()
        roll_deg = float(np.degrees(self._roll_accum))
        if pos[2] < 0.10:
            reward -= 3.0
            return reward, True, {'roll_deg': roll_deg}
        return reward, False, {'roll_deg': roll_deg}
