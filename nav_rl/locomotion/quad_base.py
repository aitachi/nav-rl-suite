"""Quadruped locomotion base env on MuJoCo + Unitree Go2 (menagerie MJCF).

Control stack mirrors real legged RL deployments:
  * physics 200 Hz (mujoco step 5 ms), policy 50 Hz (decimation 4)
  * actions = 12 joint position offsets from the home pose
  * computed-torque PD:  tau = Kp (q_ref - q) - Kd qdot, clipped to the
    motor ctrlrange from the MJCF (hip +/-23.7, calf +/-45.43 N*m)
  * observation 45-d: ang_vel(3) + gravity(3) + joint pos rel(12)
    + joint vel(12) + prev action(12) + command(3)

Assets ship inside the repo (assets/unitree_go2, BSD-3-Clause + Unitree
mesh licence, see assets/unitree_go2/LICENSE), so the stack runs offline.
"""
from __future__ import annotations

import os
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

ASSET_ROOT = os.path.join(os.path.dirname(__file__), '..', '..',
                          'assets', 'unitree_go2')

HOME_JOINTS = np.array([0.0, 0.9, -1.8] * 4, dtype=np.float64)
JOINT_NAMES = [f'{leg}_{part}_joint'
               for leg in ('FL', 'FR', 'RL', 'RR')
               for part in ('hip', 'thigh', 'calf')]
HOME_BASE_Z = 0.27
SIM_DT = 0.005
DECIMATION = 4
CTRL_DT = SIM_DT * DECIMATION
KP = 60.0
KD = 2.0
ACTION_SCALE = 0.25


class QuadBaseEnv(gym.Env):
    """Shared physics/observation core; subclasses define rewards+commands."""

    metadata = {'render_modes': []}

    def __init__(self,
                 episode_len_s: float = 8.0,
                 domain_rand: bool = True,
                 fixed_world_seed: Optional[int] = None) -> None:
        import mujoco
        self._mj = mujoco
        xml = os.path.join(ASSET_ROOT, 'scene.xml')
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.joint_qposadr = np.array(
            [self.model.jnt_qposadr[
                 self.model.joint(name).id] for name in JOINT_NAMES])
        self.joint_dofadr = np.array(
            [self.model.jnt_dofadr[
                 self.model.joint(name).id] for name in JOINT_NAMES])
        self.base_qposadr = self.model.jnt_qposadr[
            self.model.joint('free_joint').id] \
            if self._has_joint('free_joint') else 0
        ctrl_lo = self.model.actuator_ctrlrange[:, 0].copy()
        ctrl_hi = self.model.actuator_ctrlrange[:, 1].copy()
        self._tau_max = np.maximum(np.abs(ctrl_lo), np.abs(ctrl_hi))
        self._floor_geoms = [gi for gi in range(self.model.ngeom)
                             if self.model.geom(gi).name == 'floor']
        self._base_body_mass = self.model.body_mass.copy()

        self.domain_rand = domain_rand
        self.fixed_world_seed = fixed_world_seed
        self.max_steps = int(round(episode_len_s / CTRL_DT))
        self._steps = 0
        self._prev_action = np.zeros(12)
        self._cmd = np.zeros(3)

        obs_dim = 3 + 3 + 12 + 12 + 12 + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32)

    # ---------------------------------------------------------------- setup
    def _has_joint(self, name: str) -> bool:
        try:
            self.model.joint(name)
            return True
        except KeyError:
            return False

    def _reset_dynamics(self, rng: np.random.Generator) -> None:
        mj = self._mj
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = 0.0
        self.data.qpos[self.base_qposadr + 2] = HOME_BASE_Z
        quat0 = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.qpos[self.base_qposadr + 3:self.base_qposadr + 7] = quat0
        self.data.qpos[self.joint_qposadr] = HOME_JOINTS
        if self.domain_rand:
            self.data.qpos[self.joint_qposadr] += rng.normal(
                0.0, 0.03, 12)
            self.data.qpos[self.base_qposadr + 2] += rng.uniform(
                -0.02, 0.02)
        self.model.body_mass[:] = self._base_body_mass
        if self.domain_rand:
            self.model.body_mass[:] = self._base_body_mass * rng.uniform(
                0.9, 1.1, self.model.nbody)
            for gi in self._floor_geoms:
                self.model.geom_friction[gi, 0] = rng.uniform(0.4, 1.0)
        self.data.qvel[:] = 0.0
        mj.mj_forward(self.model, self.data)

    # ----------------------------------------------------------------- sim
    def _apply_action(self, action: np.ndarray) -> None:
        mj = self._mj
        q_ref = HOME_JOINTS + ACTION_SCALE * action
        q = self.data.qpos[self.joint_qposadr]
        qd = self.data.qvel[self.joint_dofadr]
        tau = KP * (q_ref - q) - KD * qd
        tau = np.clip(tau, -self._tau_max, self._tau_max)
        # Motor actuators follow the MJCF joint order.
        self.data.ctrl[:] = tau
        for _ in range(DECIMATION):
            mj.mj_step(self.model, self.data)

    def _base_state(self):
        q = self.data.qpos[self.base_qposadr:self.base_qposadr + 7]
        pos, quat = q[:3], q[3:7]
        vel = self.data.qvel[self.base_qposadr:self.base_qposadr + 6]
        return pos, quat, vel

    def _orientation_errors(self) -> float:
        _, quat, _ = self._base_state()
        w, x, y, z = quat
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arctan2(2 * (w * y + z * x), 1 - 2 * (y * y + z * z))
        return abs(roll), abs(pitch)

    def _gravity_proj(self) -> np.ndarray:
        _, quat, _ = self._base_state()
        w, x, y, z = quat
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])
        return rot.T @ np.array([0.0, 0.0, -1.0])

    def _body_velocities(self):
        """(body-frame linear, world-frame angular) velocity pair."""
        _, quat, vel6 = self._base_state()
        w, x, y, z = quat
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])
        return rot.T @ vel6[:3], vel6[3:]

    @property
    def airborne(self) -> bool:
        """True while the robot has no ground contact at all."""
        return self.data.ncon == 0

    def _observe(self) -> np.ndarray:
        pos, _, vel6 = self._base_state()
        _, quat, _ = self._base_state()
        w, x, y, z = quat
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])
        world_lin = vel6[:3]
        body_lin = rot.T @ world_lin
        body_ang = vel6[3:]
        q_rel = self.data.qpos[self.joint_qposadr] - HOME_JOINTS
        qd = self.data.qvel[self.joint_dofadr]
        obs = np.concatenate([
            body_ang, self._gravity_proj(), q_rel, qd,
            self._prev_action, self._cmd]).astype(np.float32)
        return np.clip(obs, -10.0, 10.0)

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict] = None):
        super().reset(seed=seed)
        rng = self.np_random or np.random.default_rng()
        self._reset_dynamics(rng)
        self._prev_action = np.zeros(12)
        self._steps = 0
        self._cmd = self._sample_command(rng)
        return self._observe(), {}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        # Rate penalty must compare against the PREVIOUS action: capture the
        # delta before overwriting _prev_action (it used to be always zero).
        self._last_action_delta = action - self._prev_action
        self._prev_action = action.copy()
        self._apply_action(action)
        self._steps += 1
        obs = self._observe()
        reward, terminated, info = self._reward_termination(action)
        truncated = self._steps >= self.max_steps and not terminated
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------- subclass hooks
    def _sample_command(self, rng: np.random.Generator) -> np.ndarray:
        return np.zeros(3)

    def _reward_termination(self, action: np.ndarray):
        raise NotImplementedError
