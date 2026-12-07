"""GPU-batched Go2 locomotion environment on MuJoCo MJX + JAX.

Mirrors nav_rl/locomotion/quad_base.py + quad_tasks.QuadVelEnv exactly
(45-dim observation layout, computed-torque PD, 0.002 s physics with
decimation 4 = 8 ms control period, velocity-tracking reward) so a policy
trained here evaluates zero-drift in the CPU MuJoCo env (sim2sim).

The whole batch (reset / step / reward / auto-reset) runs under jax.jit
on one GPU.
"""
from __future__ import annotations

import os
from typing import Tuple

import jax
import jax.numpy as jp
import mujoco
import mujoco.mjx as mjx
from typing import NamedTuple

import numpy as np

ASSET_ROOT = os.path.join(os.path.dirname(__file__), '..', '..',
                          'assets', 'unitree_go2')
HOME_JOINTS = jp.array([0.0, 0.9, -1.8] * 4)
JOINT_NAMES = [f'{leg}_{part}_joint'
               for leg in ('FL', 'FR', 'RL', 'RR')
               for part in ('hip', 'thigh', 'calf')]
KP, KD = 60.0, 2.0
ACTION_SCALE = 0.25
DECIMATION = 4
HOME_BASE_Z = 0.27
CTRL_STEPS_PER_EP = 1000          # 8 s at 8 ms
CMD_RESAMPLE = 625                # 5 s
FALL_PENALTY = 5.0


class EnvState(NamedTuple):
    data: mjx.Data
    rng: jax.Array
    prev_action: jax.Array
    cmd: jax.Array
    cmd_steps: jax.Array
    steps: jax.Array
    phase: jax.Array = None


PHASE_FREQ_HZ = 3.0
PHASE_INC = 2 * 3.141592653589793 * PHASE_FREQ_HZ * 0.008  # per ctrl step


def make_batch_env(num_envs: int, seed: int = 0):
    model = mujoco.MjModel.from_xml_path(
        os.path.join(ASSET_ROOT, 'scene_mjx.xml'))
    mjx_model = mjx.put_model(model)
    single = mjx.put_data(model, mujoco.MjData(model))
    batch = jax.tree_util.tree_map(
        lambda x: jp.tile(jp.asarray(x)[None], (num_envs, *([1] * x.ndim))),
        single)
    qposadr = jp.array([model.jnt_qposadr[model.joint(n).id]
                        for n in JOINT_NAMES])
    dofadr = jp.array([model.jnt_dofadr[model.joint(n).id]
                       for n in JOINT_NAMES])
    # go2_mjx.xml uses an unnamed <freejoint/>: locate it by type.
    free_ids = np.nonzero(model.jnt_type == 0)[0]
    base_adr = int(model.jnt_qposadr[free_ids[0]])
    tau_max = jp.maximum(jp.abs(model.actuator_ctrlrange[:, 0]),
                         jp.abs(model.actuator_ctrlrange[:, 1]))

    def _quaternion_matrix(q):  # (B,4) -> (B,3,3)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        rows = [
            jp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
                      2 * (x * z + w * y)], -1),
            jp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                      2 * (y * z - w * x)], -1),
            jp.stack([2 * (x * z - w * y), 2 * (y * z + w * x),
                      1 - 2 * (x * x + y * y)], -1)]
        # stack rows along axis=1: three (B,3) -> (B,3,3)
        return jp.stack(rows, axis=1)

    def _rotate(rot, v):
        if v.ndim == 1:
            v = jp.broadcast_to(v, (rot.shape[0], v.shape[0]))
        return jp.einsum('bij,bj->bi', rot, v)

    def _observe(state: EnvState) -> jax.Array:
        d = state.data
        qpos = d.qpos
        quat = qpos[:, base_adr + 3:base_adr + 7]
        rot = _quaternion_matrix(quat)
        qvel = d.qvel
        world_lin = qvel[:, base_adr:base_adr + 3]
        body_ang = qvel[:, base_adr + 3:base_adr + 6]
        body_lin = _rotate(jp.transpose(rot, (0, 2, 1)), world_lin)
        gravity = _rotate(jp.transpose(rot, (0, 2, 1)),
                          jp.array([0.0, 0.0, -1.0]))
        q = qpos[:, qposadr]
        qd = qvel[:, dofadr]
        clock = jp.stack([jp.sin(state.phase), jp.cos(state.phase)], -1)
        return jp.clip(jp.concatenate([
            body_ang, gravity, q - HOME_JOINTS, qd,
            state.prev_action, state.cmd, clock], -1), -10.0, 10.0)

    def _base_z(state: EnvState):
        return state.data.qpos[:, base_adr + 2]

    def _roll_pitch(state: EnvState):
        q = state.data.qpos[:, base_adr + 3:base_adr + 7]
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        roll = jp.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = jp.arctan2(2 * (w * y + z * x), 1 - 2 * (y * y + z * z))
        return roll, pitch

    def _sample_cmd(rng):
        rng, k1, k2, k3, k4 = jax.random.split(rng, 5)
        backward = jax.random.uniform(k1, (num_envs,)) < 0.4
        vx = jp.where(backward,
                      jax.random.uniform(k2, (num_envs,),
                                         minval=-0.8, maxval=-0.15),
                      jax.random.uniform(k2, (num_envs,),
                                         minval=0.15, maxval=1.0))
        vy = jax.random.uniform(k3, (num_envs,),
                                minval=-0.3, maxval=0.3)
        wz = jax.random.uniform(k4, (num_envs,),
                                minval=-1.0, maxval=1.0)
        return rng, jp.stack([vx, vy, wz], -1)

    def reset(rng: jax.Array) -> Tuple[EnvState, jax.Array]:
        rng, k1, k2 = jax.random.split(rng, 3)
        qpos = batch.qpos
        joints = HOME_JOINTS + 0.03 * jax.random.normal(
            k1, (num_envs, 12))
        qpos = qpos.at[:, qposadr].set(joints)
        qpos = qpos.at[:, base_adr + 2].set(
            HOME_BASE_Z + 0.02 * jax.random.uniform(k2, (num_envs,)))
        data = batch.replace(qpos=qpos, qvel=jp.zeros_like(batch.qvel))
        rng, cmd = _sample_cmd(rng)
        state = EnvState(data=data, rng=rng,
                         prev_action=jp.zeros((num_envs, 12)),
                         cmd=cmd, cmd_steps=jp.zeros((num_envs,),
                                                     dtype=jp.int32),
                         steps=jp.zeros((num_envs,), dtype=jp.int32),
                         phase=jp.zeros((num_envs,)))
        return state, _observe(state)

    batched_step = jax.vmap(mjx.step, in_axes=(None, 0))

    def _physics(state: EnvState, action: jax.Array) -> mjx.Data:
        q = state.data.qpos[:, qposadr]
        qd = state.data.qvel[:, dofadr]
        q_ref = HOME_JOINTS + ACTION_SCALE * action
        tau = KP * (q_ref - q) - KD * qd
        tau = jp.clip(tau, -tau_max, tau_max)
        data = state.data.replace(ctrl=tau)
        for _ in range(DECIMATION):
            data = batched_step(mjx_model, data)
        return data

    def _reward(state: EnvState, data, action, delta) -> jax.Array:
        qpos, qvel = data.qpos, data.qvel
        quat = qpos[:, base_adr + 3:base_adr + 7]
        rot = _quaternion_matrix(quat)
        body_lin = _rotate(jp.transpose(rot, (0, 2, 1)),
                           qvel[:, base_adr:base_adr + 3])
        body_ang = qvel[:, base_adr + 3:base_adr + 6]
        z = qpos[:, base_adr + 2]
        lin_err = jp.linalg.norm(body_lin[:, :2] - state.cmd[:, :2], axis=-1)
        ang_err = jp.abs(body_ang[:, 2] - state.cmd[:, 2])
        # legged_gym-style sharp tracking: moving with the command pays
        # several times more than standing still; survival pays pennies.
        reward = (3.0 * jp.exp(-2.5 * lin_err ** 2)
                  + 0.75 * jp.exp(-2.5 * ang_err ** 2))
        reward += jp.where(z > 0.2, 0.05, -0.5)
        reward -= 0.005 * jp.sum(action ** 2, -1)
        reward -= 0.002 * jp.sum(jp.abs(delta), -1)
        roll, pitch = _roll_pitch(state)
        done = ((z < 0.16) | (jp.abs(roll) > 1.0) | (jp.abs(pitch) > 1.0))
        reward = reward - FALL_PENALTY * done
        return reward, done | (state.steps + 1 >= CTRL_STEPS_PER_EP)

    def step(state: EnvState, action: jax.Array):
        delta = action - state.prev_action
        data = _physics(state, action)
        steps = state.steps + 1
        cmd_steps = state.cmd_steps + 1
        resample = cmd_steps >= CMD_RESAMPLE
        rng, new_cmd = _sample_cmd(state.rng)
        cmd = jp.where(resample[:, None], new_cmd, state.cmd)
        state = EnvState(data=data, rng=rng, prev_action=action, cmd=cmd,
                         cmd_steps=jp.where(resample, 0, cmd_steps),
                         steps=steps,
                         phase=(state.phase + PHASE_INC) % (2 * jp.pi))
        reward, done = _reward(state, data, action, delta)
        obs = _observe(state)
        # Numerical guards for long GPU rollouts: any non-finite base height
        # counts as a fall (auto-reset), obs/rewards are sanitised.
        z = _base_z(state)
        done = done | ~jp.isfinite(z)
        obs = jp.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        reward = jp.nan_to_num(reward, nan=-1.0, posinf=1.0, neginf=-10.0)
        return state, obs, reward, done, {'z': z}

    def auto_reset(state: EnvState, done: jax.Array):
        reset_state, reset_obs = reset(state.rng)

        def pick(new, old):
            if new.ndim == 0 or new.shape[0] != num_envs:
                return old  # non-batched leaf: leave untouched
            broad = jp.broadcast_to(
                done.reshape((-1,) + (1,) * (new.ndim - 1)), new.shape)
            return jp.where(broad, new, old)

        state = jax.tree_util.tree_map(pick, reset_state, state)
        obs = jp.where(done[:, None], reset_obs, _observe(state))
        return state, obs

    return (mjx_model, reset, jax.jit(step), jax.jit(auto_reset),
            _observe, num_envs)
