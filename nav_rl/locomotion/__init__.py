"""Locomotion task registration (MuJoCo + Unitree Go2)."""
from gymnasium.envs.registration import register

register(id='QuadVel-v0', entry_point='nav_rl.locomotion.quad_tasks:QuadVelEnv')
register(id='QuadJump-v0',
         entry_point='nav_rl.locomotion.quad_tasks:QuadJumpEnv')
register(id='QuadRoll-v0',
         entry_point='nav_rl.locomotion.quad_tasks:QuadRollEnv')

__all__ = ['QuadVelEnv', 'QuadJumpEnv', 'QuadRollEnv']
