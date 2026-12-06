"""Environment registration."""
from gymnasium.envs.registration import register

register(
    id='NavRL-v0',
    entry_point='nav_rl.envs.nav_env:NavEnv',
    kwargs={'kinematics': 'diff'},
)

register(
    id='NavRL-Omni-v0',
    entry_point='nav_rl.envs.nav_env:NavEnv',
    kwargs={'kinematics': 'omni'},
)
