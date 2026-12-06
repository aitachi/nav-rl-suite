"""Bring up the RL planner bridge.

Example (TurtleBot3 wheeled, diff policy):
  ros2 launch rl_nav_bridge rl_planner.launch.py \
      policy_path:=/home/user/nav-rl-suite/exports/ppo_diff.ts \
      kinematics:=diff
Example (quadruped omni policy):
  ros2 launch rl_nav_bridge rl_planner.launch.py kinematics:=omni \
      policy_path:=/home/user/nav-rl-suite/exports/ppo_omni.ts
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('policy_path',
                              default_value='exports/ppo_diff.ts'),
        DeclareLaunchArgument('kinematics', default_value='diff'),
        Node(
            package='rl_nav_bridge',
            executable='rl_planner',
            name='rl_planner',
            output='screen',
            parameters=[{
                'policy_path': LaunchConfiguration('policy_path'),
                'kinematics': LaunchConfiguration('kinematics'),
            }],
        ),
    ])
