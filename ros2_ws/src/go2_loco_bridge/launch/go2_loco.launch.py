"""Bring up the Go2 locomotion bridge.

  ros2 launch go2_loco_bridge go2_loco.launch.py \
      policy_path:=/home/robot/exports/sac_quad_vel.ts
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('policy_path',
                              default_value='exports/sac_quad_vel.ts'),
        Node(
            package='go2_loco_bridge',
            executable='go2_loco',
            name='go2_loco_bridge',
            output='screen',
            parameters=[{
                'policy_path': LaunchConfiguration('policy_path'),
                'rate_hz': 50.0,
                'watchdog_s': 1.0,
            }],
        ),
    ])
