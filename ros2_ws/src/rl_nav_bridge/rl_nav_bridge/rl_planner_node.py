"""RL local planner bridge: trained policy as a Nav2 companion controller.

  subscribes  /scan        sensor_msgs/LaserScan   (resampled to ray_count)
              /goal_pose   geometry_msgs/PoseStamped (map frame, via TF)
              /odom        nav_msgs/Odometry
  publishes   /cmd_vel     geometry_msgs/Twist     (policy output, smoothed)

The observation vector matches nav_rl.envs.nav_env.NavEnv exactly:
  diff : [rays..., goal_range/DIAG, goal_bearing/pi, vx/vmax, wz/wmax]
  omni : [rays..., goal_range/DIAG, goal_bearing/pi, vx/vmax, vy/vymax]
so a TorchScript policy exported with nav_rl.export_policy runs unchanged.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

DIFF_VMAX, DIFF_WMAX = 0.55, 1.60
OMNI_VMAX, OMNI_VYMAX, OMNI_WMAX = 0.50, 0.35, 1.00
DIAG = math.hypot(10.0, 10.0)  # matches training world normalization
GOAL_REACHED_M = 0.35


def yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class RLPlannerNode(Node):

    def __init__(self) -> None:
        super().__init__('rl_planner')
        self.declare_parameter('policy_path', 'exports/ppo_diff.ts')
        self.declare_parameter('kinematics', 'diff')  # diff | omni
        self.declare_parameter('ray_count', 16)
        self.declare_parameter('lidar_range', 3.0)
        self.declare_parameter('rate_hz', 20.0)
        self.declare_parameter('cmd_smoothing', 0.35)
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('odom_frame', 'odom')

        policy_path = str(self.get_parameter('policy_path').value)
        self.kinematics = str(self.get_parameter('kinematics').value)
        self.ray_count = int(self.get_parameter('ray_count').value)
        self.lidar_range = float(self.get_parameter('lidar_range').value)
        self._model = torch.jit.load(policy_path)
        self._model.eval()
        self.get_logger().info(f'policy loaded: {policy_path} '
                               f'({self.kinematics})')

        self._rays = np.ones(self.ray_count, dtype=np.float32)
        self._goal_odom: Optional[Tuple[float, float]] = None
        self._pos = np.zeros(2)
        self._yaw = 0.0
        self._twist_lin = np.zeros(3)
        self._wz = 0.0
        self._cmd = np.zeros(3 if self.kinematics == 'omni' else 2)
        self._has_scan = False
        self._has_odom = False

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        sensor_qos = QoSProfile(depth=5,
                                reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(
            LaserScan, str(self.get_parameter('scan_topic').value),
            self._on_scan, sensor_qos)
        self.create_subscription(
            PoseStamped, str(self.get_parameter('goal_topic').value),
            self._on_goal, 10)
        self.create_subscription(
            Odometry, str(self.get_parameter('odom_topic').value),
            self._on_odom, 10)
        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_timer(
            1.0 / float(self.get_parameter('rate_hz').value), self._tick)

    # ------------------------------------------------------------------ ROS
    def _on_scan(self, msg: LaserScan) -> None:
        ranges = np.nan_to_num(np.asarray(msg.ranges, dtype=np.float32),
                               nan=msg.range_max, posinf=msg.range_max)
        clipped = np.clip(ranges, 0.0, self.lidar_range) / self.lidar_range
        sectors = np.array_split(clipped, self.ray_count)
        self._rays = np.array([float(np.mean(s)) for s in sectors],
                              dtype=np.float32)
        self._has_scan = True

    def _on_goal(self, msg: PoseStamped) -> None:
        odom_frame = str(self.get_parameter('odom_frame').value)
        try:
            tf = self._tf_buffer.lookup_transform(
                odom_frame, msg.header.frame_id or 'map', msg.header.stamp)
            t = tf.transform.translation
            self._goal_odom = (msg.pose.position.x - t.x,
                               msg.pose.position.y - t.y)
            # (rotation between map/odom assumed negligible for the goal
            #  offset usage here; full 2D rotation applied below)
            yaw = yaw_from_quaternion(tf.transform.rotation)
            gx, gy = self._goal_odom
            self._goal_odom = (gx * math.cos(yaw) + gy * math.sin(yaw),
                               -gx * math.sin(yaw) + gy * math.cos(yaw))
        except Exception:
            self._goal_odom = (msg.pose.position.x, msg.pose.position.y)
        self.get_logger().info(
            f'goal (odom frame): ({self._goal_odom[0]:.2f}, '
            f'{self._goal_odom[1]:.2f})')

    def _on_odom(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        self._pos = np.array([pose.position.x, pose.position.y])
        self._yaw = yaw_from_quaternion(pose.orientation)
        lin = msg.twist.twist.linear
        self._twist_lin = np.array([lin.x, lin.y, lin.z])
        self._wz = msg.twist.twist.angular.z
        self._has_odom = True

    # ------------------------------------------------------------------ tick
    def _build_obs(self, goal_range: float, bearing: float) -> np.ndarray:
        if self.kinematics == 'diff':
            vel = [self._twist_lin[0] / DIFF_VMAX, self._wz / DIFF_WMAX]
        else:
            vel = [self._twist_lin[0] / OMNI_VMAX,
                   self._twist_lin[1] / OMNI_VYMAX]
        return np.concatenate([
            self._rays, [goal_range / DIAG, bearing / math.pi],
            vel]).astype(np.float32)

    def _tick(self) -> None:
        if self._goal_odom is None or not self._has_scan or not self._has_odom:
            self._cmd_pub.publish(Twist())
            return
        delta = np.array(self._goal_odom) - self._pos
        goal_range = float(np.hypot(*delta))
        if goal_range < GOAL_REACHED_M:
            self._cmd[:] = 0.0
            self._publish_cmd()
            return
        world_bearing = math.atan2(delta[1], delta[0])
        bearing = (world_bearing - self._yaw + math.pi) \
            % (2.0 * math.pi) - math.pi
        obs = self._build_obs(goal_range, bearing)
        with torch.no_grad():
            action = self._model(
                torch.as_tensor(obs).unsqueeze(0)).numpy()[0]
        smoothing = float(self.get_parameter('cmd_smoothing').value)
        self._cmd = smoothing * self._cmd + (1.0 - smoothing) * action
        self._publish_cmd()

    def _publish_cmd(self) -> None:
        twist = Twist()
        if self.kinematics == 'diff':
            twist.linear.x = float(np.clip(self._cmd[0], -1, 1)) * DIFF_VMAX
            twist.angular.z = float(np.clip(self._cmd[1], -1, 1)) * DIFF_WMAX
        else:
            twist.linear.x = float(np.clip(self._cmd[0], -1, 1)) * OMNI_VMAX
            twist.linear.y = float(np.clip(self._cmd[1], -1, 1)) * OMNI_VYMAX
            twist.angular.z = float(np.clip(self._cmd[2], -1, 1)) * OMNI_WMAX
        self._cmd_pub.publish(twist)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RLPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
