"""Go2 low-level locomotion bridge: TorchScript policy -> joint targets.

Deployment chain (see docs/locomotion_debug_guide.md):
  /joint_states + /imu/data + /go2/cmd(Twist)
      -> 45-dim observation (identical to QuadBaseEnv._observe)
      -> TorchScript policy @50 Hz
      -> q_ref = HOME + 0.25 * action  ->  /go2/joint_cmd (JointState)
  A unitree_sdk2 process forwards /go2/joint_cmd to the low-level servo.

Safety rails (always on):
  * action clipped to [-1, 1]; q_ref clipped to joint limits
  * 1 s joint-state watchdog -> hold HOME pose
  * fall detection (gravity z < 0.5) -> hold HOME + /go2/fallen
  * 1 s startup blend from the measured pose to policy output
"""
from __future__ import annotations

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool

HOME = np.array([0.0, 0.9, -1.8] * 4)
JOINT_ORDER = [f'{leg}_{part}_joint'
               for leg in ('FL', 'FR', 'RL', 'RR')
               for part in ('hip', 'thigh', 'calf')]
JOINT_LOWER = np.array([-1.0472, -1.5708, -2.7227] * 4)
JOINT_UPPER = np.array([1.0472, 3.4907, -0.83776] * 4)
ACTION_SCALE = 0.25
RATE_HZ = 50.0
WATCHDOG_S = 1.0
BLEND_STEPS = 50


def gravity_from_quaternion(q) -> np.ndarray:
    w, x, y, z = q.w, q.x, q.y, q.z
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return rot.T @ np.array([0.0, 0.0, -1.0])


class Go2LocoNode(Node):

    def __init__(self) -> None:
        super().__init__('go2_loco_bridge')
        self.declare_parameter('policy_path', 'exports/sac_quad_vel.ts')
        self.declare_parameter('rate_hz', RATE_HZ)
        self.declare_parameter('watchdog_s', WATCHDOG_S)
        policy_path = str(self.get_parameter('policy_path').value)

        self._model = torch.jit.load(policy_path)
        self._model.eval()
        self.get_logger().info(f'policy loaded: {policy_path}')

        self._q = HOME.copy()
        self._qd = np.zeros(12)
        self._ang_vel = np.zeros(3)
        self._gravity = np.array([0.0, 0.0, -1.0])
        self._cmd = np.zeros(3)
        self._prev_action = np.zeros(12)
        self._blend = 0
        self._blend_from = HOME.copy()
        self._last_js_s = None
        self._fallen = False

        sensor_qos = QoSProfile(
            depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(JointState, '/joint_states',
                                 self._on_joints, sensor_qos)
        self.create_subscription(Imu, '/imu/data', self._on_imu, sensor_qos)
        self.create_subscription(Twist, '/go2/cmd', self._on_cmd, 10)
        self._cmd_pub = self.create_publisher(JointState, '/go2/joint_cmd',
                                              10)
        self._fallen_pub = self.create_publisher(Bool, '/go2/fallen', 10)
        self.create_timer(1.0 / float(self.get_parameter('rate_hz').value),
                          self._tick)

    # ------------------------------------------------------------------ ROS
    def _on_joints(self, msg: JointState) -> None:
        order = {n: i for i, n in enumerate(msg.name)}
        try:
            idx = [order[n] for n in JOINT_ORDER]
        except KeyError:
            return
        self._q = np.asarray(msg.position, dtype=float)[idx]
        self._qd = np.asarray(msg.velocity, dtype=float)[idx]
        now = self.get_clock().now().nanoseconds * 1e-9
        self._last_js_s = now
        if self._blend == 0 and np.allclose(self._blend_from, HOME):
            self._blend_from = self._q.copy()

    def _on_imu(self, msg: Imu) -> None:
        self._ang_vel = np.array([msg.angular_velocity.x,
                                  msg.angular_velocity.y,
                                  msg.angular_velocity.z])
        self._gravity = gravity_from_quaternion(msg.orientation)

    def _on_cmd(self, msg: Twist) -> None:
        self._cmd = np.clip(np.array([msg.linear.x, msg.linear.y,
                                      msg.angular.z]),
                            [-0.8, -0.3, -1.0], [1.0, 0.3, 1.0])

    # ------------------------------------------------------------------ tick
    def _tick(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self._last_js_s is None or now - self._last_js_s > float(
                self.get_parameter('watchdog_s').value):
            self._hold('joint-state watchdog: holding HOME pose')
            return
        if self._gravity[2] < 0.5:
            self._fallen = True
            self._hold('fall detected: holding HOME pose')
            return

        obs = np.concatenate([
            self._ang_vel / 3.0,
            self._gravity,
            np.clip(self._q - HOME, -4.0, 4.0),
            np.clip(self._qd / 10.0, -10.0, 10.0),
            self._prev_action,
            self._cmd,
        ]).astype(np.float32)
        with torch.no_grad():
            action = self._model(
                torch.as_tensor(obs).unsqueeze(0)).numpy()[0]
        action = np.clip(action, -1.0, 1.0)
        self._prev_action = action.copy()
        q_ref = HOME + ACTION_SCALE * action
        q_ref = np.clip(q_ref, JOINT_LOWER, JOINT_UPPER)

        if self._blend < BLEND_STEPS:
            self._blend += 1
            alpha = self._blend / BLEND_STEPS
            q_ref = (1.0 - alpha) * self._blend_from + alpha * q_ref
        self._publish(q_ref)
        self._fallen = False

    def _publish(self, q_ref: np.ndarray) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_ORDER
        msg.position = q_ref.tolist()
        self._cmd_pub.publish(msg)
        flag = Bool()
        flag.data = self._fallen
        self._fallen_pub.publish(flag)

    def _hold(self, reason: str) -> None:
        self.get_logger().warn(reason, throttle_duration_sec=5.0)
        self._publish(np.clip(HOME, JOINT_LOWER, JOINT_UPPER))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Go2LocoNode()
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
