#!/usr/bin/env bash
# ROS 2 bridge smoke test (executed on wen01, ROS 2 Humble + venv torch).
# Order matters: node first (so `pub -1` finds its subscription), then the
# synthetic /odom, /scan, /goal_pose, then sample /cmd_vel.
set -o pipefail
source /opt/ros/humble/setup.bash
source ~/bridge_ws/install/setup.bash
POLICY=/home/sun/nav-rl-suite/exports/ppo_diff.ts

pkill -f "[r]l_planner_node" 2>/dev/null
pkill -f "[t]opic pub" 2>/dev/null

~/nav-rl-suite/.venv/bin/python -m rl_nav_bridge.rl_planner_node \
  --ros-args -p policy_path:=$POLICY -p kinematics:=diff \
  > /tmp/bridge_node.log 2>&1 &
NODE_PID=$!
sleep 4

ros2 topic pub -r 10 /odom nav_msgs/msg/Odometry \
  '{pose: {pose: {position: {x: 0.0, y: 0.0, z: 0.0},
     orientation: {x: 0, y: 0, z: 0, w: 1}}}}' > /dev/null 2>&1 &
ODOM_PID=$!
ros2 topic pub -r 10 /scan sensor_msgs/msg/LaserScan \
  '{header: {frame_id: laser}, range_min: 0.1, range_max: 5.0,
    ranges: [5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0,5.0]}' \
  > /dev/null 2>&1 &
SCAN_PID=$!
sleep 2

timeout 5 ros2 topic pub -1 /goal_pose geometry_msgs/msg/PoseStamped \
  '{header: {frame_id: map}, pose: {position: {x: 2.0, y: 0.0, z: 0.0},
     orientation: {x: 0, y: 0, z: 0, w: 1}}}' > /dev/null 2>&1
sleep 2

echo "--- node log ---"
tail -4 /tmp/bridge_node.log
echo "--- cmd_vel sample ---"
timeout 4 ros2 topic echo --once /cmd_vel 2>/dev/null | head -8

kill $NODE_PID $ODOM_PID $SCAN_PID 2>/dev/null
pkill -f "[r]l_planner_node" 2>/dev/null
pkill -f "[t]opic pub" 2>/dev/null
echo "smoke done"
