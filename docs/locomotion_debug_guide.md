# 四足运控调试与部署全流程手册

从训练到 Go2 实机的完整链路。每一环都有对应代码与本仓命令;**严禁跳过诊断与调试环节直接上机**。

```
① 训练 ──► ② 评测 ──► ③ 诊断 ──► ④ 单步调试 ──► ⑤ 导出
                                                    │
⑧ Go2 实机 ◄── ⑦ Sim2Sim 复核 ◄── ⑥ 部署桥联调(仿真话题级)
```

## ① 训练

```bash
python -m nav_rl.train --algo sac --task vel  --steps 300000 --seed 1
python -m nav_rl.train --algo ppo --task jump --steps 250000
python -m nav_rl.train --algo ppo --task roll --steps 300000
```

任务:`vel`(前进/后退/转向指令跟踪,含显式后退带)、`jump`(腾空最高点)、`roll`(绕体轴累计翻滚)。环境:MuJoCo 200Hz、策略 50Hz、计算力矩 PD(Kp60/Kd2,MJCF 力矩限幅)、域随机化(质量/摩擦/初始姿态)。

## ② 评测(held-out,固定种子 20000+)

```bash
python -m nav_rl.locomotion.evaluate_quad --run runs/sac_quad_vel
```

指标:vel→跟踪误差/直立率;jump→腾空 cm;roll→累计角度。**当前 CPU 基线**:直立率 100%,vel 跟踪误差 SAC 0.277 m/s(最优)——见 README 诚实分析。

## ③ 诊断(上机前的仪表盘)

```bash
python -m nav_rl.locomotion.diagnose --run runs/sac_quad_vel \
    --episodes 10 --json-out results/diagnose_sac_vel.json
```

看五件事:**直立率**(必须 100%)、**height_mean**(0.24±0.02)、**action_smoothness**(突变大=上机抖)、**limit_hits_total**(必须 0,关节限位命中)、**terminations**(fall 必须为 0)。任何一项不达标,回到①调奖励/加步数,不要进④。

## ④ 单步调试(MuJoCo 交互调试器)

```bash
python -m scripts.debug_quad_policy --run runs/sac_quad_vel
# 交互命令:
#   cmd 0.4 0 0     # 给前进指令
#   step 200        # 滚 200 步并打印遥测
#   vx -0.4         # 显式后退
#   run             # 跑完整局
#   quit
```

遥测列:z 高度 / cmd vs act 三轴速度 / |a| / da(平滑度)/ limit_hits / FELL 标志。验收:指令方向的速度响应正确、无 FELL、da 平稳。

## ⑤ 导出(部署工件)

```bash
python -m nav_rl.export_policy --run runs/sac_quad_vel --out exports
# 产物: sac_quad_vel.ts + sac_quad_vel_meta.json
# meta.action_decoding: q_ref = home + 0.25*action @50Hz(含关节序)
```

## ⑥ 部署桥联调(ROS 2 话题级,先不上机)

```bash
cd ros2_ws && colcon build --symlink-install \
    --packages-select go2_loco_bridge && source install/setup.bash
ros2 launch go2_loco_bridge go2_loco.launch.py \
    policy_path:=/path/to/exports/sac_quad_vel.ts
# 另一终端注入假传感器(仿 scripts/smoke_ros_bridge.sh 的做法),
# 观察 /go2/joint_cmd 是否 50Hz 输出、幅值是否在限位内、
# 断流 1s 是否回 HOME、倒置 IMU 是否触发 /go2/fallen
```

安全护栏(节点内置,不可关闭):动作 ±1 截断、q_ref 关节限位截断、1s 关节状态看门狗→保持 HOME、跌倒检测(gravity z<0.5)→保持 HOME、上电 1s 从实测姿态混合到策略输出。

## ⑦ Sim2Sim 复核

用 ⑥ 的桥接节点 + `assets/unitree_go2` MJCF 做闭环仿真(把 `/go2/joint_cmd` 回灌 MuJoCo),确认观测构造、频率与延迟与训练一致。本仓 `debug_quad_policy.py` 即其单进程形态。

## ⑧ Go2 实机(由 unitree_sdk2 桥转发 `/go2/joint_cmd`)

SDK 侧参考骨架(unitree_sdk2 的 low_level 模式,按官方例程对接):

```cpp
// 订阅 /go2/joint_cmd (sensor_msgs/JointState) -> unitree_sdk2 LowCmd
// q_des = msg.position[i];  pd 增益: Kp=60, Kd=2;  tau 限幅按型号
// 500Hz 下发;50Hz 目标由桥接节点更新
```

**上机清单(逐条打勾,缺一不上)**:

- [ ] 架空测试:机器人吊起,四脚离地,验证关节序/方向/幅值
- [ ] ③ 诊断五项全过(直立 100%、height 达标、平滑、零限位、零 fall)
- [ ] ④ 调试器中前进/后退/转向/停止响应正确
- [ ] ⑥ 桥联调看门狗与跌倒护栏验证过
- [ ] 实机急停遥控器在手、官方运动模式可一键回退
- [ ] 首次上机:平地、低速(cmd ≤0.3 m/s)、面积 ≥3m×3m、无人
- [ ] 速度指令走 `/go2/cmd`(Twist),已被桥接节点限幅到训练域

## 已知边界(诚实声明)

- 本仓 CPU 预算训练出的策略为"稳定站立+弱跟踪"基线,**尚未达到可上机行走的步态质量**(需 Isaac 级 10⁹ 步预算);上述链路对更强策略即插即用。
- 观测中的线速度项在桥接节点中暂用指令回显替代状态估计(参数化话题可替换为真实里程计),文档化于 `go2_loco_node.py` 头注。
