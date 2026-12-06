# nav-rl-suite

**Reinforcement-learning navigation for wheeled & quadruped robots — Gymnasium env + PPO/SAC/TD3 + ROS 2 bridge, with a full three-host experiment protocol.**

强化学习导航全套件:一个环境同时支持**差速轮式**与**四足全向**两种运动学,用 **PPO / SAC / TD3** 三种算法训练局部规划策略,导出 TorchScript 后由 ROS 2 桥接节点接入 Nav2 生态消费 `/scan`、`/goal_pose`、`/odom` 并输出 `/cmd_vel`。

![ci](https://github.com/aitachi/nav-rl-suite/actions/workflows/ci.yml/badge.svg)
![license](https://img.shields.io/badge/license-Apache--2.0-blue)
![python](https://img.shields.io/badge/python-3.10+-blue)
![ros](https://img.shields.io/badge/ROS%202-Humble%20tested-225777)

---

## 结果速览(真实三机实验)

在 3 台 Ubuntu 22.04 / 28 核主机(wen01 / wen02 / wen03)上并行训练与评测,共 **6 个训练 run**。评测协议统一:**100 回合 held-out**(固定种子 10000–10099),指标含成功率 / 碰撞率 / 超时率 / 平均步数 / 路径效率(仅成功局)。

| run | 算法 | 运动学 | 训练步数 | **成功率** | 碰撞率 | 超时率 | 平均步数 | 路径效率 | 平均回报 | 训练耗时 |
|-----|------|--------|----------|-----------|--------|--------|----------|----------|----------|----------|
| ppo_diff | PPO | 差速(轮式) | 600k(8 envs) | **85%** | 8% | 7% | 140.7 | 0.996 | 37.99 | **122 s** |
| ppo_omni | PPO | 全向(四足) | 600k(8 envs) | **84%** | 10% | 6% | 140.2 | 0.968 | 37.94 | 124 s |
| sac_diff | SAC | 差速(轮式) | 200k | **88%** | **3%** | 9% | 153.9 | 0.962 | 40.27 | 927 s |
| sac_omni | SAC | 全向(四足) | 200k | **84%** | 11% | 5% | 144.0 | 0.935 | 36.64 | 931 s |
| td3_diff | TD3 | 差速(轮式) | 200k | **85%** | **3%** | 12% | 160.4 | 0.964 | 39.21 | 858 s |
| td3_omni | TD3 | 全向(四足) | 200k | **84%** | 12% | 4% | 127.2 | 0.920 | 37.01 | 849 s |

![learning curves](results/learning_curves.png)
![success bars](results/success_bars.png)

**读数:** SAC 在差速场景拿下最高成功率(88%)且碰撞率最低(3%);PPO 的 wall-time 效率碾压(8 并行环境,600k 步仅 2 分钟,4926 fps);全向运动学下三者打平(84%),其横向自由度把碰撞率略推高——与四足实机横移更易刮擦的直觉一致。原始 JSON/曲线在 `runs/` 与 `results/summary.md`。

## 架构

```
┌─────────────────────────── 训练侧 ───────────────────────────┐
│  NavEnv (Gymnasium)                                          │
│  ├─ World: 随机障碍世界(3-8 盒 + 外墙,种子化可复现)          │
│  ├─ 观测: 16×raycast 激光 + 目标极坐标(距离/方位) + 速度      │
│  ├─ 动作: diff=(v,ω) | omni=(vx,vy,ω)  ← 四足策略指令域       │
│  ├─ 奖励: 进度引导 + 到达 +20 − 碰撞 −20 − 时间惩罚           │
│  └─ 域随机化: 随机世界 + 激光噪声/掉线 + 速度上限抖动           │
│         ↓ Stable-Baselines3                                  │
│  PPO(8 并行 env) / SAC / TD3  →  best_model + eval 曲线       │
│         ↓ export_policy                                      │
│  TorchScript (.ts) + ONNX + 元数据(动作缩放/维度)             │
└──────────────────────────────────────────────────────────────┘
┌─────────────────── 部署侧:rl_nav_bridge(ROS 2) ─────────────┐
│  /scan(重采样到 16 扇区) + /goal_pose(TF→odom 系) + /odom    │
│         ↓ 观测向量与训练环境逐位对齐                            │
│  TorchScript 推理 @20Hz + 指令平滑 → /cmd_vel                  │
└──────────────────────────────────────────────────────────────┘
```

## 快速开始

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 训练(任一算法 × 任一运动学)
.venv/bin/python -m nav_rl.train --algo sac --kinematics diff \
    --steps 200000 --seed 1 --out runs/sac_diff

# held-out 评测(100 回合,固定种子)
.venv/bin/python -m nav_rl.evaluate --run runs/sac_diff --episodes 100

# 导出部署策略
.venv/bin/python -m nav_rl.export_policy --run runs/sac_diff --out exports

# 汇总曲线与对比图
.venv/bin/python -m nav_rl.plots --runs runs/*/ --out results
```

### ROS 2 桥接(已在 ROS 2 Humble 实机验证)

```bash
# 1. 构建桥接包
cd ros2_ws && colcon build --symlink-install --packages-select rl_nav_bridge

# 2. 启动(轮式差速策略;四足换 kinematics:=omni)
source install/setup.bash
ros2 launch rl_nav_bridge rl_planner.launch.py \
    policy_path:=/path/to/exports/ppo_diff.ts kinematics:=diff

# 3. 发一个目标(RViz 2D Goal Pose,或命令行)
ros2 topic pub -1 /goal_pose geometry_msgs/msg/PoseStamped \
  '{header: {frame_id: map}, pose: {position: {x: 2.0, y: 0.0}}}'
```

实测(合成 `/scan` + `/odom` 注入,目标 2 m 正前方):桥接节点输出 `cmd_vel.linear.x = 0.55`(满速趋近)、`angular.z ≈ -0.09`(微修正航向)——观测构造 → 策略推理 → 指令缩放全链路逐位对齐训练环境。复现脚本:`scripts/smoke_ros_bridge.sh`。

## 仓库布局

```
nav_rl/
├── envs/world.py      # 随机世界 + 向量化 raycast(12k+ fps)
├── envs/nav_env.py    # Gymnasium 环境(diff/omni 双运动学 + 域随机化)
├── train.py           # SB3 PPO/SAC/TD3 统一入口(算法超参内置)
├── evaluate.py        # held-out 评测(固定种子协议)
├── export_policy.py   # TorchScript/ONNX 导出
└── plots.py           # 曲线与对比图
ros2_ws/src/rl_nav_bridge/   # ROS 2 桥接节点(ament_python)
scripts/
├── run_all.sh         # On-policy 协议(PPO 用)
├── run_parallel.sh    # Off-policy 协议(SAC/TD3 用,双运动学并行)
└── smoke_ros_bridge.sh# ROS 桥接冒烟(合成传感器注入)
tests/test_env.py      # gymnasium checker / 确定性 / raycast 精度等 7 项
runs/                  # 6 个 run 的 config/monitor/eval 数据(真实)
exports/               # 6 个 TorchScript 策略 + 元数据
results/               # 曲线图 + summary.md
```

## 实验协议(可复现)

- **环境**:ray 16 / range 3 m / max_steps 400 / 随机世界 3–8 盒 / 激光噪声 σ=0.02 / 掉线 2% / 速度上限 ×[0.85,1.0]
- **PPO**:n_steps 2048 × 8 envs,batch 256,lr 3e-4,ent 0.005,600k 步
- **SAC/TD3**:buffer 300k,batch 256,lr 3e-4,200k 步;训练线程上限 4(小 MLP 多线程互相踩踏,实测限线程前 13 updates/s → 限后 380+/s)
- **评测**:100 回合 × 固定种子(10000+ep),deterministic 动作
- 三台主机各自执行同一入口 `scripts/run_all.sh / run_parallel.sh`,产物在 `runs/` 与 `logs/`

## 设计要点

- **一份代码,两类底盘**:diff 与 omni 共享观测/奖励/世界,只有动作语义不同——四足的 omni 动作域 (vx, vy, ω) 与 Spot/Go2 运控栈的 `/cmd_vel` 指令域一致,策略可直接被四足 RL 运控层消费。
- **部署即对齐**:桥接节点的观测构造与 `NavEnv._observe` 逐位一致(激光归一化、目标极坐标、速度归一化),避免"训练 90 分、部署 60 分"的观测漂移。
- **速度**:向量化 raycast + 线程上限,单环境 12k+ fps,PPO 600k 步 2 分钟——扫参友好。

## License

Apache-2.0。实验于 2026-12-06/07 在 wen01/wen02/wen03(Ubuntu 22.04,28 核)完成。
