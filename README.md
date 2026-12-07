# nav-rl-suite

**One repository, the whole legged-autonomy stack: quadruped locomotion skills (MuJoCo Go2) × RL navigation (PPO/SAC/TD3, wheeled & legged) × A\* global planning × SLAM-map inspection — with real three-host experiment results.**

四足自主导航"大而全"单仓工程,四个模块层层堆叠、共享同一套评测与部署哲学:

![nav-rl-suite architecture](docs/architecture.svg)

*(矢量知识图谱,由 `scripts/draw_architecture.py` 代码生成;红色=指令流 / 灰总线=/map 环境输入 / 虚线=工具支撑)*

![ci](https://github.com/aitachi/nav-rl-suite/actions/workflows/ci.yml/badge.svg)
![license](https://img.shields.io/badge/license-Apache--2.0-blue)
![python](https://img.shields.io/badge/python-3.10+-blue)
![ros](https://img.shields.io/badge/ROS%202-Humble%20tested-225777)
![mujoco](https://img.shields.io/badge/MuJoCo-3.17-9cf)

---

## 模块一:四足运控技能(MuJoCo + Go2,CPU/GPU 双管线)

**管线链**:`assets/unitree_go2`(MJCF+meshes 离线)→ `nav_rl/locomotion/quad_base`(200Hz 物理 / 50Hz 策略 / 域随机化)→ `train.py --task vel|jump|roll`(PPO/SAC/TD3)或 `train_mjx.py`(2048 并行)→ `diagnose.py` 五项体检 → `export_policy.py` TorchScript 导出 → `go2_loco_bridge`(50Hz 安全护栏)→ Go2 实机。

- **资产**:Unitree Go2 MJCF + meshes 入仓(`assets/unitree_go2`,menagerie,BSD-3 + Unitree 许可),离线机器零下载。
- **控制栈对齐真实部署**:物理 200Hz / 策略 50Hz(decimation 4)、动作=12 关节位置偏移、计算力矩 PD(Kp60/Kd2,力矩限幅取 MJCF ctrlrange)、45 维观测(角速度+重力投影+关节位置/速度+上步动作+指令)。
- **三技能**:QuadVel(指令带**显式后退带** -0.8~-0.15 m/s,每 5s 重采样)、QuadJump(1.2s 短局,奖励腾空最高点)、QuadRoll(2.5s,奖励绕体轴累计旋转,≥2π 加成)。
- **域随机化**:质量 ×0.9–1.1、地面摩擦 0.4–1.0、初始姿态噪声。

**一键复验 demo**(零 ROS / 零 GPU,对已训练 run 做上机前五项体检):

```bash
python -m nav_rl.locomotion.diagnose --run runs/sac_quad_vel
# 输出: upright_rate / height_mean / action_smoothness /
#       limit_hits_total / terminations(逐项 JSON)
#       + --json-out results/diagnose_sac_quad_vel.json 报告落盘
```

实测样例:sac_quad_vel → 直立 100% / 站高 0.256 m / 零限位命中 / 零 fall,线速度跟踪误差 **0.277 m/s**(9 run 最优)。

**三机实测(20 回合 held-out,统一种子)**:

| run | 算法 | 直立率 | 站高 (m) | **线速度跟踪误差** | 角速度误差 | 腾空 (cm) | 翻滚 (°) |
|-----|------|--------|----------|-------------------|-----------|-----------|----------|
| ppo_quad_vel | PPO 800k CPU | 100% | 0.248 | 0.484 m/s | 0.50 rad/s | — | — |
| ppo_quad_vel_1p5m | PPO 1.5M CPU | 100% | 0.243 | 0.493 m/s | 0.47 rad/s | — | — |
| **sac_quad_vel** | **SAC 300k CPU** | 100% | **0.256** | **0.277 m/s** | 0.37 rad/s | — | — |
| td3_quad_vel | TD3 300k CPU | 100% | 0.239 | 0.500 m/s | **0.33 rad/s** | — | — |
| ppo/sac/td3_quad_jump | 各 150–250k | — | — | — | — | 0 | — |
| ppo/sac/td3_quad_roll | 各 200–300k | — | — | — | — | — | 2.4–3.3 |

**GPU 三轮消融(MuJoCo MJX @ wen01 RTX3090,2048 并行环境,GPU 占用 90%,56,500 fps=CPU 的 300×)**:

| run | 配方 | 步数 | 线速误差 | 直立率 | 训练耗时 |
|-----|------|------|----------|--------|----------|
| ppo_mjx_vel_s1 | 基线奖励 | 50M | 0.475 m/s | 100% | 15 min |
| **ppo_mjx_vel_v2** | **锐化跟踪(3.0×)+低存活奖** | 100M | **0.457 m/s** | 90% | 29 min |
| ppo_mjx_vel_v3 | +3Hz 相位时钟(legged_gym 配方) | 100M | 0.466 m/s | 85% | 29 min |

**关键实证(诚实)**:预算 125×(800k→100M)+奖励锐化+相位时钟仍困于站桩局部最优——但 Sim2Sim 诊断(调试器遥测)揭示 v2 策略实为"**蹬一下再僵直**":给 cmd 0.5 后前 50 步真实速度 0.66→0.52 m/s(超指令冲量),随后动作完全冻结。**突破方向已收窄**:①动作语义从位置偏移改为绝对关节角+更高 PD 增益;②MJX 求解器接触精度(pyramidal cone/iterations=1)不足以支撑连续步态;③加地形课程。GPU 管道(环境+适配器+56k fps)本身即产出——换配方即插即跑。

**Sim2Sim 验证**:GPU 训练的 v2 模型在 CPU MuJoCo 环境零漂移运行(站高/限位/终止行为一致)——跨物理后端迁移成立,`diagnose.py` 与调试器全链路可用。

## 模块二:RL 导航(核心成果,PPO/SAC/TD3 × 双运动学)

**管线链**:`nav_rl/envs`(差速/全向双运动学 + 域随机化 + 向量化 raycast 激光)→ `train.py --task nav`(统一入口,100k 步)→ `evaluate.py` 100 回合 held-out(固定种子)→ `export_policy.py` TorchScript 导出 → `rl_nav_bridge`(ROS 2 Humble:/scan + /goal_pose + /odom → /cmd_vel @20Hz)。

**一键复验 demo**(零 ROS,加载已训练 run 直接评测):

```bash
python -m nav_rl.evaluate --run runs/sac_diff
# 输出: success_rate / collision_rate / avg_steps / avg_path_efficiency
#       + runs/sac_diff/eval_metrics.json 落盘
python -m nav_rl.evaluate --runs runs/ppo_diff runs/sac_diff runs/td3_diff \
                          runs/ppo_omni runs/sac_omni runs/td3_omni
# 输出: 6 run 对照汇总表(success / coll / steps / eff)
```

实测样例:sac_diff → 成功率 **88%** / 碰撞率 **3%**(6 run 双最优),ppo_diff 训练仅 122 s;全表见下。

在 3 台 Ubuntu 22.04 / 28 核主机(wen01/02/03)并行训练评测,6 个 run,统一 100 回合 held-out(固定种子):

| run | 算法 | 运动学 | **成功率** | 碰撞率 | 超时率 | 平均步数 | 路径效率 | 训练耗时 |
|-----|------|--------|-----------|--------|--------|----------|----------|----------|
| ppo_diff | PPO | 差速(轮式) | 85% | 8% | 7% | 140.7 | 0.996 | **122 s** |
| ppo_omni | PPO | 全向(四足) | 84% | 10% | 6% | 140.2 | 0.968 | 124 s |
| sac_diff | SAC | 差速(轮式) | **88%** | **3%** | 9% | 153.9 | 0.962 | 927 s |
| sac_omni | SAC | 全向(四足) | 84% | 11% | 5% | 144.0 | 0.935 | 931 s |
| td3_diff | TD3 | 差速(轮式) | 85% | **3%** | 12% | 160.4 | 0.964 | 858 s |
| td3_omni | TD3 | 全向(四足) | 84% | 12% | 4% | 127.2 | 0.920 | 849 s |

![learning curves](results/learning_curves.png)

**部署链**:TorchScript 导出 → `rl_nav_bridge` ROS 2 节点(/scan、/goal_pose、/odom → /cmd_vel,20Hz,观测与训练逐位对齐)——已在 **ROS 2 Humble 实机冒烟通过**(目标 2 m 正前方 → cmd_vel 0.55 m/s 满速趋近)。复现:`scripts/smoke_ros_bridge.sh`。

## 模块三:A* 全局规划 + 分层导航对照(规划器族 + 终局口径实验)

**管线链**:`nav_rl/planners`(A*-octile / Dijkstra / Greedy / Theta*-LOS)→ 回归测试套件(26 项中的规划器与分层单测)→ `hierarchical_eval.py`(A* 全局航点 + RL 局部 vs 纯 RL,50 世界 × 固定种子,终局判据)→ `results/hierarchical_ppo.json`。

**一键复验 demo**(零训练 / 零 GPU,纯 numpy 即可跑规划器测试套件):

```bash
python -m pytest tests/test_planners.py tests/test_hierarchical.py -q
# 输出: A*≡Dijkstra 代价严格相等 / Theta* 不长于 A* /
#       对角禁切角回归 / 越界与撞墙返回 None / 分层终局口径单测
python -m nav_rl.planners.hierarchical_eval --run runs/ppo_diff
# 输出: pure-rl 与 astar+rl 的 success / collision / timeout / eff
#       + results/hierarchical.json 落盘
```

`nav_rl/planners`:A*(octile 启发)/ Dijkstra / Greedy / Theta*-视线捷径,占据栅格语义与 ROS 一致;v2 修复:**对角步须两正交邻格皆自由**(禁斜穿障碍夹缝)、**堆元组保留 g 槽位** (f, tie, g, r, c)。

**分层导航对照实验**(`nav_rl/planners/hierarchical_eval.py`,wen01,50 世界 × 固定种子;**v2 修正口径**:最终成功以最终目标距离判定,到达中间航点不计数——v1 的 94%/4% 系统计错误已撤回):

| 方案 | 成功率 | 碰撞率 | 超时率 | 路径效率 |
|------|--------|--------|--------|----------|
| 纯 RL(goal-conditioned) | 92% | 6% | 2% | 0.984 |
| A* 全局航点 + RL 局部 | 92% | 6% | 2% | 0.983 |

读数:在 92% 的强基线上,当前世界里 **A* 分层不带来增益**(两者持平)——诚实结论;分层架构的价值预期在更长程/更复杂拓扑(多房、窄廊、动态障碍)中体现,该假设留作后续实验。

## 运控调试与部署闭环(模块一的实机延伸链路)

**管线链**:`diagnose.py`(五项体检)→ `scripts/debug_quad_policy`(交互单步)→ `export_policy.py`(TorchScript+关节序元数据)→ `go2_loco_bridge`(看门狗/跌倒护栏/上电混合)→ Go2 实机(手册第八节清单)。详见 **`docs/locomotion_debug_guide.md`**(八步:训练→评测→诊断→单步调试→导出→桥接联调→Sim2Sim→上机)。

**一键复验 demo**(零 ROS,MuJoCo 中注入指令逐步遥测):

```bash
python -m scripts.debug_quad_policy --run runs/ppo_quad_vel
# 会话内: cmd 0.4 0 0   → 注入线速度指令
# 遥测:   z/cmd vs act / |a| / da / limit_hits / FELL 逐步打印
```

- **诊断器** `python -m nav_rl.locomotion.diagnose --run <run>`:直立率/高度/平滑度/关节限位命中/终止原因——上机前必查的五项(实测 ppo_quad_vel:直立 100%、零限位、零 fall)。
- **交互调试器** `python -m scripts.debug_quad_policy --run <run>`:MuJoCo 中注入指令(`cmd 0.4 0 0`)、逐步遥测(z/cmd vs act/|a|/da/limit_hits/FELL)。
- **导出** `export_policy` 已支持 quad 任务(元数据含 `q_ref = home + 0.25*action @50Hz` 与关节序)。
- **Go2 部署桥** `ros2_ws/src/go2_loco_bridge`:/joint_states + /imu/data + /go2/cmd → 50Hz 策略 → /go2/joint_cmd(供 unitree_sdk2 转发);内置看门狗/跌倒护栏/上电混合,**上机清单见手册第八节**。

## 模块四:SLAM 巡检(离线管线 + ROS 部署)

**管线链**:`nav_rl/inspection`(frontier BFS 聚类 → 距离变换+分水岭分区 → 视点采样)+ `nav_rl/perception`(跨视角检测去重)→ Markdown/JSON 任务报告 → ROS 2 全栈部署(SLAM Toolbox / Nav2 / 状态机,配套工作区)。

`nav_rl/inspection` 从 ROS 2 工作区(quadruped_inspection_ws)移植的纯核:frontier 探索(BFS 聚类+清距目标选择)、分区(孤岛填充+距离变换+分水岭)、视点采样、跨视角去重、Markdown/JSON 报告。

**离线端到端 demo**(零 ROS 依赖,任何机器可跑):

```bash
python -m nav_rl.inspection.demo
# 输出: unknown_ratio / frontier 数 / 分区数 / 视点数 / 去重检测数
#       + results/inspection_demo/mission_*/mission_report.md
```

实测样例:12m×12m 合成 SLAM 图 → 2 frontier 簇 → 2 分区 → 3 视点 → 8 条去重检测 → 报告落盘。ROS 2 全栈部署(SLAM Toolbox/Nav2/状态机)见配套工作区。

## 快速开始

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
pip install mujoco opencv-python-headless   # locomotion / inspection 模块

# 导航(核心)
.venv/bin/python -m nav_rl.train --algo sac --task nav --kinematics diff
# 运控技能(CPU)
.venv/bin/python -m nav_rl.train --algo ppo --task vel   # jump / roll 同理
# 运控技能(GPU,MJX 批量,56k fps)
pip install "jax[cuda12]" mujoco-mjx
python -m train_mjx --num-envs 2048 --steps 100000000
# 分层对照
.venv/bin/python -m nav_rl.planners.hierarchical_eval --run runs/ppo_diff
# 一键复验:导航评测 / 运控体检(加载已训练 run)
.venv/bin/python -m nav_rl.evaluate --run runs/sac_diff
.venv/bin/python -m nav_rl.locomotion.diagnose --run runs/sac_quad_vel
# 巡检 demo
.venv/bin/python -m nav_rl.inspection.demo
# 测试(26 项)
.venv/bin/python -m pytest tests/ -q
```

## 仓库布局

```
nav_rl/
├── envs/            # 导航环境(双运动学 + 域随机化 + 向量化 raycast)
├── locomotion/      # 四足运控:CPU(quad_base/tasks)+ GPU(quad_mjx)+ 评测/诊断器
├── planners/        # A*/Dijkstra/Greedy/Theta* + 分层导航实验
├── inspection/      # frontier/分区/视点/报告巡检核 + 离线 demo
├── perception/      # 跨视角检测去重核
├── train.py         # 统一入口:--task nav|vel|jump|roll --algo ppo|sac|td3
├── train_mjx.py     # GPU 批量训练(MJXVecEnv + PPO,2048 环境)
├── evaluate.py / export_policy.py / plots.py
ros2_ws/src/rl_nav_bridge/      # 导航 ROS 2 桥接(Humble 实测)
ros2_ws/src/go2_loco_bridge/    # Go2 低层运控部署桥(50Hz+安全护栏)
assets/unitree_go2/             # Go2 MJCF+meshes(离线自带,含 MJX 变体)
scripts/                        # 三机协议 + ROS 冒烟 + 调试器
tests/                          # 26 项单元测试
runs/ exports/ results/         # 真实实验产物
docs/architecture.svg           # README 知识图谱(代码生成)
docs/analysis_EN|ZH.html       # 双语全栈分析报告(10 图自包含)
docs/locomotion_debug_guide.md  # 八步调试部署手册
```

## 工程注记(踩坑沉淀)

- **远程后台必须 `setsid`**:ssh 会话关闭会连带杀死 nohup 链的子进程。
- **小 MLP 必须限线程**:`torch.set_num_threads(4)`,28 核默认互踩(实测 13 → 380+ updates/s)。
- **MuJoCo 质量随机化要用副本基线**:`model.body_mass[:] = None` 会被 numpy 广播成 NaN(本仓用构造期快照修复)。
- **SubprocVecEnv 传 thunk 不传实体 env**(MjModel 不可 pickle)。
- **A* 堆元组要保留 g 值槽位**:(f, tie, g, r, c) 五元组,否则弹出的 tie 计数会冒充 g。
- **A* 禁止切角**:对角步要求两正交邻格皆自由,否则斜穿障碍夹缝(v2 修复)。
- **奖励正则先算增量再更新 prev**:顺序颠倒会让平滑惩罚恒零(v2 修复)。
- **评测口径以最终目标为准**:多段任务里"到达中间航点"绝不能计为成功(v2 修复,撤回 v1 分层数据)。

## License

Apache-2.0(Go2 资产遵循 assets/unitree_go2/LICENSE)。实验于 2026-12-06/07 在 wen01/wen02/wen03(Ubuntu 22.04,28 核)完成。
