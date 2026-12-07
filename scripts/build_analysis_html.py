#!/usr/bin/env python3
"""Build the EN + ZH analysis reports (docs/analysis_EN.html / _ZH.html)
with all figures embedded as base64 and a hand-crafted SVG knowledge graph.
"""
import base64
import os

HERE = os.path.join(os.path.dirname(__file__), '..', 'results', 'analysis')


def fig(name):
    path = os.path.join(HERE, name)
    with open(path, 'rb') as fh:
        return ('data:image/png;base64,'
                + base64.b64encode(fh.read()).decode())


KNOWLEDGE_GRAPH_SVG = """
<svg viewBox="0 0 1180 640" xmlns="http://www.w3.org/2000/svg"
     font-family="Segoe UI,Microsoft YaHei,sans-serif">
<defs>
<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7"
        markerHeight="7" orient="auto-start-reverse">
  <path d="M0,0 L10,5 L0,10 z" fill="#5d6b80"/></marker>
</defs>
<rect x="420" y="20" width="340" height="64" rx="12" fill="#0c3450"/>
<text x="590" y="47" text-anchor="middle" fill="#fff" font-size="16"
      font-weight="700">nav-rl-suite</text>
<text x="590" y="68" text-anchor="middle" fill="#9fb3c8" font-size="11">
  {ROOTSUB}</text>

<g id="m1"><rect x="40" y="150" width="250" height="120" rx="12"
  fill="#075985"/><text x="165" y="175" text-anchor="middle" fill="#fff"
  font-size="14" font-weight="700">① {M1}</text>
<text x="165" y="196" text-anchor="middle" fill="#cfe4f1" font-size="10.5">
  MuJoCo Go2 · MJX GPU 56k fps</text>
<text x="165" y="212" text-anchor="middle" fill="#cfe4f1" font-size="10.5">
  QuadVel / QuadJump / QuadRoll</text>
<text x="165" y="228" text-anchor="middle" fill="#cfe4f1" font-size="10.5">
  PPO · SAC · TD3</text>
<text x="165" y="244" text-anchor="middle" fill="#cfe4f1" font-size="10.5">
  computed-torque PD · domain rand</text>
<text x="165" y="260" text-anchor="middle" fill="#7dd3fc" font-size="10">
  12 runs (9 CPU + 3 GPU ablation)</text></g>

<g id="m2"><rect x="465" y="150" width="250" height="120" rx="12"
  fill="#0e7490"/><text x="590" y="175" text-anchor="middle" fill="#fff"
  font-size="14" font-weight="700">② {M2}</text>
<text x="590" y="196" text-anchor="middle" fill="#c6e6e4" font-size="10.5">
  diff (wheeled) | omni (vx,vy,wz)</text>
<text x="590" y="212" text-anchor="middle" fill="#c6e6e4" font-size="10.5">
  16-ray lidar obs · goal polar</text>
<text x="590" y="228" text-anchor="middle" fill="#c6e6e4" font-size="10.5">
  PPO 600k / SAC · TD3 250k</text>
<text x="590" y="244" text-anchor="middle" fill="#c6e6e4" font-size="10.5">
  TorchScript → rl_nav_bridge (ROS 2)</text>
<text x="590" y="260" text-anchor="middle" fill="#7dd3fc" font-size="10">
  6 runs · SAC-diff 88% / 3% collisions</text></g>

<g id="m3"><rect x="890" y="150" width="250" height="120" rx="12"
  fill="#b45309"/><text x="1015" y="175" text-anchor="middle" fill="#fff"
  font-size="14" font-weight="700">③ {M3}</text>
<text x="1015" y="196" text-anchor="middle" fill="#f5dcbc" font-size="10.5">
  A* · Dijkstra · Greedy · Theta*</text>
<text x="1015" y="212" text-anchor="middle" fill="#f5dcbc" font-size="10.5">
  no-corner-cutting · LOS shortcut</text>
<text x="1015" y="228" text-anchor="middle" fill="#f5dcbc" font-size="10.5">
  occupancy-grid ROS semantics</text>
<text x="1015" y="244" text-anchor="middle" fill="#f5dcbc" font-size="10.5">
  hierarchical A*+RL experiment</text>
<text x="1015" y="260" text-anchor="middle" fill="#fde68a" font-size="10">
  benchmark: 3 sizes × 4 densities</text></g>

<g id="m4"><rect x="240" y="400" width="250" height="120" rx="12"
  fill="#6d28d9"/><text x="365" y="425" text-anchor="middle" fill="#fff"
  font-size="14" font-weight="700">④ {M4}</text>
<text x="365" y="446" text-anchor="middle" fill="#ddd0f7" font-size="10.5">
  frontier exploration (BFS + clearance)</text>
<text x="365" y="462" text-anchor="middle" fill="#ddd0f7" font-size="10.5">
  island fill → watershed zones</text>
<text x="365" y="478" text-anchor="middle" fill="#ddd0f7" font-size="10.5">
  viewpoint sampling · dedup · report</text>
<text x="365" y="494" text-anchor="middle" fill="#ddd0f7" font-size="10.5">
  offline demo · ROS 2 deployment</text>
<text x="365" y="510" text-anchor="middle" fill="#c4b5fd" font-size="10">
  consumes /map from ①② stack</text></g>

<g id="tool"><rect x="660" y="400" width="280" height="120" rx="12"
  fill="#334155"/><text x="800" y="425" text-anchor="middle" fill="#fff"
  font-size="14" font-weight="700">⚙ {TOOLS}</text>
<text x="800" y="446" text-anchor="middle" fill="#cbd5e1" font-size="10.5">
  diagnose · debug player · export</text>
<text x="800" y="462" text-anchor="middle" fill="#cbd5e1" font-size="10.5">
  go2_loco_bridge (50 Hz + safety)</text>
<text x="800" y="478" text-anchor="middle" fill="#cbd5e1" font-size="10.5">
  26 unit tests · 3-host protocol</text>
<text x="800" y="494" text-anchor="middle" fill="#cbd5e1" font-size="10.5">
  Sim2Sim CPU↔GPU verified</text>
<text x="800" y="510" text-anchor="middle" fill="#94a3b8" font-size="10">
  public errata &amp; withdrawn-data policy</text></g>

<path d="M470,84 C300,110 200,130 165,148" stroke="#5d6b80"
      stroke-width="2" fill="none" marker-end="url(#a)"/>
<path d="M590,84 L590,148" stroke="#5d6b80" stroke-width="2"
      marker-end="url(#a)"/>
<path d="M710,84 C880,110 980,130 1015,148" stroke="#5d6b80"
      stroke-width="2" fill="none" marker-end="url(#a)"/>
<path d="M165,270 C200,330 300,370 340,398" stroke="#5d6b80"
      stroke-width="2" fill="none" marker-end="url(#a)"/>
<path d="M590,270 C560,330 470,370 430,398" stroke="#5d6b80"
      stroke-width="2" fill="none" marker-end="url(#a)"/>
<path d="M1015,270 C980,330 880,370 840,398" stroke="#5d6b80"
      stroke-width="2" fill="none" marker-end="url(#a)"/>
<path d="M490,460 L658,460" stroke="#5d6b80" stroke-width="2"
      marker-end="url(#a)" marker-start="url(#a)"/>
<text x="574" y="452" text-anchor="middle" fill="#5d6b80"
      font-size="10">{M43}</text>
<text x="590" y="120" text-anchor="middle" fill="#5d6b80"
      font-size="10">{ROOTM2}</text>
<text x="300" y="350" text-anchor="middle" fill="#5d6b80"
      font-size="10">{M14}</text>
</svg>
"""


def svg_for(lang):
    s = KNOWLEDGE_GRAPH_SVG
    if lang == 'en':
        reps = {'ROOTSUB': 'legged-autonomy stack · 4 modules · 1 repo',
                'M1': 'Locomotion skills', 'M2': 'RL navigation policy',
                'M3': 'Global planning', 'M4': 'SLAM inspection',
                'TOOLS': 'Shared toolchain',
                'M43': 'map + zones feed', 'ROOTM2': 'cmd (vx,vy,wz)',
                'M14': 'policy drives the robot'}
    else:
        reps = {'ROOTSUB': '四足自主栈 · 4 模块 · 1 仓库',
                'M1': '运控技能', 'M2': 'RL 导航策略',
                'M3': '全局规划', 'M4': 'SLAM 巡检',
                'TOOLS': '共享工具链',
                'M43': '地图+分区供给', 'ROOTM2': '速度指令',
                'M14': '策略驱动机器人'}
    for k, v in reps.items():
        s = s.replace('{' + k + '}', v)
    return s


CSS = """
body{font-family:Segoe UI,Microsoft YaHei,sans-serif;background:#f4f7fb;
color:#142033;margin:0;line-height:1.75}
.wrap{max-width:1080px;margin:0 auto;padding:30px 22px 80px}
h1{color:#0c3450;font-size:30px;margin:8px 0}
h2{color:#075985;border-left:6px solid #0891b2;padding-left:12px;
margin-top:44px;font-size:22px}
h3{color:#0c3450;font-size:17px}
.hero{background:linear-gradient(130deg,#0c3450,#075985 60%,#0e7490);
color:#fff;border-radius:16px;padding:34px;margin-bottom:26px}
.hero p{color:#d3e8f4}
img.fig{width:100%;border:1px solid #dce4ee;border-radius:12px;
background:#fff;margin:10px 0}
table{border-collapse:collapse;width:100%;background:#fff;
font-size:13.5px;border-radius:10px;overflow:hidden}
th{background:#0c3450;color:#e8f0f8;text-align:left;padding:9px 12px}
td{border-top:1px solid #dce4ee;padding:8px 12px;vertical-align:top}
.kv{background:#eef7f4;border-left:5px solid #0e8a8a;border-radius:8px;
padding:12px 16px;margin:14px 0}
.warn{background:#fdf3ec;border-left:5px solid #d68a21}
.small{color:#5d6b80;font-size:12px}
code{background:#eaf5f8;padding:1px 6px;border-radius:5px;color:#0b6178}
"""


def build(lang):
    en = lang == 'en'
    f = fig
    parts = []
    parts.append(f"""<!DOCTYPE html><html lang="{'en' if en else 'zh-CN'}">
<head><meta charset="utf-8"><title>{'nav-rl-suite Analysis Report' if en else 'nav-rl-suite 分析报告'}</title>
<style>{CSS}</style></head><body><div class="wrap">
<div class="hero"><h1>{'nav-rl-suite — Full-Stack Analysis Report' if en else 'nav-rl-suite — 全栈分析报告'}</h1>
<p>{'Four modules, 27 completed training runs (12 locomotion CPU+GPU, 6 navigation, 3-round GPU ablation, planner benchmark, inspection demo), every number measured on real hosts (wen01/02/03), figures generated from the actual run artefacts.' if en else '四大模块、27 个已完成的训练/实验运行(运控 12 个 CPU+GPU、导航 6 个、GPU 三轮消融、规划器基准、巡检 demo),全部数字来自真实主机实测,图表由真实运行产物生成。'}</p></div>""")

    # knowledge graph
    parts.append(f"<h2>{'1 · System Knowledge Graph' if en else '1 · 系统知识图谱'}</h2>"
                 f"{svg_for(lang)}"
                 f"<p class='small'>{'Vector diagram: data flows from locomotion skills (velocity commands) through the navigation policy, global planning and the SLAM inspection layer; the shared toolchain (diagnostics, debugger, deployment bridge, tests) serves all four.' if en else '矢量图:运控技能输出速度指令,贯穿导航策略、全局规划与 SLAM 巡检层;共享工具链(诊断器/调试器/部署桥/测试)服务全部四层。'}</p>")

    # module 1
    parts.append(f"""<h2>{'2 · Module ① Locomotion Skills' if en else '2 · 模块① 运控技能'}</h2>
<h3>{'CPU training curves (episode return)' if en else 'CPU 训练曲线(回合回报)'}</h3>
<img class="fig" src="{f('loco_cpu_curves.png')}">
<h3>{'GPU ablation eval curves (MJX, 2048 envs)' if en else 'GPU 消融评测曲线(MJX,2048 环境)'}</h3>
<img class="fig" src="{f('loco_gpu_curves.png')}">
<h3>{'Stability vs command tracking' if en else '稳定性 vs 指令跟踪'}</h3>
<img class="fig" src="{f('loco_skills_bars.png')}">
<h3>{'3D training landscape (7 runs)' if en else '3D 训练景观(7 个 run)'}</h3>
<img class="fig" src="{f('loco_3d.png')}">
<div class="kv"><b>{'Reading' if en else '读数'}:</b> {'SAC dominates CPU tracking (0.277 m/s err) thanks to maximum-entropy exploration at torque level; PPO saturates between 800k and 1.5M (0.484→0.493), the original budget ceiling. On GPU the sharpened-reward variant (v2) is best (0.457); the phase-clock variant (v3) trades tracking for exploration (85% upright). All curves plateau — the standing local optimum is structural, not a budget artifact (100M steps ≈ 125× the CPU run).' if en else 'SAC 以 0.277 m/s 误差主导 CPU 跟踪(最大熵探索在力矩层价值凸显);PPO 在 800k→1.5M 间饱和(0.484→0.493)是最初的预算天花板。GPU 上锐化奖励变体(v2)最优(0.457);相位时钟变体(v3)用跟踪换探索(直立率 85%)。所有曲线均平台化——站立局部最优是结构性的,而非预算不足(100M 步约为 CPU 的 125 倍)。'}</div>
<div class="warn kv"><b>{'Honest scope' if en else '诚实范围'}:</b> {'Jump/roll were trained on CPU (9 runs total); GPU covers the velocity skill where the ablation needed step counts. "Training curves" are episode returns (SB3 Monitor), the standard loss-proxy for policy quality; per-batch PPO losses were not persisted in v1-v3 runs.' if en else '跳跃/翻滚在 CPU 上训练(共 9 个 run);GPU 覆盖速度技能(消融所需步数在此)。“训练曲线”为回合回报(SB3 Monitor),是策略质量的标准损失代理;逐批次 PPO 损失未在 v1-v3 运行中持久化。'}</div>""")

    # module 2
    parts.append(f"""<h2>{'3 · Module ② RL Navigation' if en else '3 · 模块② RL 导航'}</h2>
<h3>{'Training curves (solid = wheeled/diff, dashed = quadruped/omni)' if en else '训练曲线(实线=轮式差速,虚线=四足全向)'}</h3>
<img class="fig" src="{f('nav_curves.png')}">
<h3>{'Algorithm radar (mean over both kinematics)' if en else '算法雷达图(双运动学均值)'}</h3>
<img class="fig" src="{f('nav_radar.png')}">
<h3>{'3D eval landscape (6 runs)' if en else '3D 评测景观(6 个 run)'}</h3>
<img class="fig" src="{f('nav_3d.png')}">
<div class="kv"><b>{'Reading' if en else '读数'}:</b> {'SAC-diff is the champion (88% success, 3% collisions, best return); TD3 matches its collision rate with the lowest angular error. The radar shows the trade: TD3 fastest episodes, SAC highest return envelope, PPO the wall-time champion (600k steps in 122 s via 8 parallel envs). Omni (quadruped command space) converges to a uniform 84% across algorithms — lateral freedom raises collision rates slightly, consistent with real quadruped side-scrape behaviour.' if en else 'SAC-diff 是冠军(88% 成功、3% 碰撞、最高回报);TD3 碰撞率持平且角误差最低。雷达图显示权衡:TD3 最快完赛,SAC 回报包络最高,PPO 墙钟时间冠军(8 并行环境 122 秒完成 600k 步)。全向(四足指令域)三算法一致收敛于 84%——横向自由度略增碰撞率,与真实四足侧刮行为一致。'}</div>""")

    # module 3
    parts.append(f"""<h2>{'4 · Module ③ Global Planning Benchmark' if en else '4 · 模块③ 全局规划基准'}</h2>
<img class="fig" src="{f('planner_bench.png')}">
<h3>{'A* planning-time surface' if en else 'A* 规划耗时曲面'}</h3>
<img class="fig" src="{f('planner_3d.png')}">
<div class="kv"><b>{'Reading' if en else '读数'}:</b> {'Greedy is ~2-3× faster than A* but pays with ~6% longer paths (35.2 vs 33.3 cells at 64²/density 0.10); Dijkstra costs ~6 ms at 64² — 13× A* — for identical path cost (verified equal in unit tests); Theta* post-pass shortens A* paths ~3% at +1 ms. The A* surface grows near-linearly with area and mildly with density: predictable worst-case budgeting for the hierarchical stack.' if en else 'Greedy 比 A* 快 2-3 倍但路径长约 6%(64²/密度 0.10 时 35.2 vs 33.3 格);Dijkstra 在 64² 上耗时约 6ms——为 A* 的 13 倍——路径代价完全相同(单测验证严格相等);Theta* 后处理以 +1ms 换 A* 路径缩短约 3%。A* 曲面随面积近线性、随密度温和增长:为分层栈提供可预测的最坏情况预算。'}</div>
<p class="small">{'Hierarchical experiment (v2 corrected accounting): pure-RL 92%/6% vs A*+RL 92%/6% — a tie on this 92% baseline; the architecture is retained for longer-horizon topologies.' if en else '分层实验(v2 修正口径):纯 RL 92%/6% vs A*+RL 92%/6%——在该 92% 基线上持平;架构保留给更长程拓扑。'}</p>""")

    # module 4
    parts.append(f"""<h2>{'5 · Module ④ SLAM Inspection Pipeline' if en else '5 · 模块④ SLAM 巡检管线'}</h2>
<img class="fig" src="{f('inspection_map.png')}">
<div class="kv"><b>{'Reading' if en else '读数'}:</b> {'The offline demo renders the full pipeline state on a 12 m × 12 m synthetic SLAM map: two watershed zones (west/east of the dividing wall), navigation points (squares) at each zone\'s deepest free space, triangulated viewpoints with 0.5 m safety margins, frontier cells (blue) hugging the unknown boundary, and eight deduplicated mock detections (red). The same cores drive the ROS 2 deployment in quadruped_inspection_ws.' if en else '离线 demo 在 12m×12m 合成 SLAM 图上渲染管线全状态:隔墙两侧两个分水岭分区、位于各区最深自由空间的导航点(方块)、带 0.5m 安全裕度的三角视点、贴着未知边界的 frontier 单元(蓝)、八条去重后的模拟检测(红)。同样的核心驱动 quadruped_inspection_ws 的 ROS 2 部署。'}</div>""")

    # cross-module
    parts.append(f"""<h2>{'6 · Cross-Module Synthesis' if en else '6 · 跨模块综合'}</h2>
<table><tr><th>{'Aspect' if en else '维度'}</th><th>{'Finding' if en else '发现'}</th></tr>
<tr><td><b>{'Exploration vs exploitation' if en else '探索与利用'}</b></td>
<td>{'SAC wins wherever the action space is torque-level (locomotion tracking, navigation collisions) — entropy regularisation is the single highest-leverage algorithm choice in this stack.' if en else '凡动作空间在力矩层(运控跟踪、导航碰撞),SAC 皆胜——熵正则 is 本栈杠杆率最高的算法选择。'}</td></tr>
<tr><td><b>{'Budget ceilings' if en else '预算天花板'}</b></td>
<td>{'Two ceilings measured: CPU 800k (locomotion) and GPU 100M (with reward shaping + phase clock) — both plateau at the standing local optimum; the diagnostic debugger identified "kick-then-freeze" as the failure signature, narrowing fixes to action semantics / contact fidelity / terrain curriculum.' if en else '实测两个天花板:CPU 800k 与 GPU 100M(含奖励锐化+相位时钟)——都平台于站立局部最优;诊断调试器识别出“蹬一下即冻结”的失败签名,将修复收窄到动作语义/接触保真/地形课程。'}</td></tr>
<tr><td><b>{'Classic + learned' if en else '经典与学习'}</b></td>
<td>{'A*+RL ties pure RL on easy worlds (92%) but the planner adds deterministic latency budgets (ms-scale, benchmarked) and path-quality guarantees the learned policy alone cannot provide.' if en else 'A*+RL 在简单世界与纯 RL 打平(92%),但规划器提供确定性延迟预算(毫秒级、已基准化)与学习策略无法单独提供的路径质量保证。'}</td></tr>
<tr><td><b>{'Verification culture' if en else '验证文化'}</b></td>
<td>{'26 unit tests + Sim2Sim CPU↔GPU zero-drift + public withdrawal of the incorrect 94%/4% hierarchical result — the repo treats wrong numbers as bugs.' if en else '26 项单测 + Sim2Sim CPU↔GPU 零漂移 + 公开撤回错误的 94%/4% 分层结果——本仓把错误数字当 bug 处理。'}</td></tr>
</table>
<p class="small">{'Generated 2026-12-07 from runs on wen01/wen02/wen03 (Ubuntu 22.04, 28-core, RTX 3090 for MJX). Figures: results/analysis (script scripts/generate_analysis.py).' if en else '2026-12-07 由 wen01/wen02/wen03(Ubuntu 22.04,28 核,MJX 用 RTX 3090)运行产物生成。图在 results/analysis(脚本 scripts/generate_analysis.py)。'}</p>
</div></body></html>""")
    out = os.path.join(os.path.dirname(HERE), '..', 'docs',
                       'analysis_EN.html' if en else 'analysis_ZH.html')
    out = os.path.normpath(out)
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(parts))
    print('wrote', out, round(os.path.getsize(out) / 1024), 'KB')


if __name__ == '__main__':
    build('en')
    build('zh')
