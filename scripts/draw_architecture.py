#!/usr/bin/env python3
"""Generate docs/architecture.svg — the README knowledge-graph figure.

Code-drawn vector diagram (no raster): the four stacked modules, the
left command-flow rail (inspection goals -> global plan -> RL policy ->
locomotion), the SLAM map bus, and the shared toolchain sidebar.
"""
import os

W, H = 1150, 860
FONT = "Segoe UI, Microsoft YaHei, PingFang SC, sans-serif"

LAYERS = [
    ("①", "locomotion 运控技能层", "#075985",
     ["MuJoCo + Unitree Go2(资产随仓离线,MJX GPU 56k fps)",
      "QuadVel 前进/后退/转向 · QuadJump 腾空 · QuadRoll 翻滚",
      "200 Hz 物理 / 50 Hz 策略 / 计算力矩 PD / 域随机化",
      "12 runs:CPU 9 + GPU 消融 3(SAC-CPU 0.277 m/s 最优)"]),
    ("②", "navigation 导航策略层", "#0e7490",
     ["Gymnasium:diff(差速轮式)| omni(四足 vx,vy,ω 指令域)",
      "16 线激光 + 目标极坐标观测 · 域随机化三件套",
      "PPO / SAC / TD3 → TorchScript 导出",
      "6 runs:SAC-diff 88% 成功 / 3% 碰撞;PPO 600k 仅 122 s"]),
    ("③", "planners 全局规划层", "#b45309",
     ["A* / Dijkstra / Greedy + Theta* 视线捷径(禁切角)",
      "占据栅格 ROS 语义 · 最优性/无切角单测",
      "分层实验(v2 口径):A*+RL 92%/6% = 纯 RL 92%/6%",
      "基准:4 规划器 × 3 规模 × 4 密度,Greedy 快 2-3×"]),
    ("④", "inspection SLAM 巡检层", "#6d28d9",
     ["frontier 探索(BFS 聚类 + 清距目标)→ 分水岭分区",
      "视点采样(安全裕度)· 跨视角去重(0.6 m)· 报告",
      "离线 demo 零 ROS 依赖;ROS 2 部署见 quadruped_inspection_ws",
      "实测:2 分区 / 3 视点 / 8 去重检测 / Markdown 报告"]),
]

TOOLBOX = [
    ("训练", "PPO · SAC · TD3(CPU)· MJX GPU 批量"),
    ("环境", "Gymnasium envs · Go2 MJCF/meshes 离线资产"),
    ("调试", "diagnose 诊断器 · 交互调试器 · 导出链"),
    ("部署", "rl_nav_bridge(ROS 2 实测)· go2_loco_bridge"),
    ("质量", "26 单测 · Sim2Sim 零漂移 · 公开勘误"),
]


def esc(s):
    return (s.replace('&', '&amp;').replace('<', '&lt;')
            .replace('>', '&gt;'))


def layer_card(idx, y):
    num, title, color, lines = LAYERS[idx]
    x, w, h = 128, 640, 148
    parts = [f'<g id="L{idx}">']
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" '
        f'fill="{color}"/>')
    parts.append(
        f'<rect x="{x}" y="{y}" width="8" height="{h}" rx="4" '
        f'fill="rgba(255,255,255,.35)"/>')
    parts.append(
        f'<text x="{x + 26}" y="{y + 30}" fill="#fff" font-size="16" '
        f'font-weight="700" font-family="{FONT}">{num} {esc(title)}</text>')
    for i, line in enumerate(lines):
        alpha = '#ffffff' if i == 0 else 'rgba(255,255,255,.82)'
        weight = '600' if i == 0 else '400'
        parts.append(
            f'<text x="{x + 26}" y="{y + 54 + i * 23}" fill="{alpha}" '
            f'font-size="12" font-weight="{weight}" '
            f'font-family="{FONT}">{esc(line)}</text>')
    parts.append('</g>')
    return '\n'.join(parts)


def flow_arrow(y_from, y_to, label):
    """Left-rail upward command-flow arrow between layers."""
    return f'''
<path d="M96,{y_from} L96,{y_to}" stroke="#be3455" stroke-width="3.5"
      marker-end="url(#fa)"/>
<rect x="18" y="{(y_from + y_to) / 2 - 13}" width="86" height="26" rx="7"
      fill="#fff0f0" stroke="#be3455"/>
<text x="61" y="{(y_from + y_to) / 2 + 5}" text-anchor="middle"
      fill="#b34242" font-size="10.5" font-weight="700"
      font-family="{FONT}">{esc(label)}</text>'''


def main():
    top, lh, gap = 128, 148, 24
    ys = [top + i * (lh + gap) for i in range(4)]

    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
         f'font-family="{FONT}">',
         f'<defs>',
         f'<marker id="fa" viewBox="0 0 10 10" refX="8" refY="5" '
         f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="#be3455"/></marker>',
         f'<marker id="ga" viewBox="0 0 10 10" refX="8" refY="5" '
         f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="#5d6b80"/></marker>',
         f'</defs>']

    s.append(f'<rect width="{W}" height="{H}" fill="#f4f7fb"/>')
    # faint grid
    for gx in range(0, W, 50):
        s.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="{H}" '
                 f'stroke="#e3eaf2" stroke-width="1"/>')
    for gy in range(0, H, 50):
        s.append(f'<line x1="0" y1="{gy}" x2="{W}" y2="{gy}" '
                 f'stroke="#e3eaf2" stroke-width="1"/>')

    # header
    s.append(f'<rect x="128" y="20" width="640" height="72" rx="14" '
             f'fill="#0c3450"/>')
    s.append(f'<text x="448" y="50" text-anchor="middle" fill="#fff" '
             f'font-size="21" font-weight="800">nav-rl-suite</text>')
    s.append(f'<text x="448" y="74" text-anchor="middle" fill="#9fb3c8" '
             f'font-size="12">四足自主导航全栈 · 4 模块 · 27 实测 runs · '
             f'单仓单源</text>')

    # layers
    for i, y in enumerate(ys):
        s.append(layer_card(i, y))

    # left command-flow rail (bottom-up)
    s.append(flow_arrow(ys[3], ys[2] + lh + 8, '巡检目标'))
    s.append(flow_arrow(ys[2], ys[1] + lh + 8, 'A* 航点'))
    s.append(flow_arrow(ys[1], ys[0] + lh + 8, 'cmd_vel'))
    # output chip under ①
    s.append(f'<path d="M96,{ys[0] + lh + 8} L96,{ys[0] + lh + 8}" />')
    s.append(f'<rect x="18" y="{ys[0] + lh + 34}" width="156" height="30" '
             f'rx="8" fill="#0c3450"/>')
    s.append(f'<text x="96" y="{ys[0] + lh + 54}" text-anchor="middle" '
             f'fill="#fff" font-size="11" font-weight="700">'
             f'Go2 关节目标 50 Hz</text>')
    s.append(f'<path d="M96,{ys[0] + lh + 8} L96,{ys[0] + lh + 32}" '
             f'stroke="#be3455" stroke-width="3.5" marker-end="url(#fa)"/>')

    # SLAM map bus (right of layers, feeding ③ and ④)
    bus_x = 800
    s.append(f'<rect x="{bus_x - 4}" y="{ys[3] - 6}" width="8" '
             f'height="{ys[1] + lh + 6 - (ys[3] - 6)}" rx="4" '
             f'fill="#5d6b80" opacity=".35"/>')
    s.append(f'<rect x="{bus_x - 62}" y="{ys[3] - 44}" width="124" '
             f'height="32" rx="8" fill="#eef4fa" stroke="#5d6b80"/>')
    s.append(f'<text x="{bus_x}" y="{ys[3] - 23}" text-anchor="middle" '
             f'fill="#334155" font-size="11" font-weight="700">'
             f'SLAM /map 总线</text>')
    for ty in (ys[3] + lh / 2, ys[2] + lh / 2):
        s.append(f'<path d="M{bus_x - 4},{ty} L{bus_x - 36},{ty}" '
                 f'stroke="#5d6b80" stroke-width="2.5" '
                 f'marker-end="url(#ga)"/>')

    # toolchain sidebar
    tx, tw = 838, 288
    s.append(f'<rect x="{tx}" y="128" width="{tw}" height="500" rx="14" '
             f'fill="#334155"/>')
    s.append(f'<text x="{tx + tw / 2}" y="158" text-anchor="middle" '
             f'fill="#fff" font-size="15" font-weight="700">'
             f'⚙ 共享工具链</text>')
    s.append(f'<text x="{tx + tw / 2}" y="177" text-anchor="middle" '
             f'fill="#94a3b8" font-size="10.5">服务全部四层</text>')
    for i, (name, desc) in enumerate(TOOLBOX):
        cy = 208 + i * 86
        s.append(f'<rect x="{tx + 18}" y="{cy}" width="{tw - 36}" '
                 f'height="70" rx="10" fill="rgba(255,255,255,.07)"/>')
        s.append(f'<text x="{tx + 32}" y="{cy + 26}" fill="#7dd3fc" '
                 f'font-size="12" font-weight="700">{esc(name)}</text>')
        # wrap desc at ~22 CJK chars
        line, lines = '', []
        for ch in desc:
            line += ch
            if len(line) >= 24:
                lines.append(line)
                line = ''
        lines.append(line)
        for j, ln in enumerate(lines[:2]):
            s.append(f'<text x="{tx + 32}" y="{cy + 46 + j * 17}" '
                     f'fill="#cbd5e1" font-size="10.5" '
                     f'font-family="{FONT}">{esc(ln)}</text>')
    # dashed connectors toolchain -> layers
    for i, y in enumerate(ys):
        mid = y + 74 if i != 4 else y
        s.append(f'<path d="M{tx},{mid} L790,{mid}" stroke="#94a3b8" '
                 f'stroke-width="1.5" stroke-dasharray="5,4" opacity=".5"/>')

    s.append(f'<text x="{W / 2}" y="{H - 18}" text-anchor="middle" '
             f'fill="#5d6b80" font-size="10.5">代码生成:'
             f'scripts/draw_architecture.py · 红色=指令流 /map 总线=环境输'
             f'入 / 虚线=工具支撑 · 2026-12-07</text>')
    s.append('</svg>')

    out = os.path.join(os.path.dirname(__file__), '..', 'docs',
                       'architecture.svg')
    out = os.path.normpath(out)
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(s))
    print('wrote', out, round(os.path.getsize(out) / 1024, 1), 'KB')


if __name__ == '__main__':
    main()
