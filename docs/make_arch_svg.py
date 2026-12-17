#!/usr/bin/env python3
"""生成 P0 架构图（纯 SVG，无依赖）。"""
W, H = 1180, 790
BG = "#0b1016"
INK = "#e8eef6"
SUB = "#8fa3b8"
DIM = "#7d8ea3"
LINE = "#2c3a4a"
CY, YE, PI = "#4cc9f0", "#ffd166", "#f72585"

out = []
def a(s): out.append(s)

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def text(x, y, s, size=13, fill=INK, anchor="start", weight=400, opacity=1.0):
    a(f'<text x="{x:.1f}" y="{y:.1f}" font-family="ui-sans-serif,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif" '
      f'font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" opacity="{opacity}">{esc(s)}</text>')

def box(x, y, w, h, title, sub, accent=LINE, rx=9):
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="#111a23" stroke="{accent}" stroke-width="1.4"/>')
    text(x + 16, y + 25, title, 14.5, INK, "start", 600)
    if sub:
        text(x + 16, y + 45, sub, 11.5, SUB, "start", 400)

def arrow(x1, y1, x2, y2, color=SUB, dash=None, width=1.4):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"'
      f' marker-end="url(#ah)"{d}/>')

a(f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg">')
a(f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
  f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{SUB}"/></marker></defs>')
a(f'<rect width="{W}" height="{H}" fill="{BG}"/>')

text(56, 54, "P0 架构：一个问题，五层，两种数据", 26, INK, "start", 600)
text(56, 84, "射门决策骨架  ·  one question: where, how fast, how much spin  ·  zero dependencies, pure Rust", 14, SUB)

# --- 依赖图 ---
text(56, 126, "crate 依赖（箭头 = 调用/使用）", 12.5, DIM, "start", 500)

box(232, 140, 300, 62, "cli · football-p0", "shot | map | sweep | all  ·  参数解析与装配", YE)
box(232, 246, 300, 62, "shotopt · 决策", "scan / solver / xg_of / sweep", CY)
box(76, 372, 236, 62, "ballistics · 物理", "RK4 轨迹 · 阻力 · 马格努斯", PI)
box(474, 372, 236, 62, "keeper · 对手", "反应 → 预判 → 可达集 → p_save", PI)
box(232, 472, 300, 62, "viz · 表达", "手写 SVG · 三张图", "#9b8cff")

arrow(382, 202, 382, 244)
arrow(330, 308, 194, 370)
arrow(430, 308, 592, 370)
# cli 直接调用 viz：从 cli 左侧绕到 viz 左侧
a(f'<path d="M 232 171 L 44 171 L 44 503 L 230 503" fill="none" stroke="{SUB}" stroke-width="1.4" marker-end="url(#ah)"/>')
text(60, 340, "cli 直接", 11.5, DIM, "start", 500)
text(60, 356, "调用 viz", 11.5, DIM, "start", 500)

# --- 数据契约 ---
text(760, 126, "两种数据契约", 12.5, DIM, "start", 500)
a(f'<rect x="756" y="140" width="368" height="188" rx="10" fill="#0f1720" stroke="{LINE}" stroke-width="1.2"/>')
text(776, 168, "Flight  —  一条轨迹", 14, CY, "start", 600)
text(776, 190, "samples: [(t, pos, vel)]   1–2 ms 采样", 11.5, SUB)
text(776, 208, "crossing: (x, z, t)         门线穿越点", 11.5, SUB)
text(776, 226, "ground_t: Option<f64>       落地时刻", 11.5, SUB)
text(776, 252, "Shot — 一次射门", 14, YE, "start", 600)
text(776, 272, "start, vel, spin_axis, spin_rate", 11.5, SUB)
text(776, 290, "出脚方向 (h, e) 由牛顿法反解得到", 11.5, SUB)
text(776, 316, "＝ 物理层和决策层之间唯一的接口", 11.5, PI, "start", 500)

a(f'<rect x="756" y="348" width="368" height="186" rx="10" fill="#0f1720" stroke="{LINE}" stroke-width="1.2"/>')
text(776, 376, "Cell  —  一个格子的答案", 14, YE, "start", 600)
text(776, 398, "aim_x, aim_z       目标落点", 11.5, SUB)
text(776, 416, "speed, spin        最好的踢法", 11.5, SUB)
text(776, 434, "xg                 成功概率", 11.5, SUB)
text(776, 452, "deception          门将被骗了多少米", 11.5, SUB)
text(776, 478, "Grid — 37 × 13 个 Cell，取 xg 最大", 12, INK, "start", 500)
text(776, 500, "16835 = 37×13×5×7 次完整评估（4 维搜索）", 11.5, SUB)

# --- 一格里的流水线 ---
text(56, 578, "一个格子里的五步", 12.5, DIM, "start", 500)
steps = [
    ("① 反解", "牛顿法 ≤14 次\n2×2 雅可比"),
    ("② 积分", "RK4, 1 ms\n阻力+马格努斯"),
    ("③ 门将", "反应 0.2 s\n+ 0.3 s 后才赌"),
    ("④ 概率", "on-target ×\n(1 − p_save)"),
    ("⑤ 取最大", "16835 个里\n选 xg 最高"),
]
sx = 56
for i, (t1, t2) in enumerate(steps):
    x = sx + i * 220
    a(f'<rect x="{x}" y="596" width="196" height="96" rx="10" fill="#111a23" stroke="{LINE}" stroke-width="1.2"/>')
    text(x + 14, 622, t1, 13.5, INK if i < 4 else YE, "start", 600)
    for k, ln in enumerate(t2.split("\n")):
        text(x + 14, 646 + k * 18, ln, 11.5, SUB)
    if i < 4:
        arrow(x + 198, 644, x + 218, 644)

text(56, 726, "所有物理量都是「可调假设」，不是物理常数：commit_lead=0.30 s、σ=0.045·d、可达 3.4 m/s×t + 0.55 m。"
     "P1 用 StatsBomb 的真实射门把这几行数字标定出来，接口一行都不用改。", 11.5, DIM)

a("</svg>")
open("/home/dasein/tools/football/docs/architecture.svg", "w").write("\n".join(out))
print("wrote docs/architecture.svg")
