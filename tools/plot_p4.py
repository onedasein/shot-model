#!/usr/bin/env python3
"""把 P4 训练日志画成 SVG（无第三方依赖）。"""
import re, sys

LOG = sys.argv[1] if len(sys.argv) > 1 else 'out/p4_ft_train.log'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'out/p4_curve.svg'
TITLE = sys.argv[3] if len(sys.argv) > 3 else '{TITLE}'
SUB = sys.argv[4] if len(sys.argv) > 4 else '{SUB}'

rows = []
pat = re.compile(r'iter\s+(\d+)\s+pol\s+(\S+)\s+vf\s+(\S+)\s+ent\s+(\S+)\s+goals\s+(\S+)\s+\|r\|\s+(\S+)\s+过人\s+(\S+)%\s+射门\s+(\S+)')
for line in open(LOG, encoding='utf-8', errors='ignore'):
    m = pat.search(line)
    if m:
        rows.append(dict(it=int(m.group(1)), ent=float(m.group(4)), goals=float(m.group(5)),
                         beat=float(m.group(7)), shots=float(m.group(8))))
if not rows:
    print('no data'); sys.exit(1)

W, H = 1100, 640
L, R, T, B = 90, 96, 112, 90
pw, ph = W - L - R, H - T - B
x0, x1 = rows[0]['it'], rows[-1]['it']
def sx(v): return L + (v - x0) / max(1, x1 - x0) * pw
def series(vals, lo, hi):
    pts = [(sx(r['it']), T + ph - (v - lo) / (hi - lo) * ph) for r, v in zip(rows, vals)]
    return ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)

WIN = 21
def smooth(key, w=WIN):
    out = []
    for i in range(len(rows)):
        lo = max(0, i - w // 2)
        hi = min(len(rows), i + w // 2 + 1)
        out.append(sum(r[key] for r in rows[lo:hi]) / (hi - lo))
    return out
sm_beat = smooth('beat'); sm_goals = smooth('goals'); sm_ent = smooth('ent')
beat_hi = max(20.0, max(sm_beat) * 1.25)
g_hi = max(0.5, max(sm_goals) * 1.25)
ent_lo, ent_hi = 1.9, 2.9

p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
     f'<rect width="{W}" height="{H}" fill="#0d1117"/>',
     f'<text x="{L}" y="44" fill="#e8eef6" font-size="23" font-weight="700" font-family="ui-sans-serif,system-ui">{TITLE}</text>',
     f'<text x="{L}" y="70" fill="#8b98a9" font-size="13" font-family="ui-sans-serif,system-ui">'
     f'{SUB} · {rows[-1]["it"]} 次迭代 · 每次 16 个并行回合</text>']
for k in range(5):
    y = T + ph * k / 4
    p.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+pw}" y2="{y:.1f}" stroke="#1c2430" stroke-width="1"/>')
p.append(f'<polyline points="{series(sm_beat, 0, beat_hi)}" fill="none" stroke="#4cc9f0" stroke-width="2.6" stroke-linejoin="round"/>')
p.append(f'<polyline points="{series(sm_goals, 0, g_hi)}" fill="none" stroke="#f72585" stroke-width="2.0" stroke-linejoin="round"/>')
p.append(f'<polyline points="{series(sm_ent, ent_lo, ent_hi)}" fill="none" stroke="#f9c74f" stroke-width="1.5" stroke-dasharray="5 4" stroke-linejoin="round"/>')
p.append(f'<text x="{L}" y="{T-18}" fill="#4cc9f0" font-size="14" font-family="ui-sans-serif">过人率 %</text>')
p.append(f'<text x="{L+110}" y="{T-18}" fill="#f72585" font-size="14" font-family="ui-sans-serif">场均进球</text>')
p.append(f'<text x="{L+230}" y="{T-18}" fill="#f9c74f" font-size="14" font-family="ui-sans-serif">策略熵（右轴，越高越随机）</text>')
p.append(f'<text x="{L+520}" y="{T-18}" fill="#6b7787" font-size="12" font-family="ui-sans-serif">曲线为 {WIN} 代滑动平均</text>')
for k in range(5):
    y = T + ph * k / 4
    p.append(f'<text x="{L-12}" y="{y+4:.1f}" fill="#4cc9f0" font-size="12" text-anchor="end" font-family="ui-monospace">{beat_hi*(1-k/4):.0f}%</text>')
    p.append(f'<text x="{L+pw+10}" y="{y+4:.1f}" fill="#f72585" font-size="12" font-family="ui-monospace">{g_hi*(1-k/4):.2f}</text>')
    p.append(f'<text x="{L+pw+52}" y="{y+4:.1f}" fill="#8a7a3a" font-size="11" font-family="ui-monospace">{ent_hi-(ent_hi-ent_lo)*k/4:.2f}</text>')
for k in range(5):
    it = x0 + (x1 - x0) * k / 4
    p.append(f'<text x="{sx(it):.0f}" y="{T+ph+24}" fill="#8b98a9" font-size="12" text-anchor="middle" font-family="ui-monospace">{it:.0f}</text>')
p.append(f'<text x="{L+pw/2}" y="{H-26}" fill="#8b98a9" font-size="12" text-anchor="middle" font-family="ui-sans-serif">训练迭代</text>')
p.append('</svg>')
open(OUT, 'w').write('\n'.join(p))
print(OUT, len(rows), 'points')
