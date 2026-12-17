//! 图形渲染：把搜索结果变成可看的图。

use std::fs;
use std::io;
use std::path::Path;

use ballistics::{Flight, Shot};
use shotopt::{Grid, SweepPoint};

use crate::svg::{map, viridis, Canvas};

const TAU: f64 = std::f64::consts::TAU;

const GOAL_W: f64 = 7.32;
const GOAL_H: f64 = 2.44;

/// xG 曲面：横轴球门横向，纵轴球门高度，颜色 = 该落点能达到的最大 xG。
pub fn heatmap(g: &Grid, dist: f64, keeper_x: f64, out: &Path) -> io::Result<()> {
    let mut c = Canvas::new(1140.0, 620.0);

    c.text(56.0, 54.0, 27.0, "#e8eef6", "start", 600, "Shot xG Surface");
    c.text(
        56.0,
        84.0,
        15.0,
        "#8fa3b8",
        "start",
        400,
        &format!(
            "distance {dist:.1} m  ·  keeper x = {keeper_x:+.1} m  ·  4D grid: {} lateral × {} height × 5 speeds × 7 spins",
            g.xs.len(),
            g.zs.len()
        ),
    );

    let left = 96.0;
    let top = 124.0;
    let gw = 780.0;
    let gh = gw / 3.0;

    // 门框背景
    c.rect(left - 5.0, top - 5.0, gw + 10.0, gh + 10.0, "#121a23", 1.0);

    let nx = g.xs.len();
    let nz = g.zs.len();
    let cw = gw / (nx as f64 - 1.0);
    let ch = gh / (nz as f64 - 1.0);
    let mx = g.max_xg();

    for i in 0..nx {
        for j in 0..nz {
            let cell = g.at(i, j);
            let px = map(g.xs[i], -GOAL_W / 2.0, GOAL_W / 2.0, left, left + gw);
            let py = map(g.zs[j], 0.0, GOAL_H, top + gh, top);
            let t = (cell.xg / mx).clamp(0.0, 1.0);
            c.rect(px - cw / 2.0, py - ch / 2.0, cw + 0.8, ch + 0.8, &viridis(t), 1.0);
        }
    }

    // 门框（立柱与横梁）
    c.frame(left, top, gw, gh, "#dbe4ee", 6.0, 1.0);

    // 门将被骗的"预测点"与真实落点的对比，画在最优解上
    let bx = map(g.best.aim_x, -GOAL_W / 2.0, GOAL_W / 2.0, left, left + gw);
    let bz = map(g.best.aim_z, 0.0, GOAL_H, top + gh, top);

    // 最优落点标记
    c.line(bx - 26.0, bz, bx - 8.0, bz, "#ffffff", 2.0, 0.9, None);
    c.line(bx + 8.0, bz, bx + 26.0, bz, "#ffffff", 2.0, 0.9, None);
    c.line(bx, bz - 20.0, bx, bz - 7.0, "#ffffff", 2.0, 0.9, None);
    c.line(bx, bz + 7.0, bx, bz + 20.0, "#ffffff", 2.0, 0.9, None);
    c.ring(bx, bz, 13.0, "#ffffff", 2.0, 0.85);

    let label_x = if g.best.aim_x > 0.0 { bx - 34.0 } else { bx + 34.0 };
    let anchor = if g.best.aim_x > 0.0 { "end" } else { "start" };
    c.text(
        label_x,
        bz - 16.0,
        15.0,
        "#ffffff",
        anchor,
        600,
        &format!("xG {:.2} @ ({:+.2}, {:.2})", g.best.xg, g.best.aim_x, g.best.aim_z),
    );
    c.text(
        label_x,
        bz + 24.0,
        13.0,
        "#c7d4e2",
        anchor,
        400,
        &format!("{:.0} m/s · {:.0} rev/s", g.best.speed, g.best.spin / TAU),
    );

    // 门将站位的标记
    let kx = map(keeper_x, -GOAL_W / 2.0, GOAL_W / 2.0, left, left + gw);
    let kz = map(1.0, 0.0, GOAL_H, top + gh, top);
    c.circle(kx, kz, 7.0, "#ffffff", 0.25);
    c.ring(kx, kz, 9.0, "#ffffff", 1.5, 0.7);
    c.text(kx, kz + 34.0, 12.0, "#9fb2c6", "middle", 400, "GK");

    // 尺寸标注
    c.text(left, top + gh + 30.0, 13.0, "#7d8ea3", "middle", 400, "-3.66");
    c.text(left + gw, top + gh + 30.0, 13.0, "#7d8ea3", "middle", 400, "+3.66");
    c.text(left + gw / 2.0, top + gh + 30.0, 13.0, "#7d8ea3", "middle", 400, "lateral (m)");

    // 色标
    let cbx = 940.0;
    let cby = top;
    let cbw = 22.0;
    let steps = 60;
    for k in 0..steps {
        let t = 1.0 - k as f64 / (steps - 1) as f64;
        let h = gh / steps as f64;
        c.rect(cbx, cby + (gh * k as f64 / steps as f64), cbw, h + 0.5, &viridis(t), 1.0);
    }
    for k in 0..=4 {
        let v = mx * (4 - k) as f64 / 4.0;
        let y = cby + gh * k as f64 / 4.0;
        c.line(cbx + cbw, y, cbx + cbw + 6.0, y, "#7d8ea3", 1.0, 0.8, None);
        c.text(cbx + cbw + 12.0, y + 4.0, 12.0, "#9fb2c6", "start", 400, &format!("{v:.2}"));
    }
    c.text(cbx, cby - 12.0, 12.0, "#7d8ea3", "start", 500, "xG");

    // 底部说明
    let notes = [
        "Each cell = best (speed, spin) for that aim point, after integrating execution noise (15-node Simpson, sigma ~0.9 m at 20 m).",
        "Goal 7.32 x 2.44 m.  Keeper: reaction 0.20 s, commit at t-0.30 s, dive 3.4 m/s, reach 2.4 m + 0.55 m arm.",
        "Grey ring = goalkeeper start position.  Brighter = higher scoring probability.",
    ];
    for (k, s) in notes.iter().enumerate() {
        c.text(56.0, 500.0 + 26.0 * k as f64, 13.5, "#7d8ea3", "start", 400, s);
    }

    fs::write(out, c.render())
}

/// 一次射门的可视化素材。
pub struct TrajItem {
    pub label: String,
    pub color: &'static str,
    pub shot: Shot,
    pub flight: Flight,
    /// 门将外推的落点 (x, z)
    pub pred: (f64, f64),
    pub xg: f64,
}

/// 轨迹对比：俯视图看"弯了多少"，门线视图看"门将预判偏了多少"。
pub fn trajectories(items: &[TrajItem], keeper_x: f64, dist: f64, out: &Path) -> io::Result<()> {
    let mut c = Canvas::new(1140.0, 640.0);

    c.text(56.0, 52.0, 26.0, "#e8eef6", "start", 600, "Trajectory Comparison");
    c.text(
        56.0,
        82.0,
        15.0,
        "#8fa3b8",
        "start",
        400,
        &format!("same aim point, different spin  ·  start {dist:.1} m out"),
    );

    // ---- 左：俯视图 ----
    let xmin: f64 = -17.0;
    let xmax: f64 = 17.0;
    let ymin: f64 = -2.0;
    let ymax: f64 = (dist + 6.0).max(24.0);
    let pw = 620.0;
    let ph = 430.0;
    let left = 70.0;
    let top = 118.0;
    let scale = (pw / (xmax - xmin)).min(ph / (ymax - ymin));

    let px = |x: f64| left + (x - xmin) * scale;
    let py = |y: f64| top + (ymax - y) * scale;

    c.text(left, top - 14.0, 14.0, "#8fa3b8", "start", 500, "top view");

    // 禁区与门线
    let bx0 = px(-20.15f64.clamp(xmin, xmax));
    let bx1 = px(20.15f64.clamp(xmin, xmax));
    c.frame(bx0, py(16.5), bx1 - bx0, py(0.0) - py(16.5), "#2c3a4a", 1.5, 1.0);
    c.frame(px(-9.16), py(5.5), px(9.16) - px(-9.16), py(0.0) - py(5.5), "#2c3a4a", 1.5, 0.8);
    c.line(px(xmin), py(0.0), px(xmax), py(0.0), "#2c3a4a", 2.0, 1.0, None);

    // 球门段
    c.line(px(-3.66), py(0.0), px(3.66), py(0.0), "#dbe4ee", 5.0, 1.0, None);
    c.circle(px(keeper_x), py(0.0) - 6.0, 6.0, "#e8eef6", 0.5);

    // 轨迹
    for it in items {
        let pts: Vec<(f64, f64)> = it
            .flight
            .samples
            .iter()
            .step_by(3)
            .map(|s| (px(s.pos.x), py(s.pos.y)))
            .collect();
        c.polyline(&pts, it.color, 2.4, 0.95);
    }

    // 起点
    if let Some(first) = items.first() {
        if let Some(s) = first.flight.samples.first() {
            c.circle(px(s.pos.x), py(s.pos.y), 4.5, "#e8eef6", 0.9);
        }
    }

    // ---- 右：门线视图 ----
    let gl = 760.0;
    let gt = 150.0;
    let gw = 330.0;
    let gh = gw / 3.0;
    c.text(gl, gt - 16.0, 14.0, "#8fa3b8", "start", 500, "goal plane");
    c.rect(gl - 4.0, gt - 4.0, gw + 8.0, gh + 8.0, "#121a23", 1.0);
    c.frame(gl, gt, gw, gh, "#dbe4ee", 4.0, 1.0);

    let gx = |x: f64| map(x, -GOAL_W / 2.0, GOAL_W / 2.0, gl, gl + gw);
    let gz = |z: f64| map(z, 0.0, GOAL_H, gt + gh, gt);

    // 门将
    c.circle(gx(keeper_x), gz(1.0), 6.0, "#ffffff", 0.3);
    c.text(gx(keeper_x), gz(1.0) + 22.0, 11.0, "#9fb2c6", "middle", 400, "GK");

    for it in items {
        let Some(cr) = it.flight.crossing else { continue };
        let ax = gx(cr.pos.x);
        let az = gz(cr.pos.z);
        let px_ = gx(it.pred.0);
        let pz_ = gz(it.pred.1.clamp(-0.3, 3.0));

        // 门将预测点（空心）+ 连线 = "被骗量"
        c.line(ax, az, px_, pz_, it.color, 1.2, 0.55, Some("4 3"));
        c.ring(px_, pz_, 4.5, it.color, 1.4, 0.8);
        c.circle(ax, az, 5.0, it.color, 1.0);
    }

    // ---- 图例 ----
    let lx = 760.0;
    let mut ly = 330.0;
    for it in items {
        c.line(lx, ly - 5.0, lx + 26.0, ly - 5.0, it.color, 3.0, 1.0, None);
        c.text(lx + 36.0, ly, 14.0, "#c7d4e2", "start", 500, &it.label);
        c.text(
            lx + 36.0,
            ly + 18.0,
            12.5,
            "#7d8ea3",
            "start",
            400,
            &format!("xG {:.2}  ·  keeper off by {:.2} m", it.xg, it.pred.0 - it.flight.crossing.map(|c| c.pos.x).unwrap_or(0.0)),
        );
        ly += 56.0;
    }

    c.text(
        lx,
        552.0,
        12.5,
        "#7d8ea3",
        "start",
        400,
        "hollow = keeper's linear prediction",
    );
    c.text(
        lx,
        572.0,
        12.5,
        "#7d8ea3",
        "start",
        400,
        "solid  = actual crossing point",
    );

    fs::write(out, c.render())
}

/// 距离扫描：同一门将设定下，"最优落点"与"直射门将"的差距。
pub fn sweep_chart(pts: &[SweepPoint], out: &Path) -> io::Result<()> {
    let mut c = Canvas::new(1140.0, 600.0);
    c.text(56.0, 52.0, 26.0, "#e8eef6", "start", 600, "Placement Value vs Distance");
    c.text(
        56.0,
        82.0,
        15.0,
        "#8fa3b8",
        "start",
        400,
        "same keeper, same technique (lace, 24–30 m/s): aiming for the corner vs shooting at the keeper",
    );

    let left = 100.0;
    let top = 110.0;
    let w = 900.0;
    let h = 340.0;

    let xmin = 6.0;
    let xmax = 34.0;
    let ymax = pts
        .iter()
        .map(|p| p.best.max(p.centre))
        .fold(0.0f64, f64::max)
        .max(0.08);
    let ymax = (ymax * 1.15 * 10.0).ceil() / 10.0;

    let px = |d: f64| map(d, xmin, xmax, left, left + w);
    let py = |v: f64| map(v, 0.0, ymax, top + h, top);

    // 网格与轴
    let steps = 5;
    for k in 0..=steps {
        let v = ymax * k as f64 / steps as f64;
        c.line(left, py(v), left + w, py(v), "#1c2733", 1.0, 1.0, None);
        c.text(left - 12.0, py(v) + 4.0, 12.5, "#7d8ea3", "end", 400, &format!("{v:.2}"));
    }
    for d in [6.0, 11.0, 16.0, 22.0, 28.0, 34.0] {
        c.line(px(d), top + h, px(d), top + h + 5.0, "#7d8ea3", 1.0, 0.7, None);
        c.text(px(d), top + h + 22.0, 12.5, "#7d8ea3", "middle", 400, &format!("{d:.0}"));
    }
    c.text(left + w / 2.0, top + h + 48.0, 14.0, "#8fa3b8", "middle", 400, "distance to goal (m)");
    c.text(left, top - 14.0, 13.0, "#8fa3b8", "start", 500, "xG");

    // 两条曲线
    let best_pts: Vec<(f64, f64)> = pts.iter().map(|p| (px(p.dist), py(p.best))).collect();
    let cent_pts: Vec<(f64, f64)> = pts.iter().map(|p| (px(p.dist), py(p.centre))).collect();

    c.polyline(&best_pts, "#fde725", 2.6, 1.0);
    c.polyline(&cent_pts, "#4cc9f0", 2.2, 0.9);

    for p in pts {
        c.circle(px(p.dist), py(p.best), 3.2, "#fde725", 1.0);
        c.circle(px(p.dist), py(p.centre), 2.6, "#4cc9f0", 0.9);
    }

    // 末端标注
    if let Some(last) = pts.last() {
        c.text(px(last.dist) + 10.0, py(last.best) + 4.0, 13.0, "#fde725", "start", 600, "corner aim");
        c.text(px(last.dist) + 10.0, py(last.centre) + 4.0, 13.0, "#4cc9f0", "start", 600, "at the keeper");
    }

    c.text(
        56.0,
        520.0,
        13.0,
        "#7d8ea3",
        "start",
        400,
        "Gap between the curves = value of shot selection alone, with identical technique and no extra skill.",
    );

    fs::write(out, c.render())
}
