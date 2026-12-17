//! 飞行积分：RK4，固定步长，命中球门平面或落地即停。
//!
//! 精度预算：dt = 1 ms 时，30 m/s 的球每步移动 3 cm，RK4 的截断误差
//! 远小于 1 cm 的落点容差；搜索阶段可以用 2 ms 换取速度。

use crate::aero;
use crate::vec3::V3;

/// 触球部位。只影响自转的符号约定，不影响物理方程本身。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Foot {
    /// 正脚背：几乎不转，球路最直、球速上限最高
    Lace,
    /// 内脚背：绕 +z 正向自转，向射手左侧（+x）弯
    Inside,
    /// 外脚背：反向自转，向射手右侧（−x）弯
    Outside,
}

impl Foot {
    pub fn label(self) -> &'static str {
        match self {
            Foot::Lace => "lace",
            Foot::Inside => "inside",
            Foot::Outside => "outside",
        }
    }

    /// 把"想给的旋转强度"映射成物理自转率（rad/s）。
    pub fn spin_rate(self, magnitude_rev_per_s: f64) -> f64 {
        let w = magnitude_rev_per_s * std::f64::consts::TAU;
        match self {
            Foot::Lace => 0.0,
            Foot::Inside => w,
            Foot::Outside => -w,
        }
    }
}

/// 一次射门的初始条件。
#[derive(Clone, Copy, Debug)]
pub struct Shot {
    pub start: V3,
    pub vel: V3,
    /// 自转轴单位向量（本层不做归一化，调用方负责）
    pub spin_axis: V3,
    /// 自转率，rad/s；符号决定马格努斯力方向
    pub spin_rate: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub t: f64,
    pub pos: V3,
    pub vel: V3,
}

#[derive(Clone, Copy, Debug)]
pub struct Crossing {
    pub t: f64,
    pub pos: V3,
    pub vel: V3,
}

#[derive(Clone, Debug)]
pub struct Flight {
    pub samples: Vec<Sample>,
    /// 穿过球门平面时的状态；没穿到（提前落地）则为 None
    pub crossing: Option<Crossing>,
    pub ground_t: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct SimConfig {
    pub dt: f64,
    /// 轨迹采样间隔（仅用于可视化/门将观察，不影响物理精度）
    pub sample_every: f64,
    pub plane_y: f64,
    pub max_t: f64,
    /// 自转衰减时间常数（s）。实测 6–10 s，取 8 s。
    pub spin_tau: f64,
    /// 触地即停（默认）。求解器会关掉它，让"贴地/钻地"的试射也能算到门面。
    pub stop_on_ground: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            dt: 1e-3,
            sample_every: 0.01,
            plane_y: 0.0,
            max_t: 4.0,
            spin_tau: 8.0,
            stop_on_ground: true,
        }
    }
}

impl SimConfig {
    /// 搜索阶段用的粗步长配置（约快 2 倍，落点误差 < 1 cm）
    pub fn fast() -> Self {
        Self {
            dt: 2e-3,
            ..Self::default()
        }
    }
}

fn lerp(a: V3, b: V3, f: f64) -> V3 {
    a + (b - a) * f
}

/// 一步 RK4。加速度只依赖速度，因此位置方程是精确的线性组合。
fn rk4(p: V3, v: V3, axis: V3, w: f64, dt: f64) -> (V3, V3) {
    let a1 = aero::acceleration(v, axis, w);
    let v2 = v + a1 * (dt * 0.5);
    let a2 = aero::acceleration(v2, axis, w);
    let v3 = v + a2 * (dt * 0.5);
    let a3 = aero::acceleration(v3, axis, w);
    let v4 = v + a3 * dt;
    let a4 = aero::acceleration(v4, axis, w);

    let vn = v + (a1 + a2 * 2.0 + a3 * 2.0 + a4) * (dt / 6.0);
    let pn = p + (v + v2 * 2.0 + v3 * 2.0 + v4) * (dt / 6.0);
    (pn, vn)
}

/// 积分一次射门，直到穿过 `plane_y` 平面或落地或超时。
pub fn simulate(shot: &Shot, cfg: &SimConfig) -> Flight {
    let axis = shot.spin_axis.unit();
    let mut p = shot.start;
    let mut v = shot.vel;
    let mut t = 0.0;
    let mut samples = vec![Sample { t, pos: p, vel: v }];
    let mut next_sample = cfg.sample_every;
    let mut crossing = None;
    let mut ground_t = None;

    while t < cfg.max_t {
        let w = shot.spin_rate * (-t / cfg.spin_tau).exp();
        let (p2, v2) = rk4(p, v, axis, w, cfg.dt);

        // 球门平面穿越：用线性插值得到精确交点，避免步长带来的锯齿
        if p.y > cfg.plane_y && p2.y <= cfg.plane_y {
            let f = (p.y - cfg.plane_y) / (p.y - p2.y);
            crossing = Some(Crossing {
                t: t + f * cfg.dt,
                pos: lerp(p, p2, f),
                vel: lerp(v, v2, f),
            });
        }
        // 落地（开场 z 也允许为 0 的贴地球，故只在下降时判定）
        if p2.z <= 0.0 && ground_t.is_none() {
            let denom = p.z - p2.z;
            let f = if denom.abs() > 1e-12 { p.z / denom } else { 1.0 };
            ground_t = Some(t + f.clamp(0.0, 1.0) * cfg.dt);
        }

        p = p2;
        v = v2;
        t += cfg.dt;

        if t >= next_sample {
            samples.push(Sample { t, pos: p, vel: v });
            next_sample += cfg.sample_every;
        }
        if crossing.is_some() {
            break;
        }
        if cfg.stop_on_ground && ground_t.is_some() {
            break;
        }
    }

    Flight {
        samples,
        crossing,
        ground_t,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight(d: f64, speed: f64, spin: f64) -> (Shot, Flight) {
        // 仰角 0.2 rad（≈11.5°）：25–30 m 的球刚好落到门内高度
        let e: f64 = 0.30;
        let shot = Shot {
            start: V3::new(0.0, d, 0.11),
            vel: V3::new(0.0, -speed * e.cos(), speed * e.sin()),
            spin_axis: V3::new(0.0, 0.0, 1.0),
            spin_rate: spin,
        };
        let cfg = SimConfig::default();
        let f = simulate(&shot, &cfg);
        (shot, f)
    }

    #[test]
    fn drag_slows_the_ball() {
        let (_, f) = straight(30.0, 30.0, 0.0);
        let c = f.crossing.expect("30 m 应该能到门线");
        // 30 m/s 无阻力时 30 m 需 1.0 s；有阻力后明显更慢
        assert!(c.t > 1.05, "有阻力时飞行时间应 > 1.05 s，得到 {}", c.t);
    }

    #[test]
    fn spin_curves_the_ball() {
        let (_, f0) = straight(25.0, 25.0, 0.0);
        let (_, f1) = straight(25.0, 25.0, 8.0 * std::f64::consts::TAU);
        let x0 = f0.crossing.unwrap().pos.x;
        let x1 = f1.crossing.unwrap().pos.x;
        assert!(x1 - x0 > 0.8, "+z 自转应让球向 +x 偏 >0.8 m，得到 {}", x1 - x0);
    }

    #[test]
    fn slow_lob_hits_ground_first() {
        let shot = Shot {
            start: V3::new(0.0, 40.0, 0.11),
            vel: V3::new(0.0, -8.0, 2.0),
            spin_axis: V3::ZERO,
            spin_rate: 0.0,
        };
        let f = simulate(&shot, &SimConfig::default());
        assert!(f.crossing.is_none());
        assert!(f.ground_t.is_some());
    }
}
