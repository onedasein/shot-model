//! 4 维网格搜索：`(落点 x, 落点 z) × 球速 × 自转` → xG。
//!
//! xG 不是一个数，而是一个**期望**：即便瞄准同一落点，出脚也会抖。
//! 所以我们把执行噪声（高斯）用 5 点 Gauss–Hermite 求积积掉：
//!
//! ```text
//! xG(aim, v, ω) = Σᵢ Σⱼ wᵢwⱼ · [ 目标内(aim + √2σξᵢⱼ) ] · (1 − P_save)
//! ```
//!
//! 25 个求积点已经足够，因为被积函数只有"出门框"这一个不连续面。

use ballistics::{simulate, Flight, Foot, Goal, Shot, SimConfig, V3};
use keeper::{Aimpoint, Keeper, KeeperModel};

use crate::solve::LaunchSolver;

/// 执行噪声：允许 3 个标准差落在门框外 1.5 m 以内仍视为合理。
#[derive(Clone, Copy, Debug)]
pub struct Noise {
    /// 横向标准差，每米射程（m/m）：0.03 → 20 m 处 σ ≈ 0.6 m
    pub x_per_m: f64,
    /// 纵向标准差，每米射程
    pub z_per_m: f64,
}

impl Default for Noise {
    fn default() -> Self {
        Self {
            x_per_m: 0.045,
            z_per_m: 0.035,
        }
    }
}

/// 一次评估所需的全部"世界设定"。
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub goal: Goal,
    pub keeper: Keeper,
    pub model: KeeperModel,
    pub noise: Noise,
    pub cfg: SimConfig,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            goal: Goal::fifa(),
            keeper: Keeper::default(),
            model: KeeperModel::default(),
            noise: Noise::default(),
            cfg: SimConfig::fast(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub aim_x: f64,
    pub aim_z: f64,
    pub speed: f64,
    pub spin: f64,
    pub xg: f64,
    /// 到达时刻（s）
    pub t: f64,
    /// 门将被骗量 |pred_x − x|（m）
    pub deception: f64,
}

impl Cell {
    fn empty(aim_x: f64, aim_z: f64) -> Self {
        Self {
            aim_x,
            aim_z,
            speed: 0.0,
            spin: 0.0,
            xg: 0.0,
            t: 0.0,
            deception: 0.0,
        }
    }
}

/// 15 点 Simpson 求积（截断到 ±3.5σ，权重归一）。
///
/// 高斯–Hermite 只有 5 个节点，对"是否在框内"这种硬边界太粗：
/// 例如均值落在 3.55 m、σ=0.6 m 时，5 点规则会把 2σ 以外的质量直接丢掉。
fn quadrature() -> &'static [(f64, f64)] {
    use std::sync::OnceLock;
    static Q: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    Q.get_or_init(|| {
        const N: usize = 14; // 偶数段，15 个节点
        let lo = -3.5f64;
        let hi = 3.5f64;
        let h = (hi - lo) / N as f64;
        let mut v = Vec::with_capacity(N + 1);
        let mut weights = Vec::with_capacity(N + 1);
        for i in 0..=N {
            let x = lo + h * i as f64;
            let phi = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
            let w = if i == 0 || i == N {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            v.push((x, w * h / 3.0 * phi));
            weights.push(w);
        }
        let total: f64 = v.iter().map(|p| p.1).sum();
        for p in v.iter_mut() {
            p.1 /= total;
        }
        v
    })
}

fn xg_of(settings: &Settings, start: V3, ap: &Aimpoint) -> f64 {
    let dist = start.hypot_xy().max(1.0);
    let sx = (settings.noise.x_per_m * dist).max(0.04);
    let sz = (settings.noise.z_per_m * dist).max(0.04);

    // 门将读到的是**真实的**那一条轨迹：执行噪声同时移动球和他的预测，
    // 所以他只有"自转不可见"这一项残差 d。噪声只影响球是否在框内。
    let p_save = settings.model.save_probability(&settings.keeper, ap);
    let p_go_in = 1.0 - p_save;

    let mut on_target = 0.0;
    for &(xi, wi) in quadrature() {
        for &(zj, wj) in quadrature() {
            let px = ap.x + sx * xi;
            let pz = ap.z + sz * zj;
            if settings.goal.inside(px, pz) {
                on_target += wi * wj;
            }
        }
    }

    (on_target * p_go_in).clamp(0.0, 1.0)
}

/// 评估一个 (落点, 球速, 自转) 组合。解不出来（球速不够、或角度不可达）返回 None。
pub fn eval_cell(
    settings: &Settings,
    start: V3,
    aim_x: f64,
    aim_z: f64,
    speed: f64,
    spin: f64,
    axis: V3,
) -> Option<Cell> {
    let solver = LaunchSolver::new(settings.cfg);
    let (_shot, flight) = solver.solve(start, aim_x, aim_z, speed, axis, spin)?;
    let ap = settings.model.aimpoint(&flight)?;
    Some(Cell {
        aim_x,
        aim_z,
        speed,
        spin,
        xg: xg_of(settings, start, &ap),
        t: ap.t,
        deception: (ap.pred_x - ap.x).abs(),
    })
}

/// 与 [`eval_cell`] 相同，但额外返回轨迹（只用于"最终选中的那一发"）。
pub fn eval_full(
    settings: &Settings,
    start: V3,
    aim_x: f64,
    aim_z: f64,
    speed: f64,
    spin: f64,
    axis: V3,
) -> Option<(Cell, Shot, Flight)> {
    let solver = LaunchSolver::new(settings.cfg);
    let (shot, _) = solver.solve(start, aim_x, aim_z, speed, axis, spin)?;

    // 展示用：用默认步长重跑一遍，轨迹更平滑
    let display_cfg = SimConfig::default();
    let flight = simulate(&shot, &display_cfg);
    let ap = settings.model.aimpoint(&flight)?;

    Some((
        Cell {
            aim_x,
            aim_z,
            speed,
            spin,
            xg: xg_of(settings, start, &ap),
            t: ap.t,
            deception: (ap.pred_x - ap.x).abs(),
        },
        shot,
        flight,
    ))
}

/// 横向弯曲量：同样的出脚方向、去掉自转后，落点向一侧偏了多少（m）。
pub fn curve_of(shot: &Shot) -> Option<f64> {
    let cfg = SimConfig::default();
    let spun = simulate(shot, &cfg).crossing?.pos.x;
    let straight = Shot {
        spin_rate: 0.0,
        ..*shot
    };
    let plain = simulate(&straight, &cfg).crossing?.pos.x;
    Some(spun - plain)
}

/// 网格定义：4 个维度的采样点。
#[derive(Clone, Debug)]
pub struct GridSpec {
    pub start: V3,
    pub xs: Vec<f64>,
    pub zs: Vec<f64>,
    pub speeds: Vec<f64>,
    pub spins: Vec<f64>,
    /// 自转轴：纯侧旋用 +z
    pub axis: V3,
    pub threads: usize,
}

impl GridSpec {
    /// 标准配置：37×13 个落点 × 5 档球速 × 7 档自转 = 16835 次评估
    ///
    /// `spins` 以 rev/s 给出（球员视角），进求解器前 ×TAU 换成 rad/s：
    /// 早期版本把 rev/s 直接当 rad/s 用，等于只探索到 ±1.9 rev/s，
    /// 把"自转值多少钱"低估了约 6 倍。
    pub fn standard(start: V3, threads: usize) -> Self {
        let xs = linspace(-3.60, 3.60, 37);
        let zs = linspace(0.12, 2.36, 13);
        Self {
            start,
            xs,
            zs,
            speeds: vec![20.0, 24.0, 27.0, 30.0, 33.0],
            spins: vec![-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0]
                .into_iter()
                .map(|r| r * std::f64::consts::TAU)
                .collect(),
            axis: V3::new(0.0, 0.0, 1.0),
            threads,
        }
    }
}

pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

#[derive(Clone, Debug)]
pub struct Grid {
    pub xs: Vec<f64>,
    pub zs: Vec<f64>,
    /// 行优先：`cells[i * zs.len() + j]`
    pub cells: Vec<Cell>,
    pub best: Cell,
}

impl Grid {
    pub fn at(&self, i: usize, j: usize) -> Cell {
        self.cells[i * self.zs.len() + j]
    }

    pub fn max_xg(&self) -> f64 {
        self.best.xg.max(1e-6)
    }
}

fn best_for(settings: &Settings, spec: &GridSpec, ax: f64, az: f64) -> Cell {
    let mut best = Cell::empty(ax, az);
    for &v in &spec.speeds {
        for &sp in &spec.spins {
            if let Some(c) = eval_cell(settings, spec.start, ax, az, v, sp, spec.axis) {
                if c.xg > best.xg {
                    best = c;
                }
            }
        }
    }
    best
}

/// 并行扫描整个 4D 网格。
pub fn scan(settings: &Settings, spec: &GridSpec) -> Grid {
    let n = spec.xs.len();
    let threads = spec.threads.max(1).min(n);
    let chunk = n.div_ceil(threads);

    let parts: Vec<Vec<Cell>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for xs_chunk in spec.xs.chunks(chunk) {
            handles.push(s.spawn(move || {
                let mut out = Vec::with_capacity(xs_chunk.len() * spec.zs.len());
                for &ax in xs_chunk {
                    for &az in &spec.zs {
                        out.push(best_for(settings, spec, ax, az));
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let cells: Vec<Cell> = parts.into_iter().flatten().collect();
    let best = cells
        .iter()
        .copied()
        .max_by(|a, b| a.xg.total_cmp(&b.xg))
        .unwrap_or_else(|| Cell::empty(0.0, 1.0));

    Grid {
        xs: spec.xs.clone(),
        zs: spec.zs.clone(),
        cells,
        best,
    }
}

/// 距离扫描：同一套门将设定下，"最优落点"与"直射门将"的 xG 随距离变化。
#[derive(Clone, Copy, Debug)]
pub struct SweepPoint {
    pub dist: f64,
    pub best: f64,
    pub centre: f64,
}

pub fn sweep(settings: &Settings, distances: &[f64], threads: usize) -> Vec<SweepPoint> {
    let xs = linspace(-3.45, 3.45, 15);
    let zs = linspace(0.3, 2.3, 9);
    let speeds = [24.0, 27.0, 30.0];
    let axis = V3::new(0.0, 0.0, 1.0);

    let mut out: Vec<SweepPoint> = std::thread::scope(|s| {
        let xs: &[f64] = &xs;
        let zs: &[f64] = &zs;
        let speeds: &[f64] = &speeds;
        let per = distances.len().div_ceil(threads.max(1));
        let mut handles = Vec::new();
        for chunk in distances.chunks(per.max(1)) {
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                for &d in chunk {
                    let start = V3::new(0.0, d, 0.11);
                    let mut best = 0.0f64;
                    for &ax in xs {
                        for &az in zs {
                            for &v in speeds {
                                if let Some(c) =
                                    eval_cell(settings, start, ax, az, v, 0.0, axis)
                                {
                                    best = best.max(c.xg);
                                }
                            }
                        }
                    }
                    let mut centre = 0.0f64;
                    for &v in speeds {
                        if let Some(c) = eval_cell(settings, start, 0.0, 1.0, v, 0.0, axis) {
                            centre = centre.max(c.xg);
                        }
                    }
                    local.push(SweepPoint {
                        dist: d,
                        best,
                        centre,
                    });
                }
                local
            }));
        }
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    out.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    out
}

/// 便捷：按脚法生成自转率。
pub fn spin_for(foot: Foot, magnitude: f64) -> f64 {
    foot.spin_rate(magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centre_is_worse_than_corner() {
        let st = Settings::default();
        let start = V3::new(0.0, 20.0, 0.11);
        let axis = V3::new(0.0, 0.0, 1.0);
        let centre = eval_cell(&st, start, 0.0, 1.2, 27.0, 0.0, axis).unwrap();
        let corner = eval_cell(&st, start, 3.2, 1.9, 27.0, 0.0, axis).unwrap();
        assert!(
            corner.xg > centre.xg * 2.0,
            "远角 xG {} 应显著高于中路 {}",
            corner.xg,
            centre.xg
        );
    }

    #[test]
    fn xg_is_bounded() {
        let st = Settings::default();
        let start = V3::new(0.0, 11.0, 0.11);
        let c = eval_cell(&st, start, 0.0, 1.0, 27.0, 0.3, V3::new(0.0, 0.0, 1.0)).unwrap();
        assert!((0.0..=1.0).contains(&c.xg));
    }
}
