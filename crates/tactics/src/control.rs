//! 球场控制（pitch control）：把"这一刻谁控制着这块草皮"算成一张图。
//!
//! 简化版 Spearman：每个球员到达任意一点的最短时间
//!   t(p) = reaction + |p − q| / v_max  （忽略转身/加速度，保留"越远越慢"的本质）
//! 双方各取"最早到达的那名球员"，用时间差的 logistic 作为控制概率。

pub const PITCH_X: f64 = 105.0;
pub const PITCH_Y: f64 = 68.0;

#[derive(Debug, Clone, Copy)]
pub struct Mover {
    pub pos: [f64; 2],
    pub vmax: f64,
    pub reaction: f64,
}

impl Mover {
    pub fn time_to(&self, q: [f64; 2]) -> f64 {
        let d = ((q[0] - self.pos[0]).powi(2) + (q[1] - self.pos[1]).powi(2)).sqrt();
        self.reaction + d / self.vmax
    }
}

/// 一个瞬间的球场控制场。
pub struct ControlField {
    pub nx: usize,
    pub ny: usize,
    pub dx: f64,
    pub dy: f64,
    /// 主队（attacking 方向）控制概率
    pub prob: Vec<f64>,
}

impl ControlField {
    pub fn build(home: &[Mover], away: &[Mover], nx: usize, ny: usize, sigma: f64) -> ControlField {
        let dx = PITCH_X / nx as f64;
        let dy = PITCH_Y / ny as f64;
        let mut prob = Vec::with_capacity(nx * ny);
        for i in 0..nx {
            let x = (i as f64 + 0.5) * dx;
            for j in 0..ny {
                let y = (j as f64 + 0.5) * dy;
                let q = [x, y];
                let th = home.iter().map(|m| m.time_to(q)).fold(f64::INFINITY, f64::min);
                let ta = away.iter().map(|m| m.time_to(q)).fold(f64::INFINITY, f64::min);
                // 时间差 → 概率；sigma 越小，边界越"硬"
                let p = 1.0 / (1.0 + ((th - ta) / sigma).exp());
                prob.push(p);
            }
        }
        ControlField { nx, ny, dx, dy, prob }
    }

    pub fn at(&self, q: [f64; 2]) -> f64 {
        let i = ((q[0] / self.dx) as usize).min(self.nx - 1);
        let j = ((q[1] / self.dy) as usize).min(self.ny - 1);
        self.prob[i * self.ny + j]
    }

    /// 主队在某个区域内的平均控制概率（比如"禁区前沿 30×20"）。
    pub fn mean_in(&self, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
        let mut s = 0.0;
        let mut n = 0.0;
        for i in 0..self.nx {
            let x = (i as f64 + 0.5) * self.dx;
            if x < x0 || x > x1 {
                continue;
            }
            for j in 0..self.ny {
                let y = (j as f64 + 0.5) * self.dy;
                if y < y0 || y > y1 {
                    continue;
                }
                s += self.prob[i * self.ny + j];
                n += 1.0;
            }
        }
        if n == 0.0 { 0.0 } else { s / n }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closer_player_controls_more() {
        let home = vec![Mover { pos: [50.0, 34.0], vmax: 7.0, reaction: 0.3 }];
        let away = vec![Mover { pos: [70.0, 34.0], vmax: 7.0, reaction: 0.3 }];
        let f = ControlField::build(&home, &away, 105, 68, 0.5);
        assert!(f.at([52.0, 34.0]) > 0.9);
        assert!(f.at([68.0, 34.0]) < 0.1);
        // 两种球员的中线在 x=60，但格子中心在 60.5，所以只检查"单调下降 + 跨越 0.5"
        let a = f.at([59.0, 34.0]);
        let b = f.at([61.0, 34.0]);
        assert!(a > 0.5 && b < 0.5, "{a} {b}");
        assert!(a > b);
    }
}
