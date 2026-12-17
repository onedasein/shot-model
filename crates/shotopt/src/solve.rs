//! 反解出脚方向：已知落点 (x, z)、球速、自转，求发射方向。
//!
//! 这是一个 2 元非线性方程组（横向、纵向各一个约束），用牛顿法解，
//! 雅可比用有限差分。物理上它回答的问题是：**"要把球放到那个位置，
//! 我得往哪儿踢、抬多高"**——所有 4D 搜索都建立在它之上。

use ballistics::aero::GRAVITY;
use ballistics::{simulate, Flight, Shot, SimConfig, V3};

/// 出脚方向：航向角 `h`（绕 −y 轴向 +x 转）与仰角 `e`。
pub fn direction(h: f64, e: f64) -> V3 {
    V3::new(h.sin() * e.cos(), -h.cos() * e.cos(), e.sin())
}

pub struct LaunchSolver {
    pub cfg: SimConfig,
}

impl LaunchSolver {
    pub fn new(cfg: SimConfig) -> Self {
        Self {
            cfg: SimConfig {
                // 牛顿法要能"试射到地下"，否则低平球在落地前就被截断，
                // 残差函数不连续，迭代会卡死。
                stop_on_ground: false,
                ..cfg
            },
        }
    }

    fn cross_at(
        &self,
        start: V3,
        h: f64,
        e: f64,
        speed: f64,
        axis: V3,
        spin: f64,
    ) -> Option<(f64, f64, f64)> {
        let shot = Shot {
            start,
            vel: direction(h, e) * speed,
            spin_axis: axis,
            spin_rate: spin,
        };
        simulate(&shot, &self.cfg)
            .crossing
            .map(|c| (c.pos.x, c.pos.z, c.t))
    }

    /// 求解让球穿过 `(aim_x, aim_z)` 的出脚参数。
    ///
    /// 返回 `None` 表示在这个球速下达不到（球先落地，或牛顿法不收敛）。
    pub fn solve(
        &self,
        start: V3,
        aim_x: f64,
        aim_z: f64,
        speed: f64,
        axis: V3,
        spin: f64,
    ) -> Option<(Shot, Flight)> {
        if speed <= 1.0 {
            return None;
        }
        let depth = (start.y - 0.0).max(0.1);
        let dx = aim_x - start.x;
        let span = (dx * dx + depth * depth).sqrt();

        // 初值：水平方向指向落点，仰角按"抛物补偿重力"估计
        let mut h = (dx / depth).atan();
        let t_est = span / speed;
        let mut e = ((aim_z - start.z) + 0.5 * GRAVITY * t_est * t_est).atan2(span);

        for _ in 0..14 {
            let (x0, z0, _) = self.cross_at(start, h, e, speed, axis, spin)?;
            let rx = x0 - aim_x;
            let rz = z0 - aim_z;
            if rx.abs() < 1e-3 && rz.abs() < 1e-3 {
                break;
            }
            let eps = 2e-4;
            let (xa, za, _) = self.cross_at(start, h + eps, e, speed, axis, spin)?;
            let (xb, zb, _) = self.cross_at(start, h, e + eps, speed, axis, spin)?;

            let a = (xa - x0) / eps;
            let b = (xb - x0) / eps;
            let c = (za - z0) / eps;
            let d = (zb - z0) / eps;
            let det = a * d - b * c;
            if det.abs() < 1e-9 {
                return None;
            }
            let dh = (-rx * d + b * rz) / det;
            let de = (-a * rz + c * rx) / det;
            h += dh.clamp(-0.12, 0.12);
            e += de.clamp(-0.12, 0.12);
        }

        // 复核残差，避免"收敛到别的地方"
        let (x0, z0, _) = self.cross_at(start, h, e, speed, axis, spin)?;
        if (x0 - aim_x).abs() > 0.02 || (z0 - aim_z).abs() > 0.02 {
            return None;
        }

        let shot = Shot {
            start,
            vel: direction(h, e) * speed,
            spin_axis: axis,
            spin_rate: spin,
        };
        let flight = simulate(&shot, &self.cfg);
        Some((shot, flight))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_a_range_of_targets() {
        let s = LaunchSolver::new(SimConfig::default());
        let start = V3::new(0.0, 20.0, 0.11);
        let axis = V3::new(0.0, 0.0, 1.0);
        for &(x, z) in &[(0.0, 1.0), (3.4, 2.2), (-3.2, 0.4), (1.5, 1.8)] {
            let (shot, flight) = s
                .solve(start, x, z, 27.0, axis, 0.0)
                .unwrap_or_else(|| panic!("落点 ({x},{z}) 应该可解"));
            let c = flight.crossing.unwrap();
            assert!((c.pos.x - x).abs() < 0.02, "x 残差 {}", c.pos.x - x);
            assert!((c.pos.z - z).abs() < 0.02, "z 残差 {}", c.pos.z - z);
            assert!((shot.vel.len() - 27.0).abs() < 1e-9);
        }
    }

    #[test]
    fn unreachable_when_too_slow() {
        let s = LaunchSolver::new(SimConfig::default());
        let start = V3::new(0.0, 40.0, 0.11);
        // 8 m/s 抬到 2.3 m 高度不可能在 40 m 外实现
        assert!(s
            .solve(start, 0.0, 2.3, 8.0, V3::new(0.0, 0.0, 1.0), 0.0)
            .is_none());
    }
}
