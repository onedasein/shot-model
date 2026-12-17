//! 空气动力学：阻力（含拖曳危机）与马格努斯力。
//!
//! 系数取自足球实测文献的**形状拟合**，不是查表值：
//! - `C_d(v)` 在 12–15 m/s 附近从 ~0.5 下跌到 ~0.16（drag crisis），
//!   这解释了为什么大力抽射的轨迹比慢速挑射"更平"。
//! - `C_l` 随自转比 `S = ω·r / v` 增长并饱和，自由球实测 ≈ 0.2 量级。
//!
//! 这两个函数是**整个项目里唯一需要外部数据校准的地方**（P1 会用真实
//! 任意球轨迹反解系数）。改这里之前先跑 `cargo test -p ballistics`。

use crate::vec3::V3;

/// 海平面 15℃ 的空气密度 kg/m³
pub const RHO: f64 = 1.225;
/// 重力加速度 m/s²
pub const GRAVITY: f64 = 9.806_65;
/// FIFA 标准球质量 kg
pub const MASS: f64 = 0.43;
/// FIFA 标准球半径 m（周长 68–70 cm）
pub const RADIUS: f64 = 0.11;
/// 迎风面积 m²
pub fn area() -> f64 {
    std::f64::consts::PI * RADIUS * RADIUS
}

/// 阻力系数随速度变化：低速 0.50，高速 0.16，转折点在 13.5 m/s。
pub fn drag_coefficient(speed: f64) -> f64 {
    // logistic 过渡，宽度 1.1 m/s；两端渐近值来自文献区间
    0.16 + 0.34 / (1.0 + ((speed - 13.5) / 1.1).exp())
}

/// 马格努斯（升力）系数：随自转比 S = ωr/v 线性上升并在 0.33 饱和。
pub fn lift_coefficient(spin_rate: f64, speed: f64) -> f64 {
    if speed < 0.5 {
        return 0.0;
    }
    let s = spin_rate.abs() * RADIUS / speed;
    (0.66 * s).min(0.33)
}

/// 球在给定速度、自转下的加速度（已除以质量）。
///
/// `spin_axis` 必须是单位向量；`spin_rate` 单位为 rad/s。
/// 马格努斯力方向为 `(spin_axis × v̂)`，遵循右手定则：
/// 绕 `+z` 正向自转（俯视逆时针）的球在向 `-y` 飞行时会向 `+x` 弯。
pub fn acceleration(vel: V3, spin_axis: V3, spin_rate: f64) -> V3 {
    let speed = vel.len();
    let gravity = V3::new(0.0, 0.0, -GRAVITY);
    if speed < 1e-9 {
        return gravity;
    }
    let vhat = vel / speed;
    let q = 0.5 * RHO * area();
    let drag = vhat * (-(q * drag_coefficient(speed) * speed * speed));
    let cl = lift_coefficient(spin_rate, speed);
    // Cl 只取大小，方向由自转的**符号**决定：(ω̂ × v̂)，ω = axis * spin_rate
    let sgn = if spin_rate < 0.0 { -1.0 } else { 1.0 };
    let magnus = if cl > 0.0 {
        spin_axis.cross(vhat) * (sgn * q * cl * speed * speed)
    } else {
        V3::ZERO
    };
    (drag + magnus) / MASS + gravity
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drag_drops_across_crisis() {
        let slow = drag_coefficient(6.0);
        let fast = drag_coefficient(30.0);
        assert!(slow > 0.45, "低速 C_d 应接近 0.5，得到 {slow}");
        assert!(fast < 0.20, "高速 C_d 应接近 0.16，得到 {fast}");
    }

    #[test]
    fn magnus_direction_follows_right_hand_rule() {
        // 向 -y 飞行 + 绕 +z 自转 => 加速度应指向 +x
        let a = acceleration(V3::new(0.0, -25.0, 0.0), V3::new(0.0, 0.0, 1.0), 60.0);
        assert!(a.x > 0.5, "马格努斯应把球推向 +x，得到 ax={}", a.x);
    }

    #[test]
    fn no_spin_no_magnus() {
        let a = acceleration(V3::new(0.0, -25.0, 0.0), V3::ZERO, 0.0);
        assert!(a.x.abs() < 1e-9 && a.z < 0.0);
    }
}
