//! 门将模型：把"球飞过来"变成"能不能扑到"。
//!
//! 这是整个 P0 里唯一**没有物理定律可依**的部分，所以它的每个参数都
//! 是一个可被数据推翻的假设，集中放在 `KeeperModel` 里，改之前先读默认值
//! 上的注释。
//!
//! 模型的核心是"线性预测"：门将在 `reaction` 秒后读球的瞬时速度，
//! 按抛物线性外推落点（含重力、**不含马格努斯力**），然后以有限速度
//! 扑向那个点。弧线球之所以有价值，正是因为外推会偏。

use ballistics::{Flight, V3};

/// 门将在门线上的站位。
#[derive(Clone, Copy, Debug)]
pub struct Keeper {
    /// 站位横坐标（m），0 = 球门正中
    pub x: f64,
}

impl Default for Keeper {
    fn default() -> Self {
        Self { x: 0.0 }
    }
}

/// 门将能力参数。全部是"可调假设"，不是物理常数。
#[derive(Clone, Copy, Debug)]
pub struct KeeperModel {
    /// 反应时间（s）：从出脚到开始移动。职业门将 0.18–0.25。
    pub reaction: f64,
    /// 最后一次能修正判断的时刻：到达前多少秒（s）。
    /// 真实门将不是一看到球就赌死方向，而是边扑边看；这个参数越小，
    /// 弧线能骗到的量越小。
    pub commit_lead: f64,
    /// 扑救时身体中心的横向移动速度（m/s）
    pub dive_speed: f64,
    /// 身体中心可达的最大横向位移（m），超过这个距离只能"够"
    pub max_dive: f64,
    /// 手臂长度（m），加在身体位移之上
    pub arm: f64,
    /// 手套/身体的有效拦截半径（m）
    pub glove: f64,
    /// 扑救概率的软化宽度（m）：越大表示"擦到也算扑到"的不确定性越强
    pub sigma: f64,
}

impl Default for KeeperModel {
    fn default() -> Self {
        Self {
            reaction: 0.20,
            commit_lead: 0.30,
            dive_speed: 3.4,
            max_dive: 2.4,
            arm: 0.55,
            glove: 0.50,
            sigma: 0.22,
        }
    }
}

/// 门将视角下的一次来球：真实落点 + 他预测的落点。
#[derive(Clone, Copy, Debug)]
pub struct Aimpoint {
    /// 球实际穿过门平面的位置（m）
    pub x: f64,
    pub z: f64,
    /// 球到达时刻（s，从出脚算起）
    pub t: f64,
    /// 门将外推出来的落点（m）——与实际值的差就是"被骗量"
    pub pred_x: f64,
    pub pred_z: f64,
}

impl KeeperModel {
    /// 从轨迹中提取门将的信息集。
    ///
    /// 只看到 `reaction` 时刻为止的球态，之后的弧线对他不可见——这正是
    /// 骗过门将的物理机制。
    pub fn aimpoint(&self, flight: &Flight) -> Option<Aimpoint> {
        let c = flight.crossing?;

        // 他"看"到的是到 commit_lead 为止的球态
        let t_obs = (c.t - self.commit_lead).max(0.0);
        let obs = sample_at(flight, t_obs)?;

        // 经验模型：球会减速、会下落，但读不出自转的持续加速——
        // 于是用"无自转"的完整动力学外推，差值就是被骗量。
        let (pred_x, pred_z) = project_no_spin(&obs);

        Some(Aimpoint {
            x: c.pos.x,
            z: c.pos.z,
            t: c.t,
            pred_x,
            pred_z,
        })
    }

    /// 门将的手最终能到达的位置（横向、纵向）。
    pub fn hand_position(&self, keeper: &Keeper, a: &Aimpoint) -> (f64, f64) {
        let tm = (a.t - self.reaction).max(0.0);
        let reach = (self.dive_speed * tm).min(self.max_dive) + self.arm;
        let hand_x = keeper.x + (a.pred_x - keeper.x).clamp(-reach, reach);

        // 纵向：站立手高 1.05 m，起跳可到 2.30 m，需要约 0.55 s 蓄力
        let z_hi = 1.05 + 1.25 * (tm / 0.55).min(1.0);
        let hand_z = a.pred_z.clamp(0.12, z_hi);
        (hand_x, hand_z)
    }

    /// 扑救概率：手到球的距离经过一个平滑的 logistic 衰减。
    pub fn save_probability(&self, keeper: &Keeper, a: &Aimpoint) -> f64 {
        let (hand_x, hand_z) = self.hand_position(keeper, a);
        let d = ((a.x - hand_x).powi(2) + (a.z - hand_z).powi(2)).sqrt();
        1.0 / (1.0 + ((d - self.glove) / self.sigma).exp())
    }
}

/// 门将因弧线而被骗的横向距离（m）。正值表示预测偏了。
pub fn deception(a: &Aimpoint) -> f64 {
    (a.pred_x - a.x).abs()
}

/// 取 `t` 时刻的球态（线性插值）。
fn sample_at(flight: &Flight, t: f64) -> Option<ballistics::Sample> {
    let first = *flight.samples.first()?;
    if t <= first.t {
        return Some(first);
    }
    for w in flight.samples.windows(2) {
        let (a, b) = (w[0], w[1]);
        if t >= a.t && t <= b.t {
            let f = if (b.t - a.t).abs() > 1e-12 {
                (t - a.t) / (b.t - a.t)
            } else {
                0.0
            };
            return Some(ballistics::Sample {
                t,
                pos: a.pos + (b.pos - a.pos) * f,
                vel: a.vel + (b.vel - a.vel) * f,
            });
        }
    }
    flight.samples.last().copied()
}

/// 从某一时刻的球态出发，按"无自转"的动力学一路推到门线。
///
/// 这就是门将脑中的模型：他见过无数脚射门，知道球会减速、会下坠，
/// 但他读不出自转——于是弧线成了他唯一的信息盲区。
fn project_no_spin(s: &ballistics::Sample) -> (f64, f64) {
    let axis = V3::new(0.0, 0.0, 1.0);
    let h = 2e-3;
    let mut pos = s.pos;
    let mut vel = s.vel;
    let mut prev = pos;

    for _ in 0..2000 {
        if pos.y <= 0.0 {
            break;
        }
        prev = pos;
        let a = ballistics::aero::acceleration(vel, axis, 0.0);
        let v_next = vel + a * h;
        pos = pos + (vel + v_next) * (0.5 * h);
        vel = v_next;
    }

    if pos.y <= 0.0 && prev.y > 0.0 {
        let f = prev.y / (prev.y - pos.y);
        (prev.x + (pos.x - prev.x) * f, prev.z + (pos.z - prev.z) * f)
    } else {
        (pos.x, pos.z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballistics::{simulate, Shot, SimConfig};

    /// 从 20 m 外把球踢到 (x, z)：航向指向落点，仰角用二分法求。
    fn shot_at(x: f64, z: f64, spin: f64) -> Flight {
        let start = V3::new(0.0, 20.0, 0.11);
        let speed = 28.0;
        let flat = V3::new(x, -20.0, 0.0).unit();
        let up = V3::new(0.0, 0.0, 1.0);
        let flight_at = |e: f64| {
            let vel = flat * (speed * e.cos()) + up * (speed * e.sin());
            simulate(
                &Shot {
                    start,
                    vel,
                    spin_axis: up,
                    spin_rate: spin,
                },
                &SimConfig::default(),
            )
        };
        let (mut lo, mut hi) = (-0.2f64, 1.2f64);
        for _ in 0..40 {
            let e = 0.5 * (lo + hi);
            match flight_at(e).crossing {
                Some(c) if c.pos.z < z => lo = e,
                Some(_) => hi = e,
                None => lo = e,
            }
        }
        flight_at(0.5 * (lo + hi))
    }

    #[test]
    fn centre_of_goal_is_saved_almost_always() {
        let m = KeeperModel::default();
        let f = shot_at(0.0, 1.0, 0.0);
        let a = m.aimpoint(&f).unwrap();
        assert!(m.save_probability(&Keeper::default(), &a) > 0.8);
    }

    #[test]
    fn top_corner_beats_a_central_keeper() {
        let m = KeeperModel::default();
        let a = m.aimpoint(&shot_at(3.5, 2.1, 0.0)).unwrap();
        let p = m.save_probability(&Keeper::default(), &a);
        assert!(p < 0.5, "远角应该很难扑，得到 {p}");
    }

    #[test]
    fn spin_moves_the_prediction_off_target() {
        let m = KeeperModel::default();
        let straight = m.aimpoint(&shot_at(0.0, 1.2, 0.0)).unwrap();
        let curled = m.aimpoint(&shot_at(0.0, 1.2, 12.0 * std::f64::consts::TAU)).unwrap();
        assert!(deception(&straight) < 0.05);
        assert!(
            deception(&curled) > deception(&straight) + 0.1,
            "弧线应明显骗到门将：直球 {:.3} m，弧线 {:.3} m",
            deception(&straight),
            deception(&curled)
        );
    }
}
