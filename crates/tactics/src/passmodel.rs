//! 传球成功率模型：手写 logistic 回归（不引 linfa，梯度下降 + L2 足够）。
//!
//! 特征全部来自"事件流 + 360 帧"，没有任何 StatsBomb 的 xPass 字段——
//! 用它自己的 xPass 就变成抄答案了。

use crate::statsbomb::{Event, Match};

#[derive(Debug, Clone, Copy)]
pub struct Features {
    pub length: f64,
    pub angle_goal: f64,       // 传球方向与"正对球门"的夹角绝对值
    pub dist_goal_end: f64,    // 接球点到球门的距离
    pub pressure_passer: f64,  // 出球瞬间 5 m 内的对手人数
    pub pressure_receiver: f64,
    pub clearance: f64,        // 传球线路上最小的对手距离（没有 360 时为 -1）
    pub ground: f64,           // 地面球 = 1
    pub forward: f64,          // 向前推进 = 1
}

impl Features {
    pub fn vector(&self) -> [f64; 9] {
        [
            1.0,
            self.length / 20.0,
            self.angle_goal,
            self.dist_goal_end / 30.0,
            self.pressure_passer,
            self.pressure_receiver,
            if self.clearance < 0.0 { 0.0 } else { self.clearance / 5.0 },
            self.ground,
            self.forward,
        ]
    }
}

/// 一条训练样本。
pub struct Sample {
    pub x: [f64; 9],
    pub y: f64,
    pub match_id: u64,
}

/// 从点到线段的距离（用于"传球线路净空"）。
pub fn point_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let wx = p[0] - a[0];
    let wy = p[1] - a[1];
    let len2 = vx * vx + vy * vy;
    let t = if len2 <= 1e-12 { 0.0 } else { ((wx * vx + wy * vy) / len2).clamp(0.0, 1.0) };
    let cx = a[0] + t * vx - p[0];
    let cy = a[1] + t * vy - p[1];
    (cx * cx + cy * cy).sqrt()
}

/// 把一个事件里的传球迷成特征。天气里没有 360 时 clearance = -1。
pub fn features_for(m: &Match, e: &Event, has_frames: bool) -> Option<Features> {
    let p = e.pass.as_ref()?;
    let start = e.location?;
    let end = crate::statsbomb::loc2(p.end_location.as_ref()?);

    let length = p.length.unwrap_or(((end[0] - start[0]).powi(2) + (end[1] - start[1]).powi(2)).sqrt());
    // 与球门方向的夹角：用起点方向
    let goal_ang = crate::statsbomb::angle_to_goal(start).abs();
    let pass_ang = p.angle.unwrap_or_else(|| (end[1] - start[1]).atan2(end[0] - start[0]));
    let mut d = (pass_ang - goal_ang_mid(start)).abs();
    if d > std::f64::consts::PI {
        d = 2.0 * std::f64::consts::PI - d;
    }
    let angle_goal = d.min(std::f64::consts::PI);

    let dist_goal_end = ((105.0 - end[0]).powi(2) + (34.0 - end[1]).powi(2)).sqrt();

    let mut pressure_passer = 0.0;
    let mut pressure_receiver = 0.0;
    let mut clearance = -1.0;

    if has_frames {
        if let Some(fr) = m.frames.get(&e.id) {
            for fp in &fr.freeze_frame {
                if fp.teammate {
                    continue;
                }
                let ds = ((fp.location[0] - start[0]).powi(2) + (fp.location[1] - start[1]).powi(2)).sqrt();
                let de = ((fp.location[0] - end[0]).powi(2) + (fp.location[1] - end[1]).powi(2)).sqrt();
                if ds < 5.0 {
                    pressure_passer += 1.0;
                }
                if de < 5.0 {
                    pressure_receiver += 1.0;
                }
                let cl = point_segment_dist(fp.location, start, end);
                if clearance < 0.0 || cl < clearance {
                    clearance = cl;
                }
            }
        }
    }

    let ground = p.height.as_ref().map(|h| if h.name == "Ground Pass" { 1.0 } else { 0.0 }).unwrap_or(1.0);
    let forward = if end[0] > start[0] + 5.0 { 1.0 } else { 0.0 };

    Some(Features {
        length,
        angle_goal,
        dist_goal_end,
        pressure_passer,
        pressure_receiver,
        clearance,
        ground,
        forward,
    })
}

fn goal_ang_mid(loc: [f64; 2]) -> f64 {
    let dx = 105.0 - loc[0];
    let dy = 34.0 - loc[1];
    dy.atan2(dx)
}

#[derive(Debug, Clone)]
pub struct Logistic {
    pub w: [f64; 9],
}

impl Logistic {
    pub fn train(samples: &[Sample], iters: usize, lr: f64, l2: f64) -> Logistic {
        let mut w = [0.0f64; 9];
        let n = samples.len().max(1) as f64;
        for _ in 0..iters {
            let mut grad = [0.0f64; 9];
            for s in samples {
                let z: f64 = w.iter().zip(s.x.iter()).map(|(a, b)| a * b).sum();
                let p = 1.0 / (1.0 + (-z).exp());
                let err = p - s.y;
                for k in 0..9 {
                    grad[k] += err * s.x[k];
                }
            }
            for k in 0..9 {
                let reg = if k == 0 { 0.0 } else { l2 * w[k] };
                w[k] -= lr * (grad[k] / n + reg);
            }
        }
        Logistic { w }
    }

    pub fn predict(&self, x: &[f64; 9]) -> f64 {
        let z: f64 = self.w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        1.0 / (1.0 + (-z).exp())
    }
}

/// AUC：正负样本对里"正例得分更高"的比例。
pub fn auc(scores: &[(f64, f64)]) -> f64 {
    let mut pos = 0usize;
    let mut neg = 0usize;
    let mut sorted: Vec<(f64, f64)> = scores.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    for &(_, y) in &sorted {
        if y > 0.5 { pos += 1 } else { neg += 1 }
    }
    if pos == 0 || neg == 0 {
        return 0.5;
    }
    let mut rank_sum = 0.0;
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j + 1 < sorted.len() && (sorted[j + 1].0 - sorted[i].0).abs() < 1e-12 {
            j += 1;
        }
        // 并列样本取平均秩
        let avg_rank = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            if sorted[k].1 > 0.5 {
                rank_sum += avg_rank;
            }
        }
        i = j + 1;
    }
    let n1 = pos as f64;
    let n0 = neg as f64;
    (rank_sum - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_segment_distance() {
        assert!((point_segment_dist([0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]) - 1.0).abs() < 1e-9);
        assert!((point_segment_dist([2.0, 0.0], [-1.0, 0.0], [1.0, 0.0]) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn auc_perfect_and_inverted() {
        let p = vec![(0.9, 1.0), (0.8, 1.0), (0.2, 0.0), (0.1, 0.0)];
        assert!((auc(&p) - 1.0).abs() < 1e-9);
        let q = vec![(0.1, 1.0), (0.2, 1.0), (0.8, 0.0), (0.9, 0.0)];
        assert!((auc(&q) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn logistic_learns_a_separable_rule() {
        let mut s = Vec::new();
        for i in 0..200 {
            let long = (i as f64) > 100.0;
            let mut x = [1.0, if long { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            x[0] = 1.0;
            s.push(Sample { x, y: if long { 0.0 } else { 1.0 }, match_id: 0 });
        }
        let m = Logistic::train(&s, 400, 0.5, 0.0);
        let short = m.predict(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let long = m.predict(&[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        assert!(short > long + 0.2, "short {short} long {long}");
    }
}
