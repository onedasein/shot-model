//! 对手池 + ELO + PFSP（按"难打"程度加权采样旧快照）。

use crate::nn::Mlp;

pub struct Pool {
    pub snaps: Vec<Mlp>,
    pub elo: Vec<f32>,
    pub winrate: Vec<f32>,
    pub max: usize,
}

impl Pool {
    pub fn new(max: usize) -> Pool {
        Pool { snaps: Vec::new(), elo: Vec::new(), winrate: Vec::new(), max }
    }

    pub fn push(&mut self, m: &Mlp, elo: f32) {
        if self.snaps.len() >= self.max {
            // 淘汰 Elo 最低的
            if let Some((idx, _)) = self.elo.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()) {
                if self.elo[idx] <= elo {
                    self.snaps.remove(idx);
                    self.elo.remove(idx);
                    self.winrate.remove(idx);
                } else {
                    return;
                }
            }
        }
        self.snaps.push(m.clone());
        self.elo.push(elo);
        self.winrate.push(0.5);
    }

    /// PFSP：胜率越低（越难打）权重越大；再掺 20% 均匀采样防止过拟合。
    pub fn sample(&self, r: &mut sim::rng::Rng) -> Option<usize> {
        let n = self.snaps.len();
        if n == 0 {
            return None;
        }
        if r.f32() < 0.2 {
            return Some((r.f32() * n as f32) as usize % n);
        }
        let mut w = Vec::with_capacity(n);
        let mut s = 0.0;
        for i in 0..n {
            let wi = (1.0 - self.winrate[i]).powi(2) + 0.05;
            w.push(wi);
            s += wi;
        }
        let mut x = r.f32() * s;
        for i in 0..n {
            x -= w[i];
            if x <= 0.0 {
                return Some(i);
            }
        }
        Some(n - 1)
    }

    pub fn update_winrate(&mut self, idx: usize, won: bool, alpha: f32) {
        if idx < self.winrate.len() {
            let target = if won { 1.0 } else { 0.0 };
            self.winrate[idx] += alpha * (target - self.winrate[idx]);
        }
    }
}

/// 标准 ELO 更新。
pub fn elo_update(a: &mut f32, b: &mut f32, score_a: f32, k: f32) {
    let ea = 1.0 / (1.0 + 10f32.powf((*b - *a) / 400.0));
    let d = k * (score_a - ea);
    *a += d;
    *b -= d;
}
