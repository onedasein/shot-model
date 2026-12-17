//! PPO：收集 → GAE → 裁剪目标 + 熵正则 + 价值损失 → Adam。

use crate::env::OBS;
use crate::nn::{Adam, Cache, Grads, Mlp};

#[derive(Clone)]
pub struct Sample {
    pub obs: Vec<f32>,
    pub act: usize,
    pub logp: f32,
    pub v: f32,
    pub r: f32,
    pub adv: f32,
    pub ret: f32,
}

pub struct Episode {
    pub traj: [Vec<Sample>; 2],
    /// 本局是否"过掉后卫"（1v1 阶段才有意义）
    pub beat: bool,
    /// 每队射门数
    pub shots: [u16; 2],
    /// 2v2 里的二过一次数
    pub one_two: u16,
    /// 本局传球次数（含失败）
    pub passes: [u16; 2],
    /// 9→10 / 10→9 的传球次数（二过一的两半）
    pub pass_9_10: u16,
    pub pass_10_9: u16,
}

#[derive(Clone)]
pub struct PpoCfg {
    pub gamma: f32,
    pub lam: f32,
    pub clip: f32,
    pub ent: f32,
    pub vf: f32,
    pub epochs: u32,
    pub mb: usize,
}

impl Default for PpoCfg {
    fn default() -> Self {
        PpoCfg {
            gamma: 0.995,
            lam: 0.95,
            clip: 0.2,
            ent: 0.05,
            vf: 0.5,
            epochs: 4,
            mb: 512,
        }
    }
}

/// 一条轨迹的 GAE + 回报。
pub fn gae(tr: &mut [Sample], cfg: &PpoCfg) {
    let n = tr.len();
    let mut adv = 0.0f32;
    let mut next_v = 0.0f32;
    for t in (0..n).rev() {
        let delta = tr[t].r + cfg.gamma * next_v - tr[t].v;
        adv = delta + cfg.gamma * cfg.lam * adv;
        tr[t].adv = adv;
        tr[t].ret = adv + tr[t].v;
        next_v = tr[t].v;
    }
}

pub fn normalize_pool(pool: &mut [Sample]) {
    let n = pool.len();
    if n == 0 { return; }
    let mut s = 0.0f32;
    let mut s2 = 0.0f32;
    for x in pool.iter() { s += x.adv; s2 += x.adv * x.adv; }
    let mean = s / n as f32;
    let sd = ((s2 / n as f32 - mean * mean).max(1e-6)).sqrt();
    for x in pool.iter_mut() { x.adv = (x.adv - mean) / (sd + 1e-8); }
}

#[allow(dead_code)]
pub fn normalize_adv(eps: &mut [Episode]) {
    let mut n = 0usize;
    let mut s = 0.0f32;
    let mut s2 = 0.0f32;
    for e in eps.iter() {
        for tr in e.traj.iter() {
            for x in tr.iter() {
                s += x.adv;
                s2 += x.adv * x.adv;
                n += 1;
            }
        }
    }
    if n == 0 {
        return;
    }
    let mean = s / n as f32;
    let var = (s2 / n as f32 - mean * mean).max(1e-6);
    let sd = var.sqrt();
    for e in eps.iter_mut() {
        for tr in e.traj.iter_mut() {
            for x in tr.iter_mut() {
                x.adv = (x.adv - mean) / (sd + 1e-8);
            }
        }
    }
}

pub fn train_epochs(model: &mut Mlp, adam: &mut Adam, eps: &mut [Episode], cfg: &PpoCfg) -> (f32, f32, f32) {
    let mut pool: Vec<Sample> = Vec::new();
    for e in eps.iter_mut() {
        for tr in e.traj.iter_mut() {
            gae(tr, cfg);
            pool.extend(tr.drain(..));
        }
    }
    normalize_pool(&mut pool);
    let n = pool.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut rng = sim::rng::Rng::new(0x5eed_1234 ^ n as u64);
    let mut pl = 0.0;
    let mut vl = 0.0;
    let mut ent_sum = 0.0;
    let mut seen = 0usize;
    let mut cache = Cache {
        h1: vec![0.0; model.h],
        h2: vec![0.0; model.h],
        logits: vec![0.0; model.n_act],
        p: vec![0.0; model.n_act],
        v: 0.0,
    };
    let mut g = Grads::zeros_like(model);
    for _ in 0..cfg.epochs {
        let mut idx: Vec<usize> = (0..n).collect();
        for k in (1..idx.len()).rev() {
            let j = (rng.f32() * (k + 1) as f32) as usize % (k + 1);
            idx.swap(k, j);
        }
        for chunk in idx.chunks(cfg.mb) {
            g.clear();
            let inv = 1.0 / chunk.len() as f32;
            for &si in chunk {
                let s = &pool[si];
                let x = &s.obs[..OBS];
                model.forward(x, &mut cache);
                let p = cache.p[s.act].max(1e-8);
                let logp = p.ln();
                let ratio = (logp - s.logp).exp();
                let clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip);
                let surr1 = ratio * s.adv;
                let surr2 = clipped * s.adv;
                let take_unclipped = surr1 <= surr2;
                let dlogp = if take_unclipped { -s.adv * ratio } else { 0.0 };
                // 熵
                let mut ent = 0.0f32;
                for k in 0..model.n_act {
                    let pk = cache.p[k];
                    if pk > 1e-8 {
                        ent -= pk * pk.ln();
                    }
                }
                ent_sum += ent;
                let mut dlogits = vec![0.0f32; model.n_act];
                for k in 0..model.n_act {
                    let onehot = if k == s.act { 1.0 } else { 0.0 };
                    // 策略梯度项
                    let mut dz = dlogp * (onehot - cache.p[k]);
                    // 熵项：d(-c*H)/dz_k = c·p_k·(ln p_k + H)
                    if cache.p[k] > 1e-8 {
                        dz += cfg.ent * cache.p[k] * (cache.p[k].ln() + ent);
                    }
                    dlogits[k] = dz;
                }
                let dv = cfg.vf * (cache.v - s.ret);
                pl += -surr1.min(surr2);
                vl += 0.5 * (cache.v - s.ret).powi(2);
                acct(&mut g, model, x, &cache, &dlogits, dv);
                seen += 1;
            }
            adam.step(model, &mut g);
        }
    }
    let d = seen.max(1) as f32;
    (pl / d, vl / d, ent_sum / d)
}

fn acct(g: &mut Grads, m: &Mlp, x: &[f32], c: &Cache, dlogits: &[f32], dv: f32) {
    m.backward(x, c, dlogits, dv, g);
}
