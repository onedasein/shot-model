//! 一个够用的两层 MLP：手写前向 + 反向 + Adam。
//! 不做自动微分——参数少、结构固定，手推比引框架快得多。

use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct Mlp {
    pub d_in: usize,
    pub h: usize,
    pub n_act: usize,
    pub w1: Vec<f32>, // h x d_in
    pub b1: Vec<f32>,
    pub w2: Vec<f32>, // h x h
    pub b2: Vec<f32>,
    pub wp: Vec<f32>, // n_act x h
    pub bp: Vec<f32>,
    pub wv: Vec<f32>, // 1 x h
    pub bv: Vec<f32>,
}

/// 前向的中间结果，反向传播要用。
pub struct Cache {
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    pub logits: Vec<f32>,
    pub p: Vec<f32>,
    pub v: f32,
}

impl Mlp {
    pub fn new(d_in: usize, h: usize, n_act: usize, seed: u64) -> Mlp {
        let mut r = sim::rng::Rng::new(seed);
        let mut init = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| (r.f32() * 2.0 - 1.0) * scale).collect()
        };
        let s1 = (6.0 / d_in as f32).sqrt();
        let s2 = (6.0 / h as f32).sqrt();
        Mlp {
            d_in,
            h,
            n_act,
            w1: init(h * d_in, s1),
            b1: vec![0.0; h],
            w2: init(h * h, s2),
            b2: vec![0.0; h],
            wp: init(n_act * h, s2),
            bp: vec![0.0; n_act],
            wv: init(h, s2),
            bv: vec![0.0; 1],
        }
    }

    pub fn n_params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len() + self.wp.len() + self.bp.len() + self.wv.len() + 1
    }

    pub fn forward(&self, x: &[f32], c: &mut Cache) {
        let h = self.h;
        c.h1.resize(h, 0.0);
        for o in 0..h {
            let row = &self.w1[o * self.d_in..(o + 1) * self.d_in];
            let mut s = self.b1[o];
            for k in 0..self.d_in {
                s += row[k] * x[k];
            }
            c.h1[o] = s.tanh();
        }
        c.h2.resize(h, 0.0);
        for o in 0..h {
            let row = &self.w2[o * h..(o + 1) * h];
            let mut s = self.b2[o];
            for k in 0..h {
                s += row[k] * c.h1[k];
            }
            c.h2[o] = s.tanh();
        }
        c.logits.resize(self.n_act, 0.0);
        for o in 0..self.n_act {
            let row = &self.wp[o * h..(o + 1) * h];
            let mut s = self.bp[o];
            for k in 0..h {
                s += row[k] * c.h2[k];
            }
            c.logits[o] = s;
        }
        softmax(&mut c.logits, &mut c.p);
        let mut v = self.bv[0];
        for k in 0..h {
            v += self.wv[k] * c.h2[k];
        }
        c.v = v;
    }

    /// dlogits（未含 softmax 反传）与 dv 已经算好，累加到 grads。
    pub fn backward(&self, x: &[f32], c: &Cache, dlogits: &[f32], dv: f32, g: &mut Grads) {
        let h = self.h;
        let mut dh2 = vec![0.0f32; h];
        for o in 0..self.n_act {
            let d = dlogits[o];
            if d != 0.0 {
                for k in 0..h {
                    g.wp[o * h + k] += d * c.h2[k];
                }
                g.bp[o] += d;
                for k in 0..h {
                    dh2[k] += self.wp[o * h + k] * d;
                }
            }
        }
        if dv != 0.0 {
            for k in 0..h {
                g.wv[k] += dv * c.h2[k];
                dh2[k] += self.wv[k] * dv;
            }
            g.bv[0] += dv;
        }
        for k in 0..h {
            dh2[k] *= 1.0 - c.h2[k] * c.h2[k];
        }
        let mut dh1 = vec![0.0f32; h];
        for o in 0..h {
            let d = dh2[o];
            if d != 0.0 {
                for k in 0..h {
                    g.w2[o * h + k] += d * c.h1[k];
                }
                g.b2[o] += d;
                for k in 0..h {
                    dh1[k] += self.w2[o * h + k] * d;
                }
            }
        }
        for k in 0..h {
            dh1[k] *= 1.0 - c.h1[k] * c.h1[k];
        }
        for o in 0..h {
            let d = dh1[o];
            if d != 0.0 {
                for k in 0..self.d_in {
                    g.w1[o * self.d_in + k] += d * x[k];
                }
                g.b1[o] += d;
            }
        }
    }
}

pub fn softmax(z: &mut [f32], p: &mut Vec<f32>) {
    let mut m = f32::NEG_INFINITY;
    for &v in z.iter() {
        if v > m {
            m = v;
        }
    }
    let mut s = 0.0;
    p.resize(z.len(), 0.0);
    for k in 0..z.len() {
        let e = (z[k] - m).exp();
        p[k] = e;
        s += e;
    }
    let inv = 1.0 / s.max(1e-12);
    for k in 0..p.len() {
        p[k] *= inv;
    }
}

#[derive(Clone, Default)]
pub struct Grads {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub wp: Vec<f32>,
    pub bp: Vec<f32>,
    pub wv: Vec<f32>,
    pub bv: Vec<f32>,
}

impl Grads {
    pub fn zeros_like(m: &Mlp) -> Grads {
        Grads {
            w1: vec![0.0; m.w1.len()],
            b1: vec![0.0; m.b1.len()],
            w2: vec![0.0; m.w2.len()],
            b2: vec![0.0; m.b2.len()],
            wp: vec![0.0; m.wp.len()],
            bp: vec![0.0; m.bp.len()],
            wv: vec![0.0; m.wv.len()],
            bv: vec![0.0; 1],
        }
    }
    pub fn clear(&mut self) {
        for v in self.w1.iter_mut().chain(self.b1.iter_mut()).chain(self.w2.iter_mut()).chain(self.b2.iter_mut()).chain(self.wp.iter_mut()).chain(self.bp.iter_mut()).chain(self.wv.iter_mut()) {
            *v = 0.0;
        }
        self.bv[0] = 0.0;
    }
    /// 全局 L2 范数（做梯度裁剪用）
    pub fn norm(&self) -> f32 {
        let mut s = self.bv[0] * self.bv[0];
        for v in self.w1.iter().chain(self.b1.iter()).chain(self.w2.iter()).chain(self.b2.iter()).chain(self.wp.iter()).chain(self.bp.iter()).chain(self.wv.iter()) {
            s += v * v;
        }
        s.sqrt()
    }
    pub fn scale(&mut self, k: f32) {
        for v in self.w1.iter_mut().chain(self.b1.iter_mut()).chain(self.w2.iter_mut()).chain(self.b2.iter_mut()).chain(self.wp.iter_mut()).chain(self.bp.iter_mut()).chain(self.wv.iter_mut()) {
            *v *= k;
        }
        self.bv[0] *= k;
    }
}

/// Adam 优化器（每个参数一份动量），带梯度裁剪。
pub struct Adam {
    pub lr: f32,
    pub b1: f32,
    pub b2: f32,
    pub eps: f32,
    pub t: u32,
    m: Grads,
    v: Grads,
    pub clip: f32,
}

impl Adam {
    pub fn new(m: &Mlp, lr: f32) -> Adam {
        Adam {
            lr,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            t: 0,
            m: Grads::zeros_like(m),
            v: Grads::zeros_like(m),
            clip: 0.5,
        }
    }

    fn step_vec(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, b1: f32, b2: f32, eps: f32, bc1: f32, bc2: f32) {
        for k in 0..p.len() {
            m[k] = b1 * m[k] + (1.0 - b1) * g[k];
            v[k] = b2 * v[k] + (1.0 - b2) * g[k] * g[k];
            let mh = m[k] / bc1;
            let vh = v[k] / bc2;
            p[k] -= lr * mh / (vh.sqrt() + eps);
        }
    }

    pub fn step(&mut self, m: &mut Mlp, g: &mut Grads) {
        let n = g.norm();
        if self.clip > 0.0 && n > self.clip {
            g.scale(self.clip / n);
        }
        self.t += 1;
        let bc1 = 1.0 - self.b1.powi(self.t as i32);
        let bc2 = 1.0 - self.b2.powi(self.t as i32);
        let (lr, b1, b2, eps) = (self.lr, self.b1, self.b2, self.eps);
        Self::step_vec(&mut m.w1, &g.w1, &mut self.m.w1, &mut self.v.w1, lr, b1, b2, eps, bc1, bc2);
        Self::step_vec(&mut m.b1, &g.b1, &mut self.m.b1, &mut self.v.b1, lr, b1, b2, eps, bc1, bc2);
        Self::step_vec(&mut m.w2, &g.w2, &mut self.m.w2, &mut self.v.w2, lr, b1, b2, eps, bc1, bc2);
        Self::step_vec(&mut m.b2, &g.b2, &mut self.m.b2, &mut self.v.b2, lr, b1, b2, eps, bc1, bc2);
        Self::step_vec(&mut m.wp, &g.wp, &mut self.m.wp, &mut self.v.wp, lr, b1, b2, eps, bc1, bc2);
        Self::step_vec(&mut m.bp, &g.bp, &mut self.m.bp, &mut self.v.bp, lr, b1, b2, eps, bc1, bc2);
        Self::step_vec(&mut m.wv, &g.wv, &mut self.m.wv, &mut self.v.wv, lr, b1, b2, eps, bc1, bc2);
        Self::step_vec(&mut m.bv, &g.bv, &mut self.m.bv, &mut self.v.bv, lr, b1, b2, eps, bc1, bc2);
    }
}
