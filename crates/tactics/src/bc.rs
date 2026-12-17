//! P3：行为克隆的骨架——把"人在这个局面把球传到哪"学成一个线性模型。
//!
//! 关键设计：特征与标签都在**持球者的进攻参考系**里（u 指向对方球门中心，v 是左侧），
//! 这样模型与球场位置、进攻方向无关，可以直接搬进模拟器（每个 agent 的观测本来就是
//! 旋转不变的局部坐标）。

use crate::statsbomb::{Event, Match};

pub const NF: usize = 12;

/// 一次"传球决策"的样本：状态特征 + 在进攻参考系里的落点偏移。
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    pub feat: [f32; NF],
    pub target: [f32; 2],
}

fn attack_frame(p: [f64; 2], goal: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    let dx = goal[0] - p[0];
    let dy = goal[1] - p[1];
    let d = (dx * dx + dy * dy).sqrt().max(1e-6);
    let u = [dx / d, dy / d];
    let v = [u[1], -u[0]];
    (u, v)
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// 由持球者、球门、场上站位构建特征。`mates`/`opp` 可以是空的（没有 360 帧时）。
pub fn features(p: [f64; 2], vel: [f64; 2], goal: [f64; 2], mates: &[[f64; 2]], opp: &[[f64; 2]]) -> [f32; NF] {
    let (u, v) = attack_frame(p, goal);
    let dg = (dot([goal[0] - p[0], goal[1] - p[1]], [goal[0] - p[0], goal[1] - p[1]])).sqrt().max(1e-3);
    let press = opp
        .iter()
        .map(|o| ((o[0] - p[0]).powi(2) + (o[1] - p[1]).powi(2)).sqrt())
        .fold(f64::INFINITY, f64::min);
    let press = if press.is_finite() { press } else { 10.0 };
    let n_opp5 = opp.iter().filter(|o| ((o[0] - p[0]).powi(2) + (o[1] - p[1]).powi(2)).sqrt() < 5.0).count() as f64;
    let n_mate15 = mates.iter().filter(|m| ((m[0] - p[0]).powi(2) + (m[1] - p[1]).powi(2)).sqrt() < 15.0).count() as f64;

    let mut best_u = -999.0f64;
    let mut best_v = 0.0f64;
    let mut nearest_u = 0.0f64;
    let mut nearest_d = f64::INFINITY;
    for m in mates {
        let rel = [m[0] - p[0], m[1] - p[1]];
        let a = dot(rel, u);
        let b = dot(rel, v);
        if a > best_u {
            best_u = a;
            best_v = b;
        }
        let d = (rel[0] * rel[0] + rel[1] * rel[1]).sqrt();
        if d < nearest_d {
            nearest_d = d;
            nearest_u = a;
        }
    }
    if !best_u.is_finite() {
        best_u = 0.0;
    }
    if !nearest_d.is_finite() {
        nearest_d = 0.0;
    }
    let def_line = opp.iter().map(|o| dot([o[0] - p[0], o[1] - p[1]], u)).fold(-999.0f64, f64::max);
    let def_line = if def_line > -900.0 { def_line } else { 0.0 };

    let ang = (dot([goal[0] - p[0], goal[1] - p[1]], v) / dg).abs().asin() / std::f64::consts::PI;

    #[rustfmt::skip]
    let f = [
        1.0,
        dg / 50.0,
        press / 10.0,
        n_opp5 / 5.0,
        n_mate15 / 5.0,
        (vel[0] * vel[0] + vel[1] * vel[1]).sqrt() / 7.0,
        if p[0] < 52.5 { 1.0 } else { 0.0 },
        best_u / 30.0,
        best_v / 30.0,
        nearest_u / 20.0,
        ang,
        def_line / 20.0,
    ];
    let mut out = [0.0f32; NF];
    for i in 0..NF {
        out[i] = f[i] as f32;
    }
    out
}

/// 从真实事件里抽样本：只取"成功的传球"，标签是落点在进攻参考系里的偏移。
/// 站位用 360 帧（只有 8 场有），缺了就用空集合（压力特征失效，会在报告里注明）。
pub fn from_match(m: &Match, use_360: bool) -> Vec<Sample> {
    let mut out = Vec::new();
    for e in &m.events {
        let Some(loc) = e.location else { continue };
        let Some(team) = e.team.as_ref() else { continue };
        // StatsBomb 的事件坐标恒为"该队进攻方向"：x 0→105
        let goal = [105.0, 34.0];
        let p = [loc[0], loc[1]];
        if e.kind.name != "Pass" {
            continue;
        }
        let Some(pass) = e.pass.as_ref() else { continue };
        if pass.outcome.is_some() {
            continue;
        }
        let Some(end) = pass.end_location.as_ref() else { continue };
        if end.len() < 2 {
            continue;
        }
        let (u, v) = attack_frame(p, goal);
        let rel = [end[0] - p[0], end[1] - p[1]];
        let (mates, opp) = if use_360 {
            match m.frames.get(&e.id) {
                Some(fr) => {
                    let mut mates = Vec::new();
                    let mut opp = Vec::new();
                    for fp in &fr.freeze_frame {
                        if fp.actor {
                            continue;
                        }
                        let at = [fp.location[0], fp.location[1]];
                        if fp.teammate {
                            mates.push(at);
                        } else {
                            opp.push(at);
                        }
                    }
                    (mates, opp)
                }
                None => (Vec::new(), Vec::new()),
            }
        } else {
            (Vec::new(), Vec::new())
        };
        let _ = team;
        out.push(Sample {
            feat: features(p, [0.0, 0.0], goal, &mates, &opp),
            target: [(dot(rel, u) / 30.0) as f32, (dot(rel, v) / 30.0) as f32],
        });
    }
    out
}

/// 岭回归：闭式解 (XᵀX + λI) w = Xᵀ y，两个输出（du, dv）共用一次分解。
#[derive(Debug, Clone)]
pub struct Ridge {
    pub w: [[f32; NF]; 2],
    pub rmse: [f32; 2],
    pub r2: [f32; 2],
    pub n_train: usize,
    pub n_test: usize,
}

fn solve(a: &mut [[f64; NF]], b: &mut [[f64; 2]], n: usize) {
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        if d.abs() < 1e-12 {
            continue;
        }
        for k in col..n {
            a[col][k] /= d;
        }
        for k in 0..2 {
            b[col][k] /= d;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f.abs() < 1e-15 {
                continue;
            }
            for k in col..n {
                a[r][k] -= f * a[col][k];
            }
            for k in 0..2 {
                b[r][k] -= f * b[col][k];
            }
        }
    }
}

pub fn train(samples: &[Sample], lambda: f64, holdout_every: usize) -> Ridge {
    let mut train: Vec<&Sample> = Vec::new();
    let mut test: Vec<&Sample> = Vec::new();
    for (i, s) in samples.iter().enumerate() {
        if i % holdout_every == 0 { test.push(s) } else { train.push(s) }
    }
    let mut xtx = [[0.0f64; NF]; NF];
    let mut xty = [[0.0f64; 2]; NF];
    for s in &train {
        for i in 0..NF {
            for j in 0..NF {
                xtx[i][j] += s.feat[i] as f64 * s.feat[j] as f64;
            }
            for k in 0..2 {
                xty[i][k] += s.feat[i] as f64 * s.target[k] as f64;
            }
        }
    }
    for i in 0..NF {
        xtx[i][i] += lambda;
    }
    solve(&mut xtx, &mut xty, NF);
    let mut w = [[0.0f32; NF]; 2];
    for i in 0..NF {
        for k in 0..2 {
            w[k][i] = xty[i][k] as f32;
        }
    }
    // 在留出集上评估
    let mut se = [0.0f64; 2];
    let mut mean = [0.0f64; 2];
    let mut var = [0.0f64; 2];
    for s in &test {
        for k in 0..2 {
            mean[k] += s.target[k] as f64;
        }
    }
    if !test.is_empty() {
        for k in 0..2 {
            mean[k] /= test.len() as f64;
        }
    }
    for s in &test {
        for k in 0..2 {
            var[k] += (s.target[k] as f64 - mean[k]).powi(2);
        }
    }
    let mut rmse = [0.0f32; 2];
    let mut r2 = [0.0f32; 2];
    for s in &test {
        for k in 0..2 {
            let pred: f64 = (0..NF).map(|i| w[k][i] as f64 * s.feat[i] as f64).sum();
            se[k] += (pred - s.target[k] as f64).powi(2);
        }
    }
    if !test.is_empty() {
        for k in 0..2 {
            rmse[k] = (se[k] / test.len() as f64).sqrt() as f32;
            r2[k] = if var[k] > 1e-9 { (1.0 - se[k] / var[k]) as f32 } else { 0.0 };
        }
    }
    Ridge { w, rmse, r2, n_train: train.len(), n_test: test.len() }
}

/// 生成可以直接 `include!` 进模拟器的参数文件。
pub fn emit_params(r: &Ridge) -> String {
    let mut s = String::new();
    s.push_str("// 由 `football-p1 bc` 自动生成，勿手改。\n");
    s.push_str(&format!("pub const BC_NF: usize = {};\n", NF));
    s.push_str("pub const BC_W: [[f32; BC_NF]; 2] = [\n");
    for k in 0..2 {
        s.push_str("    [");
        for i in 0..NF {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&format!("{:.6}", r.w[k][i]));
        }
        s.push_str("],\n");
    }
    s.push_str("];\n");
    s
}

pub fn _unused(_: &Event) {}

// ---------------------------------------------------------------------------
// 候选打分版（条件 logit）：P(选 j | 局面) = exp(w·φ_j) / Σ_k exp(w·φ_k)
// 这才是行为克隆的正确形式——动作空间是"传给场上哪个人"，而不是回归一个坐标。
// ---------------------------------------------------------------------------

pub const CF: usize = 6;

/// 单个候选队友的特征（都在持球者的进攻参考系里）。
pub fn cand_feat(p: [f64; 2], u: [f64; 2], v: [f64; 2], c: [f64; 2], opp: &[[f64; 2]], goal: [f64; 2]) -> [f32; CF] {
    let rel = [c[0] - p[0], c[1] - p[1]];
    let du = dot(rel, u);
    let dv = dot(rel, v);
    let dist = (rel[0] * rel[0] + rel[1] * rel[1]).sqrt().max(1e-3);
    // 线路是否被封：对手离"持球者→候选"这条线段是否小于 2 m
    let mut blocked = 0.0f64;
    for o in opp {
        let orel = [o[0] - p[0], o[1] - p[1]];
        let t = (dot(orel, rel) / (dist * dist)).clamp(0.0, 1.0);
        if t <= 0.05 || t >= 0.95 {
            continue;
        }
        let px = p[0] + rel[0] * t;
        let py = p[1] + rel[1] * t;
        if ((o[0] - px).powi(2) + (o[1] - py).powi(2)).sqrt() < 2.0 {
            blocked = 1.0;
            break;
        }
    }
    let cg = [goal[0] - c[0], goal[1] - c[1]];
    let cgd = (cg[0] * cg[0] + cg[1] * cg[1]).sqrt().max(1e-3);
    let ang = dot([c[0] - p[0], c[1] - p[1]], u) / dist; // 候选有多"朝前"
    [
        1.0,
        (du / 30.0) as f32,
        (dv / 30.0) as f32,
        (dist / 30.0) as f32,
        blocked as f32,
        ((1.0 - cgd / 105.0) + (ang * 0.5)) as f32,
    ]
}

#[derive(Debug, Clone)]
pub struct CandSet {
    pub feats: Vec<[f32; CF]>,
    pub label: usize,
}

#[derive(Debug, Clone)]
pub struct CondLogit {
    pub w: [f32; CF],
    pub train_acc: f32,
    pub test_acc: f32,
    pub nll: f32,
    pub n_train: usize,
    pub n_test: usize,
}

fn softmax(s: &[f32]) -> Vec<f32> {
    let m = s.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
    let z: f32 = e.iter().sum();
    if z <= 0.0 {
        return vec![1.0 / s.len() as f32; s.len()];
    }
    e.iter().map(|x| x / z).collect()
}

pub fn train_cond(sets: &[CandSet], lr: f32, iters: usize, l2: f32) -> CondLogit {
    let mut w = [0.0f32; CF];
    let mut train: Vec<&CandSet> = Vec::new();
    let mut test: Vec<&CandSet> = Vec::new();
    for (i, s) in sets.iter().enumerate() {
        if i % 8 == 0 {
            test.push(s);
        } else {
            train.push(s);
        }
    }
    for _ in 0..iters {
        let mut grad = [0.0f32; CF];
        for s in &train {
            let score: Vec<f32> = s.feats.iter().map(|f| (0..CF).map(|k| w[k] * f[k]).sum()).collect();
            let p = softmax(&score);
            for (k, f) in s.feats.iter().enumerate() {
                let g = p[k] - if k == s.label { 1.0 } else { 0.0 };
                for d in 0..CF {
                    grad[d] += g * f[d];
                }
            }
        }
        let n = train.len().max(1) as f32;
        for d in 0..CF {
            w[d] -= lr * (grad[d] / n + l2 * w[d]);
        }
    }
    let mut acc = |v: &[&CandSet]| -> f32 {
        if v.is_empty() {
            return 0.0;
        }
        let mut ok = 0;
        for s in v {
            let score: Vec<f32> = s.feats.iter().map(|f| (0..CF).map(|k| w[k] * f[k]).sum()).collect();
            let best = (0..score.len()).max_by(|a, b| score[*a].partial_cmp(&score[*b]).unwrap()).unwrap_or(0);
            if best == s.label {
                ok += 1;
            }
        }
        ok as f32 / v.len() as f32
    };
    let train_acc = acc(&train);
    let test_acc = acc(&test);
    // 留出集平均负对数似然
    let mut nll = 0.0f32;
    for s in &test {
        let score: Vec<f32> = s.feats.iter().map(|f| (0..CF).map(|k| w[k] * f[k]).sum()).collect();
        let p = softmax(&score);
        nll += -p[s.label].max(1e-6).ln();
    }
    if !test.is_empty() {
        nll /= test.len() as f32;
    }
    CondLogit { w, train_acc, test_acc, nll, n_train: train.len(), n_test: test.len() }
}

/// 从 360 帧构建候选集：候选 = 该帧所有队友；标签 = 落点最近的队友（< 6 m 才算）。
pub fn cond_from_match(m: &Match) -> Vec<CandSet> {
    let mut out = Vec::new();
    for e in &m.events {
        if e.kind.name != "Pass" {
            continue;
        }
        let Some(pass) = e.pass.as_ref() else { continue };
        if pass.outcome.is_some() {
            continue;
        }
        let Some(end) = pass.end_location.as_ref() else { continue };
        if end.len() < 2 {
            continue;
        }
        let Some(loc) = e.location else { continue };
        let Some(fr) = m.frames.get(&e.id) else { continue };
        let p = [loc[0], loc[1]];
        let goal = [105.0, 34.0];
        let (u, v) = attack_frame(p, goal);
        let mut mates = Vec::new();
        let mut opp = Vec::new();
        for fp in &fr.freeze_frame {
            if fp.actor {
                continue;
            }
            let at = [fp.location[0], fp.location[1]];
            if fp.teammate {
                mates.push(at);
            } else {
                opp.push(at);
            }
        }
        if mates.len() < 3 {
            continue;
        }
        // 标签：离落点最近的队友
        let mut best = usize::MAX;
        let mut best_d = 6.0f64;
        for (i, c) in mates.iter().enumerate() {
            let d = ((c[0] - end[0]).powi(2) + (c[1] - end[1]).powi(2)).sqrt();
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        if best == usize::MAX {
            continue;
        }
        let feats: Vec<[f32; CF]> = mates.iter().map(|c| cand_feat(p, u, v, *c, &opp, goal)).collect();
        out.push(CandSet { feats, label: best });
    }
    out
}

pub fn emit_cond(r: &CondLogit) -> String {
    let mut s = String::new();
    s.push_str("// 由 `football-p1 bc` 自动生成，勿手改。\n");
    s.push_str(&format!("pub const BC_CF: usize = {};\n", CF));
    s.push_str("pub const BC_CW: [f32; BC_CF] = [");
    for i in 0..CF {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("{:.6}", r.w[i]));
    }
    s.push_str("];\n");
    s
}
