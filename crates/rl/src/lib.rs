//! P4：PPO 自博弈骨架。
//! 结构：env（观测/动作/奖励）→ nn（手写 MLP + Adam）→ ppo（GAE + 裁剪目标）→ pool（对手池）。
//!
//! 刻意保持"零框架"：手推的反向传播只有 60 行，比引 PyTorch 省掉一整个 Python 运行时。

pub mod env;
pub mod train { pub use super::run; }
pub mod nn;
pub mod pool;
pub mod ppo;

use std::sync::Arc;

use env::{Env, NACT, OBS};
use nn::{Adam, Cache, Mlp};
use ppo::{Episode, PpoCfg, Sample};

pub const HID: usize = 128;

/// 用当前模型跑一局自博弈（两队共用一套权重），返回轨迹与最终比分。
pub fn rollout_selfplay(model: &Mlp, seed: u64, ticks_per_dec: u32, max_ticks: u32, lambda: f32, stage: env::Stage) -> (Episode, [u32; 2]) {
    let mut env = Env::with_stage(seed, ticks_per_dec, max_ticks, lambda, stage);
    let mut traj: [Vec<Sample>; 2] = [Vec::new(), Vec::new()];
    let mut rng = sim::rng::Rng::new(seed ^ 0xabcdef);
    let mut cache = Cache {
        h1: vec![0.0; model.h],
        h2: vec![0.0; model.h],
        logits: vec![0.0; model.n_act],
        p: vec![0.0; model.n_act],
        v: 0.0,
    };
    loop {
        let obs = env.obs();
        let mut acts = [0usize; sim::N];
        for i in 0..sim::N {
            let t = sim::team_of(i) as usize;
            let m = env.mask(i);
            model.forward(&obs[i], &mut cache);
            // 掩码采样
            let mut best = 0usize;
            let mut bestp = -1.0;
            for a in 0..NACT {
                if m[a] && cache.p[a] > bestp {
                    bestp = cache.p[a];
                    best = a;
                }
            }
            let u = rng.f32();
            let mut acc = 0.0;
            let mut chosen = best;
            let sum: f32 = (0..NACT).filter(|&a| m[a]).map(|a| cache.p[a]).sum();
            let sum = sum.max(1e-8);
            for a in 0..NACT {
                if !m[a] {
                    continue;
                }
                acc += cache.p[a] / sum;
                if u <= acc {
                    chosen = a;
                    break;
                }
            }
            // 重新前向一次拿 logp（用归一化后的掩码概率）
            model.forward(&obs[i], &mut cache);
            let lp = (cache.p[chosen] / sum).max(1e-8).ln();
            traj[t].push(Sample {
                obs: obs[i].to_vec(),
                act: chosen,
                logp: lp,
                v: cache.v,
                r: 0.0,
                adv: 0.0,
                ret: 0.0,
            });
            acts[i] = chosen;
        }
        let (r, done) = env.step(&acts);
        // 团队奖励平摊到本次决策该队的 11 个样本上。
        // 只记到"最后一个样本"会让 10 名队友的 advantage 恒为 0（信用分配失效）。
        for t in 0..2 {
            let n = traj[t].len();
            if n >= sim::TEAM_SIZE && r[t] != 0.0 {
                let share = r[t] / sim::TEAM_SIZE as f32;
                for smp in traj[t][n - sim::TEAM_SIZE..].iter_mut() {
                    smp.r += share;
                }
            }
        }
        if done {
            return (
                Episode {
                    traj,
                    beat: env.beat,
                    shots: [env.eng.stats.shots[0] as u16, env.eng.stats.shots[1] as u16],
                    one_two: env.one_two as u16,
                    passes: [env.eng.stats.passes[0] as u16, env.eng.stats.passes[1] as u16],
                    pass_9_10: env.pass_9_10 as u16,
                    pass_10_9: env.pass_10_9 as u16,
                },
                [env.eng.st.score[0] as u32, env.eng.st.score[1] as u32],
            );
        }
    }
}

/// 用模型打脚本对手（脚本只接管客队），返回 (回报, 比分, 轨迹)。
pub fn rollout_vs_script(model: &Mlp, seed: u64, ticks_per_dec: u32, max_ticks: u32, script: sim::Script, stage: env::Stage) -> (f32, [u32; 2], Episode, sim::Engine) {
    let mut env = Env::with_stage(seed, ticks_per_dec, max_ticks, 0.0, stage);
    let mut traj: [Vec<Sample>; 2] = [Vec::new(), Vec::new()];
    let mut rng = sim::rng::Rng::new(seed ^ 0x1234567);
    let mut cache = Cache {
        h1: vec![0.0; model.h],
        h2: vec![0.0; model.h],
        logits: vec![0.0; model.n_act],
        p: vec![0.0; model.n_act],
        v: 0.0,
    };
    let mut ret = 0.0f32;
    loop {
        let obs = env.obs();
        let scripted = sim::policy::decide(&env.eng.st, [script, script]);
        let mut acts = [0usize; sim::N];
        for i in 0..sim::N {
            let t = sim::team_of(i);
            if t == 1 {
                // 脚本队：把 sim::Action 映射回离散动作（只对齐常用几类）
                acts[i] = map_script(&env, i, scripted[i]);
                continue;
            }
            let m = env.mask(i);
            model.forward(&obs[i], &mut cache);
            let sum: f32 = (0..NACT).filter(|&a| m[a]).map(|a| cache.p[a]).sum::<f32>().max(1e-8);
            let u = rng.f32();
            let mut acc = 0.0;
            let mut chosen = 0usize;
            for a in 0..NACT {
                if !m[a] {
                    continue;
                }
                acc += cache.p[a] / sum;
                if u <= acc {
                    chosen = a;
                    break;
                }
            }
            traj[0].push(Sample {
                obs: obs[i].to_vec(),
                act: chosen,
                logp: (cache.p[chosen] / sum).max(1e-8).ln(),
                v: cache.v,
                r: 0.0,
                adv: 0.0,
                ret: 0.0,
            });
            acts[i] = chosen;
        }
        let (r, done) = env.step(&acts);
        ret += r[0];
        {
            let n = traj[0].len();
            if n >= sim::TEAM_SIZE && r[0] != 0.0 {
                let share = r[0] / sim::TEAM_SIZE as f32;
                for smp in traj[0][n - sim::TEAM_SIZE..].iter_mut() {
                    smp.r += share;
                }
            }
        }
        if done {
            let sc = [env.eng.st.score[0] as u32, env.eng.st.score[1] as u32];
            let ep = Episode {
                traj,
                beat: env.beat,
                shots: [env.eng.stats.shots[0] as u16, env.eng.stats.shots[1] as u16],
                one_two: env.one_two as u16,
                passes: [env.eng.stats.passes[0] as u16, env.eng.stats.passes[1] as u16],
                pass_9_10: env.pass_9_10 as u16,
                pass_10_9: env.pass_10_9 as u16,
            };
            return (ret, sc, ep, env.eng);
        }
    }
}

fn map_script(env: &Env, i: usize, a: sim::Action) -> usize {
    use env::{A_HOLD, A_IDLE, A_PASS0, A_PRESS, A_SHOOT0, A_TACKLE, DIRS};
    match a {
        sim::Action::Press => A_PRESS,
        sim::Action::Tackle => A_TACKLE,
        sim::Action::Idle => A_IDLE,
        sim::Action::Dribble(dx, dy) => {
            // 把方向映射回 8 个罗盘方向里最接近的那个
            let (ex, ey) = (dx as f32 * (if sim::world::attack_dir(sim::world::team_of(i)) > 0.0 { 1.0f32 } else { -1.0f32 }), dy as f32);
            let n = (ex * ex + ey * ey).sqrt().max(1e-3);
            let mut best = 0usize;
            let mut bd = -2.0f32;
            for (k, d) in DIRS.iter().enumerate() {
                let dot = (d[0] * ex + d[1] * ey) / n;
                if dot > bd { bd = dot; best = k; }
            }
            best
        }
        sim::Action::Pass(to, _) => A_PASS0 + (to as usize % sim::TEAM_SIZE),
        sim::Action::Shoot(..) => A_SHOOT0,
        sim::Action::Move(..) => {
            let _ = env;
            let _ = i;
            A_HOLD
        }
    }
}

/// 训练配置。
pub struct TrainCfg {
    pub iters: u32,
    pub workers: usize,
    pub ticks_per_dec: u32,
    pub max_ticks: u32,
    pub lambda0: f32,
    pub lambda1: f32,
    pub lr: f32,
    pub seed: u64,
    pub snapshot_every: u32,
    /// 每 N 代落一次盘（长训练被意外杀掉时不至于全丢）
    pub checkpoint_every: u32,
    pub out_path: String,
    pub stage: env::Stage,
}

impl Default for TrainCfg {
    fn default() -> Self {
        TrainCfg {
            iters: 50,
            workers: 8,
            ticks_per_dec: 4,
            max_ticks: 1800,
            lambda0: 1.0,
            lambda1: 0.05,
            lr: 3e-4,
            seed: 1,
            snapshot_every: 10,
            checkpoint_every: 50,
            out_path: String::new(),
            stage: env::Stage::Full,
        }
    }
}

pub struct TrainStats {
    pub reward_abs: f32,
    pub beat_pct: f32,
    pub shots: f32,
    pub one_two: f32,
    pub iter: u32,
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub goals: f32,
    pub samples: usize,
}

/// 主训练循环：并行自博弈 → 合并 → PPO 更新 → 定期入池。
pub fn run(cfg: &TrainCfg, mut model: Mlp, mut on_iter: impl FnMut(&TrainStats)) -> Mlp {
    let mut adam = Adam::new(&model, cfg.lr);
    let mut pc = PpoCfg::default();
    let mut pool = pool::Pool::new(12);
    let mut elo = 1000.0f32;
    let mut rng = sim::rng::Rng::new(cfg.seed);
    for iter in 1..=cfg.iters {
        let frac = iter as f32 / cfg.iters.max(1) as f32;
        // 课程阶段不衰减 λ：1v1 场景里塑形是唯一的稳定信号，
        // 退火到 0.05 等于把梯度的 95% 关掉，策略会退回随机。
        // 熵系数退火：固定 0.05 会让策略一直保持随机（实测熵从 2.8 涨到 3.0）
        pc.ent = 0.03 + (0.004 - 0.03) * frac;
        let lambda = if cfg.stage == env::Stage::FinalThird {
            cfg.lambda0.max(0.5)
        } else {
            cfg.lambda0 + (cfg.lambda1 - cfg.lambda0) * frac
        };
        // 并行收集
        let shared = Arc::new(model.clone());
        let mut eps: Vec<Episode> = Vec::new();
        let mut total_goals = 0.0f32;
        std::thread::scope(|sc| {
            let mut handles = Vec::new();
            for w in 0..cfg.workers {
                let m = Arc::clone(&shared);
                let seed = cfg.seed.wrapping_add(iter as u64 * 1000 + w as u64);
                let tpd = cfg.ticks_per_dec;
                let mt = cfg.max_ticks;
                let stg = cfg.stage;
                handles.push(sc.spawn(move || rollout_selfplay(&m, seed, tpd, mt, lambda, stg)));
            }
            for h in handles {
                let (ep, sc) = h.join().unwrap();
                total_goals += (sc[0] + sc[1]) as f32;
                eps.push(ep);
            }
        });
        let mut samples = 0;
        let mut rabs = 0.0f32;
        let mut beats = 0;
        let mut ot = 0u32;
        let mut shots = 0u32;
        for e in eps.iter() {
            if e.beat { beats += 1; }
            ot += e.one_two as u32;
            shots += e.shots[0] as u32;
        }
        let beat_pct = 100.0 * beats as f32 / eps.len().max(1) as f32;
        let shots = shots as f32 / eps.len().max(1) as f32;
        let one_two = ot as f32 / eps.len().max(1) as f32;
        for e in eps.iter() {
            samples += e.traj[0].len() + e.traj[1].len();
            for tr in e.traj.iter() {
                for x in tr.iter() {
                    rabs += x.r.abs();
                }
            }
        }
        let rabs = rabs / cfg.workers as f32;
        let (pl, vl, ent) = ppo::train_epochs(&mut model, &mut adam, &mut eps, &pc);
        let goals = total_goals / cfg.workers as f32;
        on_iter(&TrainStats {
            iter,
            policy_loss: pl,
            value_loss: vl,
            entropy: ent,
            goals,
            samples,
            reward_abs: rabs,
            beat_pct,
            shots,
            one_two,
        });
        if cfg.checkpoint_every > 0 && !cfg.out_path.is_empty() && iter % cfg.checkpoint_every == 0 {
            let _ = save_model(&model, &cfg.out_path);
        }
        if iter % cfg.snapshot_every == 0 {
            let idx = pool.sample(&mut rng);
            if let Some(i) = idx {
                let mut e = pool.elo[i];
                elo_update(&mut e, &mut elo, 0.5, 16.0);
                pool.elo[i] = e;
            }
            pool.push(&model, elo);
        }
    }
    model
}

fn elo_update(a: &mut f32, b: &mut f32, s: f32, k: f32) {
    pool::elo_update(a, b, s, k);
}

pub fn save_model(m: &Mlp, path: &str) -> std::io::Result<()> {
    let s = serde_json::to_string(m).unwrap();
    std::fs::write(path, s)
}

pub fn load_model(path: &str) -> Option<Mlp> {
    let s = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&s).ok()
}

pub use env::{OBS as OBS_DIM, NACT as N_ACT};
