//! P2：2.5D 战术模拟器。球员是 2D 圆，球有 z；50 ms 决策、5 ms 物理；
//! 单种子驱动全部随机，同种子逐位可复现。

pub mod action;
pub mod engine;
pub mod bc_params;
pub mod policy;
pub mod rng;
pub mod trace;
pub mod world;

pub use action::Action;
pub use engine::{Engine, Ev, Stats};
pub use policy::Script;
pub use world::*;

use serde::{Deserialize, Serialize};

/// 一局的配置。回放文件里存的就是它。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub seed: u64,
    pub ticks: u32,
    pub home: String,
    pub away: String,
}

/// 跑一局，返回引擎（含终局状态与统计）与事件日志。
pub fn run(cfg: &Config, log: bool) -> (Engine, Vec<trace::Record>) {
    let scripts = [Script::parse(&cfg.home), Script::parse(&cfg.away)];
    let mut eng = Engine::new(cfg.seed);
    let mut records = Vec::new();
    for _ in 0..cfg.ticks {
        let act = policy::decide(&eng.st, scripts);
        eng.step(&act);
        eng.resolve();
        if log {
            records.push(trace::Record::from(&eng));
        }
    }
    (eng, records)
}
