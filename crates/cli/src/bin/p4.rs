//! P4 CLI：train / eval / bench。

use rl::{nn::Mlp, train, TrainCfg, HID};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("train");
    let get = |name: &str, def: f32| -> f32 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(def)
    };
    let get_s = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
    };
    match cmd {
        "train" => {
            let out = get_s("--out").unwrap_or_else(|| "out/p4_model.json".into());
            let cfg = TrainCfg {
                iters: get("--iters", 40.0) as u32,
                workers: get("--workers", 8.0) as usize,
                ticks_per_dec: get("--tpd", 4.0) as u32,
                max_ticks: get("--ticks", 1800.0) as u32,
                lr: get("--lr", 3e-4),
                seed: get("--seed", 1.0) as u64,
                snapshot_every: get("--snap", 10.0) as u32,
                checkpoint_every: 50,
                out_path: out.clone(),
                stage: match get_s("--stage").as_deref() {
                    Some("ft") => rl::env::Stage::FinalThird,
                    Some("2v2") => rl::env::Stage::TwoVTwo,
                    _ => rl::env::Stage::Full,
                },
                ..TrainCfg::default()
            };
            let init = get_s("--init").and_then(|p| rl::load_model(&p));
            let model = match init {
                Some(m) => {
                    println!("从 {} 续训", get_s("--init").unwrap());
                    m
                }
                None => Mlp::new(rl::OBS_DIM, HID, rl::N_ACT, cfg.seed),
            };
            let t0 = Instant::now();
            let model = train::run(&cfg, model, |s| {
                println!(
                    "iter {:4}  pol {:+.4}  vf {:.4}  ent {:.3}  goals {:.2}  |r| {:.2}  过人 {:.0}%  射门 {:.1}  二过一 {:.1}  ({:.0}s)",
                    s.iter, s.policy_loss, s.value_loss, s.entropy, s.goals, s.reward_abs, s.beat_pct, s.shots, s.one_two,
                    t0.elapsed().as_secs_f32()
                );
            });
            std::fs::create_dir_all("out").ok();
            rl::save_model(&model, &out).ok();
            println!("模型已写入 {}", out);
        }
        "eval" => {
            let path = get_s("--model").unwrap_or_else(|| "out/p4_model.json".into());
            let model = rl::load_model(&path).expect("读不到模型");
            let n = get("--games", 8.0) as u32;
            let ft = matches!(get_s("--stage").as_deref(), Some("ft") | Some("2v2"));
            let ticks = get("--ticks", if ft { 750.0 } else { 5400.0 }) as u32;
            let opp = get_s("--opp").unwrap_or_else(|| "smart".into());
            let script = match opp.as_str() {
                "chase" => sim::Script::Chase,
                "hold" => sim::Script::Hold,
                "bc" => sim::Script::Bc,
                "random" => sim::Script::Random,
                _ => sim::Script::Smart,
            };
            let mut w = 0;
            let mut d = 0;
            let mut gf = 0;
            let mut ga = 0;
            let mut shots_for = 0;
            let mut shots_ag = 0;
            let mut poss = 0f32;
            let t0 = Instant::now();
            for g in 0..n {
                let stg = match get_s("--stage").as_deref() {
                    Some("ft") => rl::env::Stage::FinalThird,
                    Some("2v2") => rl::env::Stage::TwoVTwo,
                    _ => rl::env::Stage::Full,
                };
                let (_, sc, ep, eng) = rl::rollout_vs_script(&model, 900 + g as u64, 4, ticks, script, stg);
                if sc[0] > sc[1] {
                    w += 1;
                } else if sc[0] == sc[1] {
                    d += 1;
                }
                gf += sc[0];
                ga += sc[1];
                shots_for += eng.stats.shots[0] as u32;
                let pass_n = ep.passes[0];
                let ot_n = ep.one_two;
                let p910 = ep.pass_9_10;
                let p109 = ep.pass_10_9;
                let e = ep;
                let mut hist = vec![0u32; rl::env::NACT];
                for x in e.traj[0].iter() { hist[x.act] += 1; }
                let tot: u32 = hist.iter().sum::<u32>().max(1);
                let top = {
                    let mut v: Vec<(usize, u32)> = hist.iter().copied().enumerate().collect();
                    v.sort_by_key(|x| std::cmp::Reverse(x.1));
                    v[..4].iter().map(|(a, c)| format!("a{}={:.0}%", a, 100.0 * *c as f32 / tot as f32)).collect::<Vec<_>>().join(" ")
                };
                println!("      动作分布 {}   传球 {} 次（9→10 {} / 10→9 {}）/ 二过一 {}", top, pass_n, p910, p109, ot_n);
                shots_ag += eng.stats.shots[1] as u32;
                let tot = eng.st.poss_ticks[0] + eng.st.poss_ticks[1];
                if tot > 0 { poss += eng.st.poss_ticks[0] as f32 / tot as f32; }
                println!("  vs {} 第 {} 局  {} : {}   射门 {} : {}", opp, g + 1, sc[0], sc[1], eng.stats.shots[0], eng.stats.shots[1]);
            }
            println!(
                "对 {}：{} 胜 {} 平 {} 负，场均 {:.1} : {:.1}，场均射门 {:.1} : {:.1}，控球 {:.0}%，用时 {:.1}s",
                opp,
                w,
                d,
                n - w - d,
                gf as f32 / n as f32,
                ga as f32 / n as f32,
                shots_for as f32 / n as f32,
                shots_ag as f32 / n as f32,
                100.0 * poss / n as f32,
                t0.elapsed().as_secs_f32()
            );
        }
        _ => println!("用法: p4 train|eval  [--iters N --workers N --ticks N --out PATH --init PATH]"),
    }
}
