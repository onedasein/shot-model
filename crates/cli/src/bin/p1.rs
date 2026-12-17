//! P1 分析层 CLI：真实比赛数据 → 传球图 / 球场控制 / 时空最短路。
//!
//!   football-p1 [xt|pass|formation|control|cut|route|all] [--data DIR] [--match ID]

use std::collections::HashMap;
use tactics::report::*;
use tactics::statsbomb::Match;

struct Args {
    cmd: String,
    data: String,
    match_id: Option<u64>,
    out: String,
}

fn parse() -> Args {
    let mut a = Args { cmd: "all".into(), data: "data/raw".into(), match_id: None, out: "out".into() };
    let mut it = std::env::args().skip(1);
    let mut positional = Vec::new();
    while let Some(x) = it.next() {
        match x.as_str() {
            "--data" => a.data = it.next().unwrap_or(a.data),
            "--out" => a.out = it.next().unwrap_or(a.out),
            "--match" => a.match_id = it.next().and_then(|v| v.parse().ok()),
            "-h" | "--help" => {
                println!("football-p1 [xt|pass|formation|control|cut|route|all] [--data DIR] [--match ID] [--out DIR]");
                std::process::exit(0);
            }
            other => positional.push(other.to_string()),
        }
    }
    if let Some(c) = positional.first() {
        a.cmd = c.clone();
    }
    a
}

fn bc_report(ds: &Dataset, out_dir: &str) {
    use tactics::bc;
    let mut samples = Vec::new();
    for m in &ds.matches {
        samples.extend(bc::from_match(m, !m.frames.is_empty()));
    }
    let r = bc::train(&samples, 4.0, 8);
    println!("== BC：传球落点回归（进攻参考系，单位 30 m） ==");
    println!("  样本 {} 训练 / {} 留出", r.n_train, r.n_test);
    println!("  RMSE  du {:.3}  dv {:.3}", r.rmse[0], r.rmse[1]);
    println!("  R²    du {:.3}  dv {:.3}", r.r2[0], r.r2[1]);
    // 与"总是传向均值"的朴素基线比
    let mut mean = [0.0f64; 2];
    for s in &samples {
        mean[0] += s.target[0] as f64;
        mean[1] += s.target[1] as f64;
    }
    mean[0] /= samples.len() as f64;
    mean[1] /= samples.len() as f64;
    let mut base = [0.0f64; 2];
    for s in &samples {
        base[0] += (s.target[0] as f64 - mean[0]).powi(2);
        base[1] += (s.target[1] as f64 - mean[1]).powi(2);
    }
    println!(
        "  朴素基线 RMSE du {:.3}  dv {:.3}（均值落点 {:.1} m 前 / {:.1} m 左）",
        (base[0] / samples.len() as f64).sqrt(),
        (base[1] / samples.len() as f64).sqrt(),
        mean[0] * 30.0,
        mean[1] * 30.0
    );
    // 候选打分版
    let mut sets = Vec::new();
    for m in &ds.matches {
        sets.extend(bc::cond_from_match(m));
    }
    let c = bc::train_cond(&sets, 0.08, 400, 0.002);
    println!("== BC：候选打分（条件 logit，每帧 11 个队友候选） ==");
    println!("  样本 {} 训练 / {} 留出", c.n_train, c.n_test);
    println!(
        "  命中率 train {:.1}% / holdout {:.1}%（随机猜约 {:.1}%）",
        c.train_acc * 100.0,
        c.test_acc * 100.0,
        100.0 / 11.0
    );
    println!("  留出集 NLL {:.3}（均匀分布是 {:.3}）", c.nll, (11.0f32).ln());
    println!(
        "  权重 [bias, du, dv, dist, blocked, forward] = [{}]",
        c.w.iter().map(|x| format!("{:.2}", x)).collect::<Vec<_>>().join(", ")
    );
    std::fs::create_dir_all(out_dir).ok();
    let _ = std::fs::write(format!("{}/bc_params.rs", out_dir), bc::emit_params(&r));
    let _ = std::fs::write(
        format!("{}/bc_params_into.rs", out_dir),
        bc::emit_params(&r),
    );
    let _ = std::fs::write(format!("{}/bc_cond.rs", out_dir), bc::emit_cond(&c));
    println!("  参数 → {}/bc_params_into.rs 与 {}/bc_cond.rs", out_dir, out_dir);
}

fn main() {
    let args = parse();
    let _ = std::fs::create_dir_all(&args.out);
    eprintln!("loading matches from {} ...", args.data);
    let t0 = std::time::Instant::now();
    let ds = Dataset::load(&args.data, true).unwrap_or_else(|e| {
        eprintln!("无法读取数据：{e}");
        std::process::exit(1);
    });
    eprintln!(
        "{} matches loaded in {:.1}s ({} with 360 frames)",
        ds.matches.len(),
        t0.elapsed().as_secs_f64(),
        ds.matches.iter().filter(|m| !m.frames.is_empty()).count()
    );

    let run_xt = (args.cmd == "xt" || args.cmd == "all") && args.cmd != "bc";
    if args.cmd == "bc" {
        bc_report(&ds, &args.out);
        return;
    }
    let run_pass = args.cmd == "pass" || args.cmd == "all";
    let run_form = args.cmd == "formation" || args.cmd == "all";
    let run_ctrl = args.cmd == "control" || args.cmd == "all";
    let run_cut = args.cmd == "cut" || args.cmd == "all";
    let run_route = args.cmd == "route" || args.cmd == "all";
    let run_bc = args.cmd == "bc" || args.cmd == "all";

    if run_xt {
        let rep = xt_report(&ds);
        println!("\n== xT ==");
        println!("  grid 12×8, cells: {} moves, split-half r = {:.3}", rep.full.support.iter().flatten().sum::<u32>(), rep.split_r);
        println!("  own third {:.4}  ·  goal mouth {:.4}  ·  ratio {:.1}×", rep.deep_cell, rep.goal_cell, rep.goal_cell / rep.deep_cell.max(1e-9));
        println!("  most valuable cells:");
        let mut cells: Vec<(usize, usize, f64)> = Vec::new();
        for cx in 0..12 {
            for cy in 0..8 {
                cells.push((cx, cy, rep.full.grid[cx][cy]));
            }
        }
        cells.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        for (cx, cy, v) in cells.iter().take(5) {
            println!("    col {:2} row {}  xT {:.4}", cx, cy, v);
        }
        let auc_shot = xt_shot_auc(&ds, &rep.full);
        println!("  xT(落点) 预测「8 秒内本方射门」的 AUC = {:.3}", auc_shot);
        xt_svg(&rep, &format!("{}/xt.svg", args.out));
    }

    if run_pass {
        let rep = pass_report(&ds);
        println!("\n== 传球成功率模型 ==");
        println!("  train {} passes / test {} passes", rep.n_train, rep.n_test);
        println!("  AUC = {:.3}{}", rep.auc_test, if let Some(a) = rep.auc_360 { format!("   (仅 360 子集，含净空特征: {a:.3})") } else { String::new() });
        let names = ["bias", "length/20", "angle-to-goal", "dist-goal-end/30", "pressure passer", "pressure receiver", "clearance/5", "ground", "forward"];
        let mut idx: Vec<usize> = (0..9).collect();
        idx.sort_by(|&a, &b| rep.weights[b].abs().partial_cmp(&rep.weights[a].abs()).unwrap());
        for i in idx.iter().take(5) {
            println!("  {:>18}  {:+.3}", names[*i], rep.weights[*i]);
        }
    }

    if run_form {
        println!("\n== 阵型识别（平均位置 → 1D 分层） ==");
        let mut ok = 0;
        let mut total = 0;
        let mut hist: HashMap<String, u32> = HashMap::new();
        for m in &ds.matches {
            for team in m.teams.keys().copied().collect::<Vec<_>>() {
                let read = formation_of(m, team);
                *hist.entry(read.clone()).or_insert(0) += 1;
                total += 1;
                // 与 StatsBomb 的 Starting XI 阵型比对"后防几条线"
                if let Some(xi) = m.events.iter().find(|e| e.kind.name == "Starting XI" && e.team.as_ref().map(|t| t.id) == Some(team)) {
                    if let Some(tac) = &xi.tactics {
                        let digits: Vec<u32> = tac.formation.to_string().chars().filter_map(|c| c.to_digit(10)).collect();
                        let true_back = digits.first().copied().unwrap_or(0);
                        let read_back = read.split('-').next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                        if true_back == read_back {
                            ok += 1;
                        }
                    }
                }
            }
        }
        println!("  后防线人数吻合 {ok}/{total} 队次");
        let mut h: Vec<(String, u32)> = hist.into_iter().collect();
        h.sort_by(|a, b| b.1.cmp(&a.1));
        println!("  识别结果分布: {:?}", h.iter().take(6).collect::<Vec<_>>());
    }

    // 单场分析：优先用带 360 的比赛
    let pick: Option<&Match> = match args.match_id {
        Some(id) => ds.matches.iter().find(|m| m.id == id),
        None => ds.matches.iter().find(|m| !m.frames.is_empty()).or(ds.matches.first()),
    };
    if let Some(m) = pick {
        let teams: Vec<(u32, String)> = m.teams.iter().map(|(k, v)| (*k, v.clone())).collect();
        if run_ctrl {
            control_svg(m, &format!("{}/control.svg", args.out));
            println!("\n== 球场控制 ==");
            if let Some((f, _, team)) = control_snapshot(m) {
                println!("  比赛 {} / {}：禁区内控制率 {:.0}%", m.id, team, f.mean_in(83.0, 105.0, 18.0, 50.0) * 100.0);
            }
        }
        if run_cut {
            println!("\n== 最小割（传球网络） ==");
            for (tid, name) in &teams {
                let rep = cut_report(m, *tid);
                passnet_svg(m, *tid, &rep, &format!("{}/passnet_{}.svg", args.out, tid));
                println!("  {name}: max-flow {:.0}，建议切断：", rep.flow);
                for (a, b, c) in rep.edges.iter().take(3) {
                    println!("    {a} → {b}   ({} 次传球)", c);
                }
            }
        }
        if run_route {
            println!("\n== 最快推进路线 ==");
            if let Some((tid, name)) = teams.first() {
                let (path, secs) = route_report(m, *tid);
                route_svg(m, *tid, &format!("{}/route.svg", args.out));
                let names: Vec<&str> = path.iter().map(|p| p.0.as_str()).collect();
                println!("  {name}: {} 跳，期望 {:.1} s", path.len() - 1, secs);
                println!("    {}", names.join(" → "));
            }
            println!("\n== 反事实：去掉最强的那条割边 ==");
            for (tid, name) in &teams {
                if let Some((b, after)) = cut_effect(m, *tid) {
                    println!("  {name}: 后场→前场最快 {:.2} s → {:.2} s（{:+.0}%）", b, after, (after / b - 1.0) * 100.0);
                }
            }
            let (h, t, lines) = cut_hits_goals(&ds);
            println!();
            println!("== 验收：最小割 vs 进球前的传球线路 ==");
            println!("  命中 {h}/{t} 个进球（阈值：5 个里 ≥3）");
            for l in lines.iter().take(5) {
                println!("    {l}");
            }
        }
    }
    println!("\ndone in {:.1}s", t0.elapsed().as_secs_f64());
}
