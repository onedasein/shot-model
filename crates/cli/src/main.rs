//! `football-p0` —— 射门物理与 4D 网格搜索的命令行入口。
//!
//! 子命令：
//! - `shot`  单发：反解出脚方向，打印诊断，出轨迹图
//! - `map`   4D 网格搜索，出 xG 曲面图 + CSV + 终端 ASCII 热图
//! - `sweep` 距离扫描，出"落点价值"曲线
//! - `all`   以上全部（默认）

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use ballistics::{Foot, Shot, V3};
use keeper::{deception, Keeper, KeeperModel};
use shotopt::{eval_cell, eval_full, scan, sweep, Grid, GridSpec, Settings};
use viz::{heatmap, sweep_chart, trajectories, TrajItem};

const AXIS: V3 = V3::new(0.0, 0.0, 1.0);

struct Args {
    cmd: String,
    dist: f64,
    aim_x: Option<f64>,
    aim_z: Option<f64>,
    speed: f64,
    spin: f64,
    foot: Foot,
    keeper_x: f64,
    out: PathBuf,
    threads: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            cmd: "all".into(),
            dist: 20.0,
            aim_x: None,
            aim_z: None,
            speed: 27.0,
            spin: 0.0,
            foot: Foot::Lace,
            keeper_x: 0.0,
            out: PathBuf::from("out"),
            threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
        }
    }
}

fn parse() -> Args {
    let mut a = Args::default();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let arg = argv[i].as_str();
        let val = |k: usize| argv.get(i + k).cloned();
        match arg {
            "shot" | "map" | "sweep" | "all" | "fixtures" => {
                a.cmd = arg.to_string();
                i += 1;
            }
            "--from" => {
                a.dist = val(1).and_then(|s| s.parse().ok()).unwrap_or(a.dist);
                i += 2;
            }
            "--aim-x" => {
                a.aim_x = val(1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "--aim-z" => {
                a.aim_z = val(1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "--speed" => {
                a.speed = val(1).and_then(|s| s.parse().ok()).unwrap_or(a.speed);
                i += 2;
            }
            "--spin" => {
                a.spin = val(1).and_then(|s| s.parse().ok()).unwrap_or(a.spin);
                i += 2;
            }
            "--foot" => {
                a.foot = match val(1).as_deref() {
                    Some("inside") => Foot::Inside,
                    Some("outside") => Foot::Outside,
                    _ => Foot::Lace,
                };
                i += 2;
            }
            "--keeper-x" => {
                a.keeper_x = val(1).and_then(|s| s.parse().ok()).unwrap_or(a.keeper_x);
                i += 2;
            }
            "--out" => {
                a.out = PathBuf::from(val(1).unwrap_or_else(|| "out".into()));
                i += 2;
            }
            "--threads" => {
                a.threads = val(1).and_then(|s| s.parse().ok()).unwrap_or(a.threads);
                i += 2;
            }
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            _ => i += 1,
        }
    }
    a
}

fn print_help() {
    println!(
        "\
football-p0 — shot physics + 4D grid search

USAGE
  football-p0 [command] [flags]

COMMANDS
  shot    solve one shot, print diagnostics, write trajectory.svg
  map     4D grid search -> heatmap.svg + heatmap.csv + ASCII map
  sweep   xG vs distance -> sweep.svg
  all     everything (default)

FLAGS
  --from <m>        shooter distance to goal line      (default 20)
  --aim-x <m>       aim point, lateral                 (default: auto)
  --aim-z <m>       aim point, height                  (default: auto)
  --speed <m/s>     launch speed                       (default 27)
  --spin <rev/s>    spin magnitude (foot sets the sign)
  --foot <f>        lace | inside | outside            (default lace)
  --keeper-x <m>    keeper lateral position            (default 0)
  --out <dir>       output directory                   (default out)
  --threads <n>     worker threads                     (default: all cores)"
    );
}

fn main() -> std::io::Result<()> {
    let args = parse();
    fs::create_dir_all(&args.out)?;

    let settings = Settings {
        keeper: Keeper { x: args.keeper_x },
        ..Settings::default()
    };

    match args.cmd.as_str() {
        "shot" => {
            let (ax, az) = match (args.aim_x, args.aim_z) {
                (Some(x), Some(z)) => (x, z),
                _ => (3.2, 1.85),
            };
            run_shot(&settings, &args, ax, az)
        }
        "map" => run_map(&settings, &args),
        "fixtures" => run_fixtures(&args),
        "sweep" => run_sweep(&settings, &args),
        _ => {
            run_map(&settings, &args)?;
            run_trajectories(&settings, &args)?;
            run_sweep(&settings, &args)?;
            Ok(())
        }
    }
}

fn section(title: &str) {
    println!();
    println!("── {title} {}", "─".repeat((64usize).saturating_sub(title.len() + 4)));
}

fn run_map(settings: &Settings, args: &Args) -> std::io::Result<()> {
    let start = V3::new(0.0, args.dist, 0.11);
    let spec = GridSpec::standard(start, args.threads);

    let t0 = Instant::now();
    let grid = scan(settings, &spec);
    let ms = t0.elapsed().as_millis();

    section(&format!(
        "4D grid search  ·  {:.1} m  ·  {} evaluations  ·  {ms} ms",
        args.dist,
        spec.xs.len() * spec.zs.len() * spec.speeds.len() * spec.spins.len()
    ));
    print_grid_summary(&grid, args.dist);

    let svg = args.out.join("heatmap.svg");
    heatmap(&grid, args.dist, args.keeper_x, &svg)?;
    println!("  wrote {}", svg.display());

    let csv = args.out.join("heatmap.csv");
    write_csv(&grid, &csv)?;
    println!("  wrote {}", csv.display());

    println!();
    print_ascii(&grid);
    Ok(())
}

fn print_grid_summary(g: &Grid, dist: f64) {
    let b = g.best;
    println!(
        "  optimal aim      ({:+.2} m, {:.2} m)   xG = {:.3}",
        b.aim_x, b.aim_z, b.xg
    );
    println!(
        "  launch           {:.0} m/s, {:.0} rev/s   flight {:.2} s",
        b.speed, b.spin, b.t
    );
    println!("  keeper off by    {:.2} m (linear-prediction error)", b.deception);

    // 对照：同样距离、直射门将
    let start = V3::new(0.0, dist, 0.11);
    let mut naive = 0.0f64;
    for v in [20.0, 24.0, 27.0, 30.0, 33.0] {
        if let Some(c) = eval_cell(&Settings::default(), start, 0.0, 1.0, v, 0.0, AXIS) {
            naive = naive.max(c.xg);
        }
    }
    println!(
        "  naive baseline   shoot at the keeper: xG = {:.3}   (gap ×{:.1})",
        naive,
        b.xg / naive.max(1e-6)
    );
}

fn print_ascii(g: &Grid) {
    let ramp: Vec<char> = " .:-=+*#%@".chars().collect();
    let mx = g.max_xg();
    println!("  xG map (rows = height, top row = crossbar)");
    for j in (0..g.zs.len()).rev() {
        let mut line = String::new();
        for i in 0..g.xs.len() {
            let v = g.at(i, j).xg / mx;
            let k = ((v * (ramp.len() - 1) as f64).round() as usize).min(ramp.len() - 1);
            line.push(ramp[k]);
            line.push(ramp[k]);
        }
        println!("   {:.2} m |{line}|", g.zs[j]);
    }
    println!("           {}", "-".repeat(g.xs.len() * 2));
    println!("            -3.66 m{}+3.66 m", " ".repeat(g.xs.len() * 2 - 14));
}

fn write_csv(g: &Grid, path: &std::path::Path) -> std::io::Result<()> {
    let mut f = fs::File::create(path)?;
    writeln!(f, "aim_x,aim_z,best_speed,best_spin,xg,flight_t")?;
    for c in &g.cells {
        writeln!(
            f,
            "{:.3},{:.3},{:.1},{:.1},{:.5},{:.3}",
            c.aim_x, c.aim_z, c.speed, c.spin, c.xg, c.t
        )?;
    }
    Ok(())
}

fn run_shot(settings: &Settings, args: &Args, ax: f64, az: f64) -> std::io::Result<()> {
    let start = V3::new(0.0, args.dist, 0.11);
    let spin_rate = match args.foot {
        Foot::Lace => 0.0,
        Foot::Inside => args.spin.abs() * std::f64::consts::TAU,
        Foot::Outside => -args.spin.abs() * std::f64::consts::TAU,
    };

    let Some((cell, shot, flight)) = eval_full(settings, start, ax, az, args.speed, spin_rate, AXIS)
    else {
        println!("  unreachable: {:.0} m/s cannot put the ball at ({ax:.2}, {az:.2})", args.speed);
        return Ok(());
    };

    let ap = settings.model.aimpoint(&flight).unwrap();
    let p_save = settings.model.save_probability(&settings.keeper, &ap);
    let curve = shotopt::search::curve_of(&shot).unwrap_or(0.0);

    section(&format!("shot  ·  {:.1} m  ·  {}  ·  {:.0} m/s", args.dist, args.foot.label(), args.speed));
    println!("  aim point        ({:+.2} m, {:.2} m)", ax, az);
    println!("  launch dir       ({:+.2}, {:+.2}, {:+.2})", shot.vel.x, shot.vel.y, shot.vel.z);
    println!("  spin             {:+.0} rev/s  ({:+.2} rad/s)", cell.spin / std::f64::consts::TAU, cell.spin);
    println!("  flight time      {:.3} s", ap.t);
    println!("  crossing         ({:+.2} m, {:.2} m)", ap.x, ap.z);
    println!("  keeper predicts  ({:+.2} m, {:.2} m)   off by {:.2} m", ap.pred_x, ap.pred_z, deception(&ap));
    println!("  lateral curve    {curve:+.2} m   (vs the same launch with no spin)");
    println!("  save probability {:.3}", p_save);
    println!("  xG               {:.3}", cell.xg);

    let item = TrajItem {
        label: format!("{} · {:.0} m/s", args.foot.label(), args.speed),
        color: "#4cc9f0",
        shot,
        flight,
        pred: (ap.pred_x, ap.pred_z),
        xg: cell.xg,
    };
    let svg = args.out.join("trajectory.svg");
    trajectories(&[item], args.keeper_x, args.dist, &svg)?;
    println!("  wrote {}", svg.display());
    Ok(())
}

fn run_trajectories(settings: &Settings, args: &Args) -> std::io::Result<()> {
    // 先用一次快速扫描找到最优落点，再在同一落点上比较三种脚法
    let start = V3::new(0.0, args.dist, 0.11);
    let spec = GridSpec::standard(start, args.threads);
    let grid = scan(settings, &spec);
    let b = grid.best;

    // 演示用落点：取门内偏一侧，让三条弧线的分离与门将的误判都看得清
    let demo = (2.0, 1.2);
    let demo_speed = 27.0;

    let mut items = Vec::new();
    let plan = [
        ("lace · no spin", Foot::Lace, 0.0, "#ffd166"),
        ("inside foot · +12 rev/s", Foot::Inside, 12.0, "#4cc9f0"),
        ("outside foot · -12 rev/s", Foot::Outside, 12.0, "#f72585"),
    ];

    for (label, foot, mag, color) in plan {
        let spin = match foot {
            Foot::Lace => 0.0,
            Foot::Inside => mag * std::f64::consts::TAU,
            Foot::Outside => -mag * std::f64::consts::TAU,
        };
        if let Some((cell, shot, flight)) =
            eval_full(settings, start, demo.0, demo.1, demo_speed, spin, AXIS)
        {
            let ap = settings.model.aimpoint(&flight).unwrap();
            items.push(TrajItem {
                label: label.to_string(),
                color,
                shot,
                flight,
                pred: (ap.pred_x, ap.pred_z),
                xg: cell.xg,
            });
        }
    }

    let _ = b;
    section(&format!("technique comparison  ·  same aim ({:+.2}, {:.2})  ·  {demo_speed:.0} m/s", demo.0, demo.1));
    for it in &items {
        println!(
            "  {:<26} xG {:.3}   keeper off by {:.2} m",
            it.label,
            it.xg,
            it.pred.0 - it.flight.crossing.map(|c| c.pos.x).unwrap_or(0.0)
        );
    }

    let svg = args.out.join("trajectories.svg");
    trajectories(&items, args.keeper_x, args.dist, &svg)?;
    println!("  wrote {}", svg.display());
    Ok(())
}

/// 导出 JS 端做"物理一致性自测"用的固定样本。
fn run_fixtures(args: &Args) -> std::io::Result<()> {
    use ballistics::SimConfig;

    let cfg = SimConfig::default();
    let solver = ballistics_solver(cfg);
    let axis = V3::new(0.0, 0.0, 1.0);
    let tau = std::f64::consts::TAU;

    let plan: [(f64, f64, f64, f64, f64); 6] = [
        (20.0, 2.0, 1.2, 27.0, 0.0),
        (20.0, 2.0, 1.2, 27.0, 8.0 * tau),
        (20.0, 2.0, 1.2, 27.0, -8.0 * tau),
        (12.0, -1.5, 0.6, 30.0, 0.0),
        (25.0, 3.2, 1.9, 31.0, 10.0 * tau),
        (30.0, -3.0, 1.0, 33.0, -6.0 * tau),
    ];

    let mut shots = Vec::new();
    for (dist, ax, az, speed, spin) in plan {
        let start = V3::new(0.0, dist, 0.11);
        let Some((shot, flight)) = solver.solve(start, ax, az, speed, axis, spin) else {
            continue;
        };
        let mut probes = Vec::new();
        for t in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60] {
            if let Some(s) = sample_at(&flight, t) {
                probes.push(format!("[{t:.3},{:.6},{:.6},{:.6}]", s.pos.x, s.pos.y, s.pos.z));
            }
        }
        let cross = match flight.crossing {
            Some(c) => format!("[{:.6},{:.6},{:.6}]", c.pos.x, c.pos.z, c.t),
            None => "null".to_string(),
        };
        shots.push(format!(
            "    {{\"start\":[{:.4},{:.4},{:.4}],\"vel\":[{:.6},{:.6},{:.6}],\"axis\":[0,0,1],\"spin\":{:.6},\"cross\":{},\"probes\":[{}]}}",
            start.x, start.y, start.z,
            shot.vel.x, shot.vel.y, shot.vel.z,
            shot.spin_rate,
            cross,
            probes.join(",")
        ));
    }

    let json = format!("{{\"meta\":{{\"engine\":\"football-p0\",\"dt\":0.001}},\n  \"shots\":[\n{}\n  ]}}\n", shots.join(",\n"));
    let f = args.out.join("fixtures.json");
    fs::create_dir_all(&args.out)?;
    fs::write(&f, json)?;
    println!("  wrote {} ({} shots)", f.display(), shots.len());
    Ok(())
}

fn ballistics_solver(cfg: ballistics::SimConfig) -> shotopt::LaunchSolver {
    shotopt::LaunchSolver::new(cfg)
}

fn sample_at(f: &ballistics::Flight, t: f64) -> Option<ballistics::Sample> {
    let mut best: Option<&ballistics::Sample> = None;
    for s in f.samples.iter() {
        if best.map_or(true, |b| (s.t - t).abs() < (b.t - t).abs()) {
            best = Some(s);
        }
    }
    best.copied()
}

fn run_sweep(settings: &Settings, args: &Args) -> std::io::Result<()> {
    let dists: Vec<f64> = (6..=34).step_by(2).map(|d| d as f64).collect();
    let t0 = Instant::now();
    let pts = sweep(settings, &dists, args.threads);
    let ms = t0.elapsed().as_millis();

    section(&format!("placement value  ·  {ms} ms"));
    println!("   dist    corner     at keeper    ratio");
    for p in &pts {
        println!(
            "  {:>4.0} m   {:.3}      {:.3}       ×{:.1}",
            p.dist,
            p.best,
            p.centre,
            p.best / p.centre.max(1e-6)
        );
    }

    let svg = args.out.join("sweep.svg");
    sweep_chart(&pts, &svg)?;
    println!("  wrote {}", svg.display());
    Ok(())
}

#[allow(dead_code)]
fn _unused(_: KeeperModel, _: Shot) {}
