//! football-p2：P2 模拟器的命令行。
//!   run   跑一局，打印统计，写回放
//!   bench 压测 ticks/s
//!   det   同种子两次运行逐位比较

use sim::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cmd = a.get(1).map(|s| s.as_str()).unwrap_or("run");
    let mut seed = 42u64;
    let mut ticks = 12000u32;
    let mut home = "smart".to_string();
    let mut away = "smart".to_string();
    let mut out = "out".to_string();
    let mut log = true;
    let mut i = 2;
    while i < a.len() {
        match a[i].as_str() {
            "--seed" => { seed = a[i + 1].parse().unwrap(); i += 2; }
            "--ticks" => { ticks = a[i + 1].parse().unwrap(); i += 2; }
            "--home" => { home = a[i + 1].clone(); i += 2; }
            "--away" => { away = a[i + 1].clone(); i += 2; }
            "--out" => { out = a[i + 1].clone(); i += 2; }
            "--nolog" => { log = false; i += 1; }
            _ => { i += 1; }
        }
    }
    let cfg = Config { seed, ticks, home, away };
    match cmd {
        "bench" => bench(),
        "det" => det(),
        _ => run_match(&cfg, &out, log),
    }
}

fn run_match(cfg: &Config, out: &str, log: bool) {
    let t0 = std::time::Instant::now();
    let (eng, recs) = sim::run(cfg, log);
    let dt = t0.elapsed().as_secs_f64();
    let s = &eng.stats;
    let n = cfg.ticks as f64;
    println!("== {} vs {}（seed {}，{:.1} 分钟） ==", cfg.home, cfg.away, cfg.seed, n * 0.05 / 60.0);
    println!("  比分 {} : {}   （其中 {} 球未经过交点检测）", eng.st.score[0], eng.st.score[1], s.goal_nocross);
    let mins = n * 0.05 / 60.0;
    for tt in 0..2 {
        println!(
            "  流速[{}] 射门 {:.1}/min  传球 {:.1}/min  平均间隔 {:.2}s  平均长度 {:.1}m  控球段 {:.1}/min  射门/控球段 {:.2}  射门距离 {:.1}m",
            tt,
            s.shots[tt] as f64 / mins,
            s.passes[tt] as f64 / mins,
            s.gap_sum[tt] as f64 / s.gap_n[tt].max(1) as f64,
            s.pass_len_sum as f64 / s.pass_len_n.max(1) as f64,
            s.poss_n[tt] as f64 / mins,
            s.shots[tt] as f64 / s.poss_n[tt].max(1) as f64,
            s.shot_dist_sum[tt] as f64 / s.shots[tt].max(1) as f64,
        );
    }

    println!("  射门 {} / {}   过门线 {} / {}   框内 {} / {}   扑救 {} / {}", s.shots[0], s.shots[1], s.cross_plane[0], s.cross_plane[1], s.cross_frame[0], s.cross_frame[1], s.saves[0], s.saves[1]);
    println!(
        "  传球 {}/{} ({:.0}%)   抢断 {}   越位 {}   出界 {}",
        s.passes_ok[0],
        s.passes[0],
        100.0 * s.passes_ok[0] as f32 / s.passes[0].max(1) as f32,
        s.tackles[0],
        s.offsides[0],
        s.out[0]
    );
    let mins = cfg.ticks as f32 * 0.05 / 60.0;
    
    for tt in 0..2 {
        println!(
            "  流速[{}] 传球 {:.1}/min  平均间隔 {:.1}s  平均长度 {:.1}m  控球段 {:.1}/min  射门/控球段 {:.2}  平均射门距离 {:.1}m",
            tt,
            s.passes[tt] as f32 / mins,
            s.gap_sum[tt] / s.gap_n[tt] as f32,
            s.pass_len_sum / s.pass_len_n as f32,
            s.poss_n[tt] as f32 / mins,
            s.shots[tt] as f32 / s.poss_n[tt].max(1) as f32,
            s.shot_dist_sum[tt] / s.shots[tt].max(1) as f32,
        );
    }
    println!(
        "  传球 {}/{} ({:.0}%)   抢断 {}   越位 {}   出界 {}",
        s.passes_ok[1],
        s.passes[1],
        100.0 * s.passes_ok[1] as f32 / s.passes[1].max(1) as f32,
        s.tackles[1],
        s.offsides[1],
        s.out[1]
    );
    println!(
        "  平均传球 {:.1} m（真实 19.5 m）   控球 {:.0}% : {:.0}%   跑动 {:.0} m : {:.0} m",
        if s.pass_len_n == 0 { 0.0 } else { s.pass_len_sum / s.pass_len_n as f32 },
        100.0 * eng.st.poss_ticks[0] as f32 / (eng.st.poss_ticks[0] + eng.st.poss_ticks[1]).max(1) as f32,
        100.0 * eng.st.poss_ticks[1] as f32 / (eng.st.poss_ticks[0] + eng.st.poss_ticks[1]).max(1) as f32,
        s.dist[0], s.dist[1]
    );
    println!("  {:.0} ticks/s（{:.0} 倍实时）", n / dt, n * 0.05 / dt);
    if log {
        std::fs::create_dir_all(out).ok();
        let path = format!("{}/replay.json", out);
        let body = serde_json::to_string(&recs).unwrap();
        std::fs::write(&path, &body).unwrap();
        println!("  回放 {} 帧 → {}（{:.1} MB）", recs.len(), path, body.len() as f64 / 1e6);
        // 直接生成可播放的单页
        let html = replay_html(&recs, cfg);
        std::fs::write(format!("{}/replay.html", out), html).unwrap();
        println!("  播放器 → {}/replay.html", out);
    }
}

fn bench() {
    let cfg = Config { seed: 1, ticks: 20000, home: "smart".into(), away: "smart".into() };
    let t0 = std::time::Instant::now();
    let (_e, _r) = sim::run(&cfg, false);
    let dt = t0.elapsed().as_secs_f64();
    println!("引擎 + Smart 脚本：{:.0} ticks/s（单核）", cfg.ticks as f64 / dt);
    // 空转基线：只有物理，动作固定为 Move(0,0)
    let mut eng = Engine::new(1);
    let act = [Action::Idle; world::N];
    let t1 = std::time::Instant::now();
    for _ in 0..cfg.ticks {
        eng.step(&act);
        eng.resolve();
    }
    let dt2 = t1.elapsed().as_secs_f64();
    println!("纯引擎（无决策）：{:.0} ticks/s（单核）", cfg.ticks as f64 / dt2);
    let _ = (t0, dt);
}

fn det() {
    let cfg = Config { seed: 7, ticks: 3000, home: "smart".into(), away: "chase".into() };
    let (a, ra) = sim::run(&cfg, true);
    let (b, rb) = sim::run(&cfg, true);
    let mut same = a.st.score == b.st.score && ra.len() == rb.len();
    for (x, y) in ra.iter().zip(rb.iter()) {
        if x.b != y.b || x.p != y.p || x.holder != y.holder {
            same = false;
            break;
        }
    }
    println!("同种子两次运行逐位一致：{}（{} 帧，比分 {:?}）", if same { "✅" } else { "❌" }, ra.len(), a.st.score);
}

fn replay_html(recs: &[trace::Record], cfg: &Config) -> String {
    let body = serde_json::to_string(recs).unwrap();
    format!(
        r##"<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>P2 replay</title>
<style>
html,body{{margin:0;background:#0b0f14;color:#cfe3f3;font:13px/1.6 ui-sans-serif,system-ui,"Noto Sans CJK SC",sans-serif}}
#w{{display:flex;gap:16px;padding:16px}}
canvas{{border:1px solid #1e2b3a;border-radius:8px;background:#0e1a14}}
h1{{font-size:15px;margin:0 0 6px}}
.k{{color:#7f96ad}}
#bar{{width:100%}}
</style></head><body>
<div id="w"><div><h1>P2 · 2.5D 回放 · {home} vs {away}</h1>
<canvas id="c" width="1050" height="680"></canvas>
<div><input id="bar" type="range" min="0" max="{n}" value="0" style="width:1050px"> <span id="t" class="k"></span></div>
</div></div>
<script>
const R={body};
const c=document.getElementById('c'),g=c.getContext('2d'),bar=document.getElementById('bar'),lab=document.getElementById('t');
const S=9.2, OX=28, OY=28;
function px(x,z){{return [OX+x*S, OY+z*S]}}
function draw(i){{
 const r=R[i]; g.clearRect(0,0,c.width,c.height);
 // 草坪
 g.fillStyle='#12301f'; g.fillRect(OX,OY,105*S,68*S);
 for(let k=0;k<14;k++){{ if(k%2){{g.fillStyle='rgba(255,255,255,0.020)'; g.fillRect(OX+k*105/14*S,OY,105/14*S,68*S);}} }}
 g.strokeStyle='rgba(200,235,215,0.55)'; g.lineWidth=1.4;
 g.strokeRect(OX,OY,105*S,68*S);
 g.beginPath(); g.moveTo(OX+52.5*S,OY); g.lineTo(OX+52.5*S,OY+68*S); g.stroke();
 g.beginPath(); g.arc(OX+52.5*S,OY+34*S,9.15*S,0,7); g.stroke();
 // 禁区
 g.strokeRect(OX,OY+(34-20.16)*S,16.5*S,40.32*S);
 g.strokeRect(OX+ (105-16.5)*S,OY+(34-20.16)*S,16.5*S,40.32*S);
 // 门
 g.fillStyle='#e9f3ff';
 g.fillRect(OX-4,(34-3.66)*S+OY,4,7.32*S);
 g.fillRect(OX+105*S,(34-3.66)*S+OY,4,7.32*S);
 // 球员
 for(let p=0;p<22;p++){{
   const q=r.p[p], u=px(q[0]/10,q[1]/10), home=p<11;
   g.beginPath(); g.arc(u[0],u[1],home?7:6.4,0,7);
   g.fillStyle=home?'#5aa9ff':'#ff8a5c'; g.fill();
   g.strokeStyle=(r.holder===p)?'#ffffff':'rgba(0,0,0,0.35)'; g.lineWidth=(r.holder===p)?2.6:1; g.stroke();
 }}
 const b=px(r.b[0],r.b[1]);
 g.beginPath(); g.arc(b[0],b[1],4.2,0,7); g.fillStyle='#fff'; g.fill();
 lab.textContent=`t=${{(i*0.05).toFixed(1)}}s  ${{r.s[0]}}:${{r.s[1]}}`;
}}
let i=0,playing=true;
bar.max=R.length-1;
bar.oninput=()=>{{i=+bar.value; draw(i);}};
function loop(){{ if(playing){{ i=(i+3)%R.length; bar.value=i; draw(i); }} requestAnimationFrame(loop); }}
c.onclick=()=>playing=!playing;
const seek=new URLSearchParams(location.search).get('t');
if(seek){{ i=Math.max(0,Math.min(R.length-1,Math.round(parseFloat(seek)/0.05))); bar.value=i; draw(i); }}
else draw(0);
loop();
</script></body></html>"##,
        home = cfg.home,
        away = cfg.away,
        n = recs.len().saturating_sub(1),
        body = body
    )
}
