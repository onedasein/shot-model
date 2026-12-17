fn main() {
    let cfg = sim::Config { seed: 3, ticks: 20000, home: "smart".into(), away: "smart".into() };
    let mut eng = sim::Engine::new(cfg.seed);
    let scripts = [sim::Script::parse(&cfg.home), sim::Script::parse(&cfg.away)];
    let (mut sum_x, mut n) = (0.0f64, 0u64);
    let mut holder_team = [0u64; 3];
    for _ in 0..cfg.ticks {
        let act = sim::policy::decide(&eng.st, scripts);
        eng.step(&act);
        eng.resolve();
        sum_x += eng.st.ball[0] as f64; n += 1;
        if eng.st.holder >= 0 { holder_team[sim::team_of(eng.st.holder as usize) as usize] += 1; }
        else { holder_team[2] += 1; }
    }
    println!("mean ball x = {:.1}  持有 tick：home {} away {} free {}", sum_x / n as f64, holder_team[0], holder_team[1], holder_team[2]);
    println!("shots {:?} goals {:?} saves {:?} poss {:?}", eng.stats.shots, eng.stats.goals, eng.stats.saves, eng.st.poss_ticks);
}
