fn main() {
    let cfg = sim::Config { seed: 3, ticks: 20000, home: "smart".into(), away: "smart".into() };
    let mut eng = sim::Engine::new(cfg.seed);
    let scripts = [sim::Script::parse(&cfg.home), sim::Script::parse(&cfg.away)];
    let mut counts = std::collections::HashMap::new();
    let mut first_goal: Option<String> = None;
    for k in 0..cfg.ticks {
        let act = sim::policy::decide(&eng.st, scripts);
        eng.step(&act);
        eng.resolve();
        for e in eng.events.clone() {
            let key = format!("{:?}", e).split('(').next().unwrap().to_string();
            *counts.entry(key).or_insert(0) += 1;
            if let sim::Ev::Goal(t) = e {
                if first_goal.is_none() {
                    first_goal = Some(format!("tick {} team {} ball {:?} score {:?}", k, t, eng.st.ball, eng.st.score));
                }
            }
            if let sim::Ev::Save(t) = e { let _ = t; }
        }
    }
    println!("{:?}", counts);
    println!("first goal: {:?}", first_goal);
    println!("score {:?} shots {:?} saves {:?}", eng.st.score, eng.stats.shots, eng.stats.saves);
}
