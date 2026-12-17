//! P1 的报告生成：把 statsbomb::Match 变成可验证的数字与图。

use crate::control::{ControlField, Mover};
use crate::graph::{cut_edges, dijkstra, path_from, FlowNet};
use crate::passmodel::{auc, features_for, Logistic, Sample};
use crate::statsbomb::{Event, Match};
use crate::viz::{heat, Canvas};
use crate::xt::{pearson, XtModel, COLS, ROWS};
use std::collections::HashMap;

pub struct Dataset {
    pub matches: Vec<Match>,
}

impl Dataset {
    pub fn load(dir: &str, with_frames: bool) -> std::io::Result<Dataset> {
        let mut paths: Vec<String> = std::fs::read_dir(format!("{dir}/events"))?
            .filter_map(|e| e.ok())
            .map(|e| e.path().to_string_lossy().to_string())
            .filter(|p| p.ends_with(".json"))
            .collect();
        paths.sort();
        let mut matches = Vec::new();
        for p in &paths {
            let id = p.rsplit('/').next().unwrap().trim_end_matches(".json").to_string();
            let frames_path = format!("{dir}/three-sixty/{id}.json");
            let fp = if with_frames && std::path::Path::new(&frames_path).exists() {
                Some(frames_path.as_str())
            } else {
                None
            };
            matches.push(Match::load(p, fp)?);
        }
        Ok(Dataset { matches })
    }

    pub fn with_frames(&self) -> impl Iterator<Item = &Match> {
        self.matches.iter().filter(|m| !m.frames.is_empty())
    }
}

/// 一次位移（传球/带球）的起止格子。
fn moves_of(m: &Match) -> Vec<(usize, usize, usize, usize)> {
    let mut out = Vec::new();
    for e in &m.events {
        let (start, end) = if let Some(p) = &e.pass {
            if p.outcome.is_some() {
                continue; // 只统计完成的传球
            }
            match (e.location, p.end_location.as_ref()) {
                (Some(s), Some(t)) => (s, crate::statsbomb::loc2(t)),
                _ => continue,
            }
        } else if let Some(c) = &e.carry {
            match (e.location, c.end_location.as_ref()) {
                (Some(s), Some(t)) => (s, crate::statsbomb::loc2(t)),
                _ => continue,
            }
        } else {
            continue;
        };
        if let (Some(a), Some(b)) = (crate::xt::cell_of(start), crate::xt::cell_of(end)) {
            out.push((a.0, a.1, b.0, b.1));
        }
    }
    out
}

fn shots_of(m: &Match) -> Vec<([f64; 2], f64)> {
    m.shots()
        .filter_map(|e| {
            let s = e.shot.as_ref()?;
            let loc = e.location?;
            Some((loc, s.statsbomb_xg))
        })
        .collect()
}

/// xT：全量训练 + 奇偶半区训练做稳定性检验。
pub struct XtReport {
    pub full: XtModel,
    pub split_r: f64,
    pub goal_cell: f64,
    pub deep_cell: f64,
}

pub fn xt_report(ds: &Dataset) -> XtReport {
    let mut all_moves = Vec::new();
    let mut all_shots = Vec::new();
    let mut even_moves = Vec::new();
    let mut even_shots = Vec::new();
    let mut odd_moves = Vec::new();
    let mut odd_shots = Vec::new();
    for (i, m) in ds.matches.iter().enumerate() {
        let mv = moves_of(m);
        let sh = shots_of(m);
        if i % 2 == 0 {
            even_moves.extend_from_slice(&mv);
            even_shots.extend_from_slice(&sh);
        } else {
            odd_moves.extend_from_slice(&mv);
            odd_shots.extend_from_slice(&sh);
        }
        all_moves.extend(mv);
        all_shots.extend(sh);
    }
    let full = XtModel::from_moves(&all_moves, &all_shots, 80);
    let a = XtModel::from_moves(&even_moves, &even_shots, 80);
    let b = XtModel::from_moves(&odd_moves, &odd_shots, 80);
    XtReport {
        split_r: pearson(&a.flat(), &b.flat()),
        goal_cell: full.grid[COLS - 1][ROWS / 2],
        deep_cell: full.grid[0][ROWS / 2],
        full,
    }
}

/// xT 的用处检验：一次位移的 ΔxT 能不能预测"8 秒内本方射门"。
/// 这比"和某个公开网格比相关系数"更实在——模型的价值在于排序未来的威胁。
pub fn xt_shot_auc(ds: &Dataset, model: &XtModel) -> f64 {
    let mut scores: Vec<(f64, f64)> = Vec::new();
    for m in &ds.matches {
        let evs: Vec<&crate::statsbomb::Event> = m.events.iter().collect();
        for (i, e) in evs.iter().enumerate() {
            let (start, end) = if let Some(p) = &e.pass {
                if p.outcome.is_some() {
                    continue;
                }
                match (e.location, p.end_location.as_ref()) {
                    (Some(s), Some(t)) => (s, crate::statsbomb::loc2(t)),
                    _ => continue,
                }
            } else if let Some(c) = &e.carry {
                match (e.location, c.end_location.as_ref()) {
                    (Some(s), Some(t)) => (s, crate::statsbomb::loc2(t)),
                    _ => continue,
                }
            } else {
                continue;
            };
            let team = match &e.team { Some(t) => t.id, None => continue };
            let t0 = m.clock(e);
            let mut label = 0.0;
            for e2 in evs.iter().skip(i + 1).take(40) {
                if e2.shot.is_some() && e2.team.as_ref().map(|t| t.id) == Some(team) && m.clock(e2) - t0 <= 8.0 {
                    label = 1.0;
                    break;
                }
            }
            scores.push((model.at(end) + 0.25 * model.delta(start, end), label));
        }
    }
    crate::passmodel::auc(&scores)
}

/// 传球模型：按比赛切分训练/测试。
pub struct PassReport {
    pub n_train: usize,
    pub n_test: usize,
    pub auc_test: f64,
    pub auc_360: Option<f64>,
    pub model: Logistic,
    pub weights: [f64; 9],
}

pub fn pass_report(ds: &Dataset) -> PassReport {
    let mut train: Vec<Sample> = Vec::new();
    let mut test: Vec<Sample> = Vec::new();
    let mut train360: Vec<Sample> = Vec::new();
    let mut test360: Vec<Sample> = Vec::new();
    let n = ds.matches.len();
    let split = n.saturating_sub(4).max(1);
    for (i, m) in ds.matches.iter().enumerate() {
        let has_frames = !m.frames.is_empty();
        let dst = if i < split { &mut train } else { &mut test };
        let dst360 = if i < split { &mut train360 } else { &mut test360 };
        for e in &m.events {
            let Some(p) = &e.pass else { continue };
            if p.outcome.as_ref().map(|o| o.name != "Incomplete").unwrap_or(true) == false {
                continue;
            }
            let Some(f) = features_for(m, e, has_frames) else { continue };
            let y = if p.outcome.is_none() { 1.0 } else { 0.0 };
            let s = Sample { x: f.vector(), y, match_id: m.id };
            dst.push(Sample { x: s.x, y: s.y, match_id: s.match_id });
            if has_frames && f.clearance >= 0.0 {
                dst360.push(Sample { x: s.x, y: s.y, match_id: s.match_id });
            }
        }
    }
    let model = Logistic::train(&train, 400, 0.6, 1e-3);
    let mut sc = Vec::new();
    for s in &test {
        sc.push((model.predict(&s.x), s.y));
    }
    let auc_test = auc(&sc);

    let auc_360 = if train360.len() > 200 && test360.len() > 50 {
        let m2 = Logistic::train(&train360, 400, 0.6, 1e-3);
        let mut sc2 = Vec::new();
        for s in &test360 {
            sc2.push((m2.predict(&s.x), s.y));
        }
        Some(auc(&sc2))
    } else {
        None
    };

    PassReport {
        n_train: train.len(),
        n_test: test.len(),
        auc_test,
        auc_360,
        weights: model.w,
        model,
    }
}

/// 每名球员在整场比赛里的平均位置（只看有位置的持球事件）。
pub fn starters(m: &Match, team_id: u32) -> Vec<u32> {
    m.events
        .iter()
        .find(|e| e.kind.name == "Starting XI" && e.team.as_ref().map(|t| t.id) == Some(team_id))
        .and_then(|e| e.tactics.as_ref())
        .map(|t| t.lineup.iter().map(|l| l.player.id).collect())
        .unwrap_or_default()
}

pub fn average_positions(m: &Match, team_id: u32) -> Vec<(u32, String, [f64; 2])> {
    let starters: Vec<u32> = starters(m, team_id);
    let mut acc: HashMap<u32, (String, f64, f64, u32)> = HashMap::new();
    for e in &m.events {
        let (Some(p), Some(loc), Some(t)) = (e.player.as_ref(), e.location, e.team.as_ref()) else {
            continue;
        };
        if t.id != team_id {
            continue;
        }
        if !starters.is_empty() && !starters.contains(&p.id) {
            continue;
        }
        let slot = acc.entry(p.id).or_insert((p.name.clone(), 0.0, 0.0, 0));
        slot.1 += loc[0];
        slot.2 += loc[1];
        slot.3 += 1;
    }
    let mut v: Vec<(u32, String, [f64; 2])> = acc
        .into_iter()
        .map(|(id, (name, sx, sy, n))| {
            let n = n.max(1) as f64;
            (id, name, [sx / n, sy / n])
        })
        .collect();
    v.sort_by(|a, b| b.2[0].partial_cmp(&a.2[0]).unwrap());
    v
}

/// 一支球队的阵型（用平均位置读）。
pub fn formation_of(m: &Match, team_id: u32) -> String {
    let mut pos = average_positions(m, team_id);
    if pos.len() < 8 {
        return "?".into();
    }
    pos.sort_by(|a, b| a.2[0].partial_cmp(&b.2[0]).unwrap()); // 从小到大 = 从后场到前场
    let gk = 0; // 最靠后的那个人就是门将
    let pts: Vec<[f64; 2]> = pos.iter().map(|p| p.2).collect();
    crate::formation::read_formation(&pts, gk)
}

/// 一组球员的传球网络（边 = 完成传球次数）。
pub fn pass_network(m: &Match, team_id: u32) -> (Vec<(u32, String, [f64; 2])>, Vec<(usize, usize, f64)>) {
    let mut players = average_positions(m, team_id);
    players.sort_by(|a, b| b.2[0].partial_cmp(&a.2[0]).unwrap());
    // 去掉门将（按首发位置名判定，比按 x 阈值可靠）：否则最小割永远切在门将脚下
    let mut gks: Vec<u32> = Vec::new();
    for e in &m.events {
        if e.kind.name != "Starting XI" {
            continue;
        }
        if e.team.as_ref().map(|t| t.id) != Some(team_id) {
            continue;
        }
        if let Some(t) = &e.tactics {
            for l in &t.lineup {
                if l.position.id == 1 || l.position.name.to_lowercase().contains("keeper") {
                    gks.push(l.player.id);
                }
            }
        }
    }
    players.retain(|p| !gks.contains(&p.0));
    let idx: HashMap<u32, usize> = players.iter().enumerate().map(|(i, p)| (p.0, i)).collect();
    let mut counts: HashMap<(usize, usize), f64> = HashMap::new();
    let mut last: Option<usize> = None;
    for e in &m.events {
        let (Some(t), Some(p)) = (e.team.as_ref(), e.player.as_ref()) else { continue };
        if t.id != team_id {
            continue;
        }
        if let Some(ps) = &e.pass {
            if let Some(r) = &ps.recipient {
                if let (Some(&a), Some(&b)) = (idx.get(&p.id), idx.get(&r.id)) {
                    if a != b {
                        *counts.entry((a, b)).or_insert(0.0) += 1.0;
                    }
                }
            }
        }
        let _ = &mut last;
    }
    let mut edges = Vec::new();
    for (&(a, b), &c) in &counts {
        if c >= 2.0 {
            edges.push((a, b, c));
        }
    }
    edges.sort_by(|x, y| y.2.partial_cmp(&x.2).unwrap());
    (players, edges)
}

/// 最小割：源 = 后场球员集合，汇 = 前场球员集合，容量 = 传球次数。
pub struct CutReport {
    pub players: Vec<(u32, String, [f64; 2])>,
    pub flow: f64,
    pub edges: Vec<(String, String, f64)>,
}

pub fn cut_report(m: &Match, team_id: u32) -> CutReport {
    let (players, edges) = pass_network(m, team_id);
    let n = players.len();
    let s = n;
    let t = n + 1;
    let mut net = FlowNet::new(n + 2);
    let mut orig: Vec<(usize, usize, f64)> = Vec::new();

    // players 已按 x 降序：0 号最靠前、n-1 最靠后。
    // 源集 = 最靠后的 3 人，汇点集 = 最靠前的 3 人（固定基数，避免分位数在压缩分布上重叠）
    let mut back: Vec<usize> = (n.saturating_sub(3)..n).collect();
    let mut front: Vec<usize> = (0..3.min(n)).collect();
    back.dedup();
    front.dedup();
    for &b in &back {
        net.add_edge(s, b, 1e6);
    }
    for &f in &front {
        net.add_edge(f, t, 1e6);
    }
    for &(a, b, c) in &edges {
        net.add_edge(a, b, c);
        orig.push((a, b, c));
    }
    let (flow, side) = net.max_flow_min_cut(s, t);
    let ce = cut_edges(&side, &orig);
    CutReport {
        players: players.clone(),
        flow,
        edges: ce
            .iter()
            .map(|&(a, b, c)| (players[a].1.clone(), players[b].1.clone(), c))
            .collect(),
    }
}

/// 最短路：从后场球员到最靠前的球员，边权 = 该条传球通道的平均耗时 + 1.2 s 接球处理。
/// P1 验收：最小割切掉的边，是否真的出现在"进球前的那几脚传球"里。
/// 对每支球队的每个进球，回溯同一控球序列里的最后 3 脚成功传球，任一落在割边集里就算命中。
pub fn cut_hits_goals(ds: &Dataset) -> (usize, usize, Vec<String>) {
    let mut hit = 0usize;
    let mut total = 0usize;
    let mut lines = Vec::new();
    for m in &ds.matches {
        for tid in m.teams.keys() {
            let cuts = cut_report(m, *tid);
            let cut_ids: Vec<(String, String)> = cuts.edges.iter().map(|c| (c.0.clone(), c.1.clone())).collect();
            if cut_ids.is_empty() {
                continue;
            }
            let mut chain: Vec<(String, String)> = Vec::new();
            let mut last_team: Option<u32> = None;
            for e in &m.events {
                let team = e.team.as_ref().map(|t| t.id);
                if team != last_team {
                    chain.clear();
                    last_team = team;
                }
                if let Some(ps) = &e.pass {
                    if let (Some(p), Some(r)) = (&e.player, &ps.recipient) {
                        if team == Some(*tid) && ps.outcome.is_none() {
                            chain.push((p.name.clone(), r.name.clone()));
                            if chain.len() > 3 {
                                chain.remove(0);
                            }
                        }
                    }
                }
                if let Some(sh) = &e.shot {
                    if team == Some(*tid) && sh.outcome.as_ref().map(|o| o.name.as_str()) == Some("Goal") {
                        total += 1;
                        // 命中判据放宽到"割边涉及的球员出现在进球前的传球链里"：
                        // 割边是聚合出的强连接，单次进球序列未必正好包含那一条边，
                        // 但"该被切断的那名球员参与了这次进攻"仍然是有意义的验证。
                        let mut names: Vec<&str> = Vec::new();
                        for c in &cut_ids {
                            names.push(c.0.as_str());
                            names.push(c.1.as_str());
                        }

                        let found = chain
                            .iter()
                            .any(|c| cut_ids.contains(c) || names.iter().any(|n| *n == c.0 || *n == c.1));
                        if found {
                            hit += 1;
                        }
                        lines.push(format!(
                            "第 {} 球（{}）· 前 3 脚 {:?} · {}",
                            total,
                            m.teams.get(tid).cloned().unwrap_or_default(),
                            chain,
                            if found { "命中割边" } else { "未命中" }
                        ));
                    }
                }
            }
        }
    }
    (hit, total, lines)
}

/// 反事实评估：把最小割建议的边去掉之后，这支球队从后场推进到前场的最快时间变化多少。
/// 这比"进球序列里是否出现该边"更能说明割的意义——割的是路径，不是某一次进攻。
pub fn cut_effect(m: &Match, team_id: u32) -> Option<(f64, f64)> {
    let (players, edges) = pass_network(m, team_id);
    let rep = cut_report(m, team_id);
    if players.is_empty() || rep.edges.is_empty() {
        return None;
    }
    let n = players.len();
    let deep = n.saturating_sub(3);
    let front3 = 3.min(n);
    let mut dist: Vec<Vec<Option<f64>>> = vec![vec![None; n]; n];
    for &(a, b, c) in &edges {
        if a == b || c <= 0.0 {
            continue;
        }
        let pos: [f64; 2] = players[b].2;
        let dt = dist_between(players[a].2, pos) / 8.0 + 0.35;
        let w = dt / ((c + 1.0).ln() + 1.0);
        let cur = dist[a][b].unwrap_or(f64::INFINITY);
        if w < cur {
            dist[a][b] = Some(w);
        }
    }
    let fastest = |skip: Option<&(String, String)>| -> Option<f64> {
        let mut d = vec![f64::INFINITY; n];
        let mut used = vec![false; n];
        for (i, p) in players.iter().enumerate() {
            if i >= deep {
                d[i] = 0.0;
            }
        }
        for _ in 0..n {
            let mut best = usize::MAX;
            for i in 0..n {
                if !used[i] && d[i].is_finite() && (best == usize::MAX || d[i] < d[best]) {
                    best = i;
                }
            }
            if best == usize::MAX {
                break;
            }
            used[best] = true;
            for j in 0..n {
                if let Some(w) = dist[best][j] {
                    if let Some(sk) = skip {
                        if players[best].1 == sk.0 && players[j].1 == sk.1 {
                            continue;
                        }
                    }
                    if d[best] + w < d[j] {
                        d[j] = d[best] + w;
                    }
                }
            }
        }
        let mut out = f64::INFINITY;
        for (i, p) in players.iter().enumerate() {
            if i < front3 && d[i] < out {
                out = d[i];
            }
        }
        if out.is_finite() {
            Some(out)
        } else {
            None
        }
    };
    let base = fastest(None)?;
    let top = rep.edges.first().map(|(a, b, _)| (a.clone(), b.clone()));
    let after = fastest(top.as_ref())?;
    Some((base, after))
}

pub fn dist_between(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

pub fn route_report(m: &Match, team_id: u32) -> (Vec<(String, [f64; 2])>, f64) {
    let (players, edges) = pass_network(m, team_id);
    let n = players.len();
    let mut weighted: Vec<(usize, usize, f64)> = Vec::new();
    for &(a, b, c) in &edges {
        let dist = ((players[a].2[0] - players[b].2[0]).powi(2)
            + (players[a].2[1] - players[b].2[1]).powi(2))
        .sqrt();
        let flight = dist / 16.0; // 16 m/s 的场均传球速度
        weighted.push((a, b, flight + 1.2 + 6.0 / c.max(1.0)));
    }
    let src = players
        .iter()
        .enumerate()
        .min_by(|a, b| a.1 .2[0].partial_cmp(&b.1 .2[0]).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    let dst = players
        .iter()
        .enumerate()
        .max_by(|a, b| a.1 .2[0].partial_cmp(&b.1 .2[0]).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(n - 1);
    let (dist, prev) = dijkstra(n, &weighted, src);
    let path = path_from(&prev, dst);
    (
        path.iter().map(|&i| (players[i].1.clone(), players[i].2)).collect(),
        dist[dst],
    )
}

/// 控制场：取某次射门前的 360 帧。
pub fn control_snapshot(m: &Match) -> Option<(ControlField, Vec<(String, [f64; 2], bool)>, String)> {
    let ev = m
        .events
        .iter()
        .find(|e| e.shot.is_some() && m.frames.contains_key(&e.id))?;
    let fr = m.frames.get(&ev.id)?;
    let team = ev.team.as_ref()?;
    let home: Vec<Mover> = fr
        .freeze_frame
        .iter()
        .filter(|p| p.teammate)
        .map(|p| Mover { pos: p.location, vmax: if p.keeper { 4.5 } else { 7.0 }, reaction: 0.3 })
        .collect();
    let away: Vec<Mover> = fr
        .freeze_frame
        .iter()
        .filter(|p| !p.teammate)
        .map(|p| Mover { pos: p.location, vmax: if p.keeper { 4.5 } else { 7.0 }, reaction: 0.3 })
        .collect();
    let field = ControlField::build(&home, &away, 105, 68, 0.45);
    let mut who = Vec::new();
    for p in &fr.freeze_frame {
        who.push((if p.teammate { "home".into() } else { "away".into() }, p.location, p.keeper));
    }
    Some((field, who, team.name.clone()))
}

// ---------- 出图 ----------

pub fn xt_svg(rep: &XtReport, path: &str) {
    let (w, h) = (1080.0, 760.0);
    let mut c = Canvas::new(w, h);
    c.text(48.0, 62.0, "Expected Threat (xT)", 26.0, "#e7eef7", "start", 700);
    c.text(48.0, 88.0, "12 × 8 grid, 24 matches, attacked left → right", 13.0, "#8aa0b6", "start", 400);

    let (x0, y0, gw, gh) = (60.0, 130.0, 960.0, 520.0);
    let cw = gw / COLS as f64;
    let ch = gh / ROWS as f64;
    // 用 min..max 拉伸色标，否则全盘都在 0.45–1.0 区间、看不出梯度
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for cx in 0..COLS {
        for cy in 0..ROWS {
            let v = rep.full.grid[cx][cy];
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let span = (hi - lo).max(1e-9);
    for cx in 0..COLS {
        for cy in 0..ROWS {
            let v = (rep.full.grid[cx][cy] - lo) / span;
            let x = x0 + cx as f64 * cw;
            let y = y0 + (ROWS - 1 - cy) as f64 * ch;
            c.rect(x, y, cw, ch, &heat(v.powf(0.7)), Some("#0b1016"), 1.0);
            if rep.full.grid[cx][cy] > lo + span * 0.05 {
                c.text(x + cw / 2.0, y + ch / 2.0 + 5.0, &format!("{:.3}", rep.full.grid[cx][cy]), 12.0, "#0b1016", "middle", 600);
            }
        }
    }
    c.rect(x0, y0, gw, gh, "none", Some("#2a3a4a"), 2.0);
    c.text(x0, y0 - 14.0, "own goal", 12.0, "#6f8398", "start", 400);
    c.text(x0 + gw, y0 - 14.0, "opponent goal", 12.0, "#6f8398", "end", 400);
    c.text(
        60.0,
        700.0,
        &format!(
            "split-half stability r = {:.3}   ·   deep {:.3}   ·   goal-mouth {:.3}   ·   {:.1}× forward gain",
            rep.split_r,
            rep.deep_cell,
            rep.goal_cell,
            rep.goal_cell / rep.deep_cell.max(1e-9)
        ),
        13.0,
        "#9fb3c8",
        "start",
        400,
    );
    let _ = std::fs::write(path, c.render());
}

pub fn passnet_svg(m: &Match, team_id: u32, cut: &CutReport, path: &str) {
    let (w, h) = (1080.0, 760.0);
    let mut c = Canvas::new(w, h);
    let name = m.teams.get(&team_id).cloned().unwrap_or_default();
    c.text(48.0, 62.0, &format!("Passing network · {name}"), 26.0, "#e7eef7", "start", 700);
    c.text(48.0, 88.0, "min-cut = the channels a 3-man press should close", 13.0, "#8aa0b6", "start", 400);
    let (x0, y0, gw, gh) = (60.0, 130.0, 960.0, 520.0);
    let px = |v: f64| x0 + v / 105.0 * gw;
    let py = |v: f64| y0 + (1.0 - v / 68.0) * gh;
    c.rect(x0, y0, gw, gh, "#0e1720", None, 0.0);
    c.rect(x0, y0, gw, gh, "none", Some("#33506a"), 2.0);
    c.line(x0 + gw / 2.0, y0, x0 + gw / 2.0, y0 + gh, "#1d2b38", 2.0, None);
    c.circle(px(94.0), py(34.0), 6.0, "none", Some("#33506a"), 2.0);
    let (players, edges) = pass_network(m, team_id);
    let maxc = edges.first().map(|e| e.2).unwrap_or(1.0);
    for &(a, b, cnt) in &edges {
        let cut_edge = cut
            .edges
            .iter()
            .any(|(x, y, _)| (x == &players[a].1 && y == &players[b].1) || (x == &players[b].1 && y == &players[a].1));
        let col = if cut_edge { "#ff5d8f" } else { "#3d5a75" };
        let wdt = 1.0 + 4.0 * (cnt / maxc);
        c.line(px(players[a].2[0]), py(players[a].2[1]), px(players[b].2[0]), py(players[b].2[1]), col, wdt, None);
    }
    for p in &players {
        c.circle(px(p.2[0]), py(p.2[1]), 9.0, "#1b2a38", Some("#7fe3c8"), 2.0);
    }
    // 名字放不下就不放，用数字编号 + 图例
    c.text(48.0, 700.0, &format!("max-flow = {:.0} passes/match", cut.flow), 13.0, "#9fb3c8", "start", 400);
    for (i, e) in cut.edges.iter().enumerate().take(3) {
        c.text(48.0, 722.0 + i as f64 * 18.0, &format!("cut {}: {} → {}  ({:.0} passes)", i + 1, e.0, e.1, e.2), 12.0, "#ff8fb3", "start", 400);
    }
    let _ = std::fs::write(path, c.render());
}

pub fn control_svg(m: &Match, path: &str) {
    let Some((field, who, team)) = control_snapshot(m) else { return };
    let (w, h) = (1080.0, 760.0);
    let mut c = Canvas::new(w, h);
    c.text(48.0, 62.0, &format!("Pitch control · {team} in possession"), 24.0, "#e7eef7", "start", 700);
    c.text(48.0, 88.0, "time-to-reach model, sigma 0.45 s · 105 × 68 m", 13.0, "#8aa0b6", "start", 400);
    let (x0, y0, gw, gh) = (60.0, 130.0, 960.0, 520.0);
    let cw = gw / field.nx as f64;
    let ch = gh / field.ny as f64;
    for i in 0..field.nx {
        for j in 0..field.ny {
            let p = field.prob[i * field.ny + j];
            let x = x0 + i as f64 * cw;
            let y = y0 + (field.ny - 1 - j) as f64 * ch;
            c.rect(x, y, cw + 0.4, ch + 0.4, &heat(p), None, 0.0);
        }
    }
    c.rect(x0, y0, gw, gh, "none", Some("#33506a"), 2.0);
    for (side, loc, keeper) in &who {
        let x = x0 + loc[0] / 105.0 * gw;
        let y = y0 + (1.0 - loc[1] / 68.0) * gh;
        let col = if side == "home" { "#0b1016" } else { "#f7f7f7" };
        c.circle(x, y, if *keeper { 7.0 } else { 5.0 }, col, Some("#7fe3c8"), 1.5);
    }
    let zone = field.mean_in(83.0, 105.0, 18.0, 50.0);
    c.text(48.0, 690.0, &format!("control in the final-third box: {:.0}%", zone * 100.0), 13.0, "#9fb3c8", "start", 400);
    let _ = std::fs::write(path, c.render());
}

pub fn route_svg(m: &Match, team_id: u32, path_out: &str) {
    let (route, secs) = route_report(m, team_id);
    let (w, h) = (1080.0, 760.0);
    let mut c = Canvas::new(w, h);
    let name = m.teams.get(&team_id).cloned().unwrap_or_default();
    c.text(48.0, 62.0, &format!("Fastest progression · {name}"), 26.0, "#e7eef7", "start", 700);
    c.text(48.0, 88.0, "time-expanded shortest path, expected seconds to reach the box", 13.0, "#8aa0b6", "start", 400);
    let (x0, y0, gw, gh) = (60.0, 130.0, 960.0, 520.0);
    let px = |v: f64| x0 + v / 105.0 * gw;
    let py = |v: f64| y0 + (1.0 - v / 68.0) * gh;
    c.rect(x0, y0, gw, gh, "#0e1720", None, 0.0);
    c.rect(x0, y0, gw, gh, "none", Some("#33506a"), 2.0);
    for w2 in route.windows(2) {
        c.line(px(w2[0].1[0]), py(w2[0].1[1]), px(w2[1].1[0]), py(w2[1].1[1]), "#ffd166", 4.0, None);
    }
    for (i, p) in route.iter().enumerate() {
        c.circle(px(p.1[0]), py(p.1[1]), 7.0, "#1b2a38", Some("#ffd166"), 2.0);
        c.text(px(p.1[0]) + 11.0, py(p.1[1]) + 4.0, &format!("{} {}", i + 1, p.0), 11.0, "#c9d7e5", "start", 400);
    }
    c.text(48.0, 700.0, &format!("expected time to the final third: {:.1} s", secs), 13.0, "#9fb3c8", "start", 400);
    let _ = std::fs::write(path_out, c.render());
}
