//! StatsBomb open-data 的最小解析层。
//!
//! 只保留 P1 需要的字段：事件流（射门/传球/带球/抢断）与 360 帧（全场站位）。
//! 坐标系是 StatsBomb 原生坐标：x ∈ [0,105] 指向进攻方向，y ∈ [0,68]。

use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize, Debug, Clone, PartialEq)]
pub struct Team {
    pub id: u32,
    pub name: String,
}

#[derive(Deserialize, Debug, Clone, PartialEq)]
pub struct Player {
    pub id: u32,
    pub name: String,
}

#[derive(Deserialize, Debug, Clone, PartialEq)]
pub struct Named {
    pub id: u16,
    pub name: String,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Event {
    pub id: String,
    pub index: u32,
    pub period: u8,
    pub minute: u32,
    pub second: u32,
    #[serde(rename = "type")]
    pub kind: Named,
    pub possession: Option<u16>,
    pub possession_team: Option<Team>,
    pub team: Option<Team>,
    pub player: Option<Player>,
    pub location: Option<[f64; 2]>,
    #[serde(default)]
    pub duration: Option<f64>,
    pub pass: Option<Pass>,
    pub shot: Option<Shot>,
    pub carry: Option<Carry>,
    pub tactics: Option<Tactics>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Pass {
    #[serde(default)]
    pub end_location: Option<Vec<f64>>,
    pub recipient: Option<Player>,
    pub height: Option<Named>,
    pub length: Option<f64>,
    pub angle: Option<f64>,
    pub outcome: Option<Named>,
    pub body_part: Option<Named>,
    #[serde(rename = "type")]
    pub pass_type: Option<Named>,
    pub technique: Option<Named>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Shot {
    pub statsbomb_xg: f64,
    #[serde(default)]
    pub end_location: Option<Vec<f64>>,
    pub outcome: Option<Named>,
    pub body_part: Option<Named>,
    #[serde(rename = "type")]
    pub shot_type: Option<Named>,
    pub freeze_frame: Option<Vec<FrozenPlayer>>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Carry {
    #[serde(default)]
    pub end_location: Option<Vec<f64>>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Tactics {
    pub formation: u32,
    #[serde(default)]
    pub lineup: Vec<LineupEntry>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct LineupEntry {
    pub player: Player,
    pub position: Named,
}

/// 射门事件里的 freeze_frame：固定 18 名场上球员的瞬时位置。
#[derive(Deserialize, Debug, Clone)]
pub struct FrozenPlayer {
    pub location: [f64; 2],
    pub player: Option<Player>,
    pub position: Option<Named>,
    pub teammate: bool,
}

/// 360 帧里的那条记录（没有球员 id，只有"队友/门将"标记）。
#[derive(Deserialize, Debug, Clone)]
pub struct Frame {
    pub event_uuid: String,
    #[serde(default)]
    pub visible_area: Vec<f64>,
    pub freeze_frame: Vec<FramePlayer>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct FramePlayer {
    pub location: [f64; 2],
    #[serde(default)]
    pub teammate: bool,
    #[serde(default)]
    pub actor: bool,
    #[serde(default)]
    pub keeper: bool,
}

#[derive(Deserialize, Debug, Clone)]
pub struct MatchInfo {
    pub match_id: u64,
    pub home_team: TeamSide,
    pub away_team: TeamSide,
    pub match_date: String,
}

#[derive(Deserialize, Debug, Clone)]
pub struct TeamSide {
    pub home_team_name: Option<String>,
    pub away_team_name: Option<String>,
    pub home_team_id: Option<u32>,
    pub away_team_id: Option<u32>,
}

pub struct Match {
    pub id: u64,
    pub events: Vec<Event>,
    pub frames: HashMap<String, Frame>,
    /// 队名 → 球队 id
    pub teams: HashMap<u32, String>,
}

impl Match {
    pub fn load(events_path: &str, frames_path: Option<&str>) -> std::io::Result<Match> {
        let raw = std::fs::read(events_path)?;
        let events: Vec<Event> = serde_json::from_slice(&raw)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        let mut frames = HashMap::new();
        if let Some(p) = frames_path {
            if let Ok(raw) = std::fs::read(p) {
                if let Ok(list) = serde_json::from_slice::<Vec<Frame>>(&raw) {
                    for f in list {
                        frames.insert(f.event_uuid.clone(), f);
                    }
                }
            }
        }

        let mut teams = HashMap::new();
        for e in &events {
            if let Some(t) = &e.team {
                teams.entry(t.id).or_insert_with(|| t.name.clone());
            }
            if let Some(t) = &e.possession_team {
                teams.entry(t.id).or_insert_with(|| t.name.clone());
            }
        }

        let id = events_path
            .rsplit('/')
            .next()
            .and_then(|f| f.trim_end_matches(".json").parse().ok())
            .unwrap_or(0);

        Ok(Match { id, events, frames, teams })
    }

    /// 比赛时长（秒），用于把分钟换算成绝对时间。
    pub fn clock(&self, e: &Event) -> f64 {
        let base = match e.period {
            1 => 0.0,
            2 => 45.0 * 60.0,
            3 => 90.0 * 60.0,
            4 => 105.0 * 60.0,
            _ => 0.0,
        };
        base + e.minute as f64 * 60.0 + e.second as f64
    }

    pub fn shots(&self) -> impl Iterator<Item = &Event> {
        self.events.iter().filter(|e| e.shot.is_some())
    }
}

/// 取前两个分量（StatsBomb 里射门的 end_location 有三元组，传球只有二元）。
pub fn loc2(v: &[f64]) -> [f64; 2] {
    [v[0], v[1]]
}

/// 把球场的 y 轴镜像：StatsBomb 里每支球队都向 +x 进攻，
/// 但要叠加两队的传控网络时，必须把客队翻到同一侧。
pub fn mirror_y(loc: [f64; 2]) -> [f64; 2] {
    [loc[0], 68.0 - loc[1]]
}

/// 到对方球门中心的角度（弧度，0 = 正对底线）。
pub fn angle_to_goal(loc: [f64; 2]) -> f64 {
    let dx = 105.0 - loc[0];
    let dy = 34.0 - loc[1];
    dy.atan2(dx)
}
