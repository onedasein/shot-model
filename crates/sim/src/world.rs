//! 世界状态：SoA 布局（22 名球员的 pos/vel 各是定长数组），球有 z/vz。
//! 坐标：x 沿球场长边 0..105（主队向 +x 进攻），y 宽 0..68。

use crate::rng::Rng;

pub const PITCH_L: f32 = 105.0;
pub const PITCH_W: f32 = 68.0;
pub const GOAL_HALF: f32 = 3.66;
pub const GOAL_H: f32 = 2.44;
pub const N: usize = 22;
pub const TEAM_SIZE: usize = 11;
pub const MAX_SPEED: f32 = 7.2;
pub const ACCEL: f32 = 6.0;
pub const DT_DEC: f32 = 0.05;
pub const DT_PHYS: f32 = 0.005;
pub const SUBSTEPS: usize = 10;
pub const BALL_R: f32 = 0.11;
pub const SEC_PER_TICK: f32 = DT_DEC;

#[inline]
pub fn team_of(i: usize) -> u8 {
    if i < TEAM_SIZE { 0 } else { 1 }
}

/// 球队进攻方向：主队 +1，客队 −1。
#[inline]
pub fn attack_dir(t: u8) -> f32 {
    if t == 0 { 1.0 } else { -1.0 }
}

/// 该队进攻的球门 x 坐标。
#[inline]
pub fn goal_x(t: u8) -> f32 {
    if t == 0 { PITCH_L } else { 0.0 }
}

/// 4-3-3 的基准站位（沿 x 的比例、y 的绝对米），再按队伍镜像。
pub const SLOTS: [(f32, f32); 11] = [
    (0.045, 34.0),  // GK
    (0.20, 12.0),   // LB
    (0.17, 26.0),   // CB
    (0.17, 42.0),   // CB
    (0.20, 56.0),   // RB
    (0.34, 34.0),   // DM
    (0.42, 22.0),   // CM
    (0.42, 46.0),   // CM
    (0.62, 12.0),   // LW
    (0.66, 34.0),   // ST
    (0.62, 56.0),   // RW
];

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct State {
    pub pos: [[f32; 2]; N],
    pub vel: [[f32; 2]; N],
    pub ball: [f32; 3],
    pub ball_vel: [f32; 3],
    pub spin: f32,
    /// 控球者（全局编号），−1 = 球自由
    pub holder: i16,
    pub last_touch: i16,
    pub tick: u32,
    pub score: [u8; 2],
    pub poss_ticks: [u32; 2],
    /// 每个球员的动作冷却（tick 数），防止每 tick 都出脚
    pub cd: [u8; N],
    /// 越位线：最近一次传球时，防守方倒数第二名球员的 x（主队视角）
    pub offside_line: f32,
    pub offside_wait: i16,
    /// 最近一脚射门的出发位置与速度（算门将扑救时间用）
    pub shot_from: [f32; 2],
    pub shot_speed: f32,
    pub shot_tick: u32,
    pub shot_team: u8,
    pub prev_ball: [f32; 3],
    pub cross_point: Option<[f32; 2]>,
    pub last_kick_tick: [u32; 2],
    pub ctrl_cd: [u8; N],
    pub poss_team: i8,
    /// 每队射门冷却（tick），防止每 tick 都开炮
    pub shot_cd: [u8; 2],
    pub rng: Rng,
}

impl State {
    pub fn new(seed: u64) -> State {
        let mut s = State {
            pos: [[0.0; 2]; N],
            vel: [[0.0; 2]; N],
            ball: [PITCH_L * 0.5, PITCH_W * 0.5, BALL_R],
            ball_vel: [0.0; 3],
            spin: 0.0,
            holder: -1,
            last_touch: -1,
            tick: 0,
            score: [0, 0],
            poss_ticks: [0, 0],
            cd: [0; N],
            offside_line: PITCH_L * 0.5,
            offside_wait: -1,
            shot_from: [0.0; 2],
            shot_speed: 1.0,
            shot_tick: 0,
            shot_team: 0,
            prev_ball: [0.0; 3],
            cross_point: None,
            last_kick_tick: [0; 2],
            ctrl_cd: [0; N],
            poss_team: -1,
            shot_cd: [0; 2],
            rng: Rng::new(seed),
        };
        for i in 0..N {
            let t = team_of(i);
            let k = i % TEAM_SIZE;
            let (fx, fy) = SLOTS[k];
            let x = if t == 0 { fx * PITCH_L } else { PITCH_L - fx * PITCH_L };
            s.pos[i] = [x, fy];
        }
        // 开球：主队中锋脚下
        s.holder = 9;
        s.last_touch = 9;
        let p = s.pos[9];
        s.ball = [p[0], p[1], BALL_R];
        s
    }

    #[inline]
    pub fn slot_pos(&self, i: usize) -> [f32; 2] {
        let t = team_of(i);
        let k = i % TEAM_SIZE;
        let (fx, fy) = SLOTS[k];
        let x = if t == 0 { fx * PITCH_L } else { PITCH_L - fx * PITCH_L };
        [x, fy]
    }

    #[inline]
    pub fn dist_to_ball(&self, i: usize) -> f32 {
        let dx = self.pos[i][0] - self.ball[0];
        let dy = self.pos[i][1] - self.ball[1];
        (dx * dx + dy * dy).sqrt()
    }

    #[inline]
    pub fn is_keeper(&self, i: usize) -> bool {
        i % TEAM_SIZE == 0
    }
}
