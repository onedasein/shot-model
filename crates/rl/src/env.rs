//! 环境封装：把 sim::Engine 变成 PPO 能吃的 (obs, act, reward)。
//! 观测对两队做 180° 旋转，让"往 +x 进攻"成为两队的共同坐标系（权重共享的前提）。

use sim::action::Action;
use sim::world::*;
use sim::Engine;

pub const OBS: usize = 50;

/// 8 个罗盘方向（世界坐标单位向量）。持球者=带球方向，无球者=跑动方向。
pub const N_DIR: usize = 8;
pub const DIRS: [[f32; 2]; N_DIR] = [
    [1.0, 0.0],
    [0.7071, 0.7071],
    [0.0, 1.0],
    [-0.7071, 0.7071],
    [-1.0, 0.0],
    [-0.7071, -0.7071],
    [0.0, -1.0],
    [0.7071, -0.7071],
];
pub const A_HOLD: usize = N_DIR; // 8：回阵型站位
pub const A_PRESS: usize = N_DIR + 1; // 9
pub const A_TACKLE: usize = N_DIR + 2; // 10
pub const A_PASS0: usize = N_DIR + 3; // 11..=19：传给队友 k
pub const A_SHOOT0: usize = A_PASS0 + sim::TEAM_SIZE; // 20..=23：射四个角
pub const A_IDLE: usize = A_SHOOT0 + 4; // 24
pub const NACT: usize = A_IDLE + 1;

#[inline]
pub fn dir_of(t: u8) -> f32 {
    if t == 0 {
        1.0
    } else {
        -1.0
    }
}

/// 课程阶段：Full = 11v11 全场；FinalThird = 从禁区前 27 m 起手的"1v1 + 支援"场景。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Full,
    FinalThird,
    /// 2v2：9 号持球 + 10 号接应，客队 14 号贴身 + 15 号封线路
    TwoVTwo,
}

pub struct Env {
    pub stage: Stage,
    /// 1v1 场景里：持球者是否已经"过掉"了贴防的后卫（越过其身后 2 m）。
    pub beat: bool,
    /// 2v2 里「9 传给 10、40 tick 内再传回来」的次数（二过一）
    pub one_two: u32,
    /// 评测时用：1v1 回合里丢了球就收工（训练时不要，否则信用分配被截断）
    pub end_on_loss: bool,
    pub eng: Engine,
    pub ticks_per_dec: u32,
    pub max_ticks: u32,
    pub lambda: f32,
    pub t: u32,
    prev_xt: [f32; 2],
    started: [bool; 2],
    prev_holder_team: i8,
    prev_home_holder: i16,
    last_pass_tick: [u32; 2],
    pub pass_9_10: u32,
    pub pass_10_9: u32,
    one_two_from: Option<u32>,
    goal_this_dec: [f32; 2],
    pass_bonus: [f32; 2],
}

impl Env {
    pub fn new(seed: u64, ticks_per_dec: u32, max_ticks: u32, lambda: f32) -> Env {
        Self::with_stage(seed, ticks_per_dec, max_ticks, lambda, Stage::Full)
    }

    pub fn with_stage(seed: u64, ticks_per_dec: u32, max_ticks: u32, lambda: f32, stage: Stage) -> Env {
        let eng = Engine::new(seed);
        let mut e = Env {
            stage,
            beat: false,
            one_two: 0,
            end_on_loss: false,
            eng,
            ticks_per_dec,
            max_ticks,
            lambda,
            t: 0,
            prev_xt: [0.0; 2],
            started: [false; 2],
            prev_holder_team: -1,
            prev_home_holder: -1,
            last_pass_tick: [0; 2],
            pass_9_10: 0,
            pass_10_9: 0,
            one_two_from: None,
            goal_this_dec: [0.0; 2],
            pass_bonus: [0.0; 2],
        };
        match stage {
            Stage::FinalThird => e.reset_final_third(seed),
            Stage::TwoVTwo => {
                e.reset_final_third(seed);
                e.reset_two_v_two_support(seed);
            }
            Stage::Full => {}
        }
        e
    }

    /// 摆成"禁区前 1v1"：主队 9 号持球，客队一名后卫贴防，其余人拉到远处。
    fn reset_final_third(&mut self, seed: u64) {
        let mut rng = sim::rng::Rng::new(seed ^ 0xf00d_1234);
        let st = &mut self.eng.st;
        let by = 34.0 + rng.range(-6.0, 6.0);
        let ax = 89.0 + rng.range(-3.0, 4.0);
        st.tick = 0;
        st.score = [0, 0];
        st.pos[9] = [ax, by];
        st.vel[9] = [0.0, 0.0];
        st.holder = 9;
        st.last_touch = 9;
        st.ball = [ax, by, 0.11];
        st.ball_vel = [0.0, 0.0, 0.0];
        st.spin = 0.0;
        st.pos[11] = [103.0, 34.0];   // 客队门将
        st.vel[11] = [0.0, 0.0];
        st.pos[0] = [2.0, 34.0];       // 主队门将（原来漏了，被下面循环甩到中场去了）
        st.vel[0] = [0.0, 0.0];
        // 后卫站在持球者与球门之间（x 更大 = 更靠近 105 的球门）
        st.pos[14] = [ax + 3.2 + rng.range(-0.8, 0.8), by + rng.range(-3.0, 3.0)];
        st.vel[14] = [0.0, 0.0];
        for i in 0..N {
            if i == 0 || i == 9 || i == 11 || i == 14 {
                continue;
            }
            // 其余 18 人全部拉到自己半场的角落，确保 6 秒内不会有人来夹击 9 号
            let home = i < 11;
            st.pos[i] = if home {
                [48.0 + rng.range(0.0, 6.0), 2.0 + rng.range(0.0, 64.0)]
            } else {
                [48.0 + rng.range(0.0, 6.0), 2.0 + rng.range(0.0, 64.0)]
            };
            st.vel[i] = [0.0, 0.0];
        }
    }

    #[inline]
    fn rot(&self, t: u8, x: f32, y: f32) -> (f32, f32) {
        if t == 0 {
            (x, y)
        } else {
            (PITCH_L - x, PITCH_W - y)
        }
    }

    /// 22 名球员的观测。第 t 队的人在自己的旋转系里看世界。
    pub fn obs(&self) -> Vec<[f32; OBS]> {
        let st = &self.eng.st;
        let mut out = vec![[0.0f32; OBS]; N];
        let bx = st.ball[0];
        let by = st.ball[1];
        for i in 0..N {
            let t = team_of(i);
            let (px, py) = self.rot(t, st.pos[i][0], st.pos[i][1]);
            let d = dir_of(t);
            let (vx, vy) = (st.vel[i][0] * d, st.vel[i][1] * d);
            let mut o = [0.0f32; OBS];
            let mut k = 0;
            o[k] = px / PITCH_L;
            k += 1;
            o[k] = py / PITCH_W;
            k += 1;
            o[k] = vx / MAX_SPEED;
            k += 1;
            o[k] = vy / MAX_SPEED;
            k += 1;
            o[k] = if i % TEAM_SIZE == 0 { 1.0 } else { 0.0 };
            k += 1;
            let db = ((bx - st.pos[i][0]).powi(2) + (by - st.pos[i][1]).powi(2)).sqrt();
            o[k] = (db / PITCH_L).min(1.0);
            k += 1;
            // 球（相对）
            let (rbx, rby) = self.rot(t, bx, by);
            o[k] = (rbx - px) / PITCH_L;
            k += 1;
            o[k] = (rby - py) / PITCH_W;
            k += 1;
            o[k] = st.ball[2] / 3.0;
            k += 1;
            o[k] = st.ball_vel[0] * d / 35.0;
            k += 1;
            o[k] = st.ball_vel[1] * d / 35.0;
            k += 1;
            // 球门中心（旋转后总在 +x 方向）
            let (gx, gy) = self.rot(t, goal_x(t), PITCH_W * 0.5);
            o[k] = (gx - px) / PITCH_L;
            k += 1;
            o[k] = (gy - py) / PITCH_W;
            k += 1;
            o[k] = (db.min(60.0)) / 60.0;
            k += 1;
            // 最近 3 名队友 / 3 名对手
            let mut mates: Vec<(f32, usize)> = Vec::with_capacity(11);
            let mut opps: Vec<(f32, usize)> = Vec::with_capacity(11);
            for j in 0..N {
                if j == i {
                    continue;
                }
                let dd = ((st.pos[j][0] - st.pos[i][0]).powi(2) + (st.pos[j][1] - st.pos[i][1]).powi(2)).sqrt();
                if team_of(j) == t {
                    mates.push((dd, j));
                } else {
                    opps.push((dd, j));
                }
            }
            mates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            opps.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            for slot in 0..3 {
                if let Some(&(dd, j)) = mates.get(slot) {
                    let (qx, qy) = self.rot(t, st.pos[j][0], st.pos[j][1]);
                    o[k] = (qx - px) / PITCH_L;
                    k += 1;
                    o[k] = (qy - py) / PITCH_W;
                    k += 1;
                    o[k] = st.vel[j][0] * d / MAX_SPEED;
                    k += 1;
                    o[k] = st.vel[j][1] * d / MAX_SPEED;
                    k += 1;
                    o[k] = dd / PITCH_L;
                } else {
                    k += 5;
                }
                k += 1;
            }
            for slot in 0..3 {
                if let Some(&(dd, j)) = opps.get(slot) {
                    let (qx, qy) = self.rot(t, st.pos[j][0], st.pos[j][1]);
                    o[k] = (qx - px) / PITCH_L;
                    k += 1;
                    o[k] = (qy - py) / PITCH_W;
                    k += 1;
                    o[k] = st.vel[j][0] * d / MAX_SPEED;
                    k += 1;
                    o[k] = st.vel[j][1] * d / MAX_SPEED;
                    k += 1;
                    o[k] = dd / PITCH_L;
                } else {
                    k += 5;
                }
                k += 1;
            }
            let h = st.holder;
            o[k] = if h == i as i16 { 1.0 } else { 0.0 };
            k += 1;
            o[k] = if h >= 0 && team_of(h as usize) == t && h != i as i16 { 1.0 } else { 0.0 };
            k += 1;
            o[k] = if h < 0 { 1.0 } else { 0.0 };
            k += 1;
            o[k] = 1.0 - (self.t as f32 / self.max_ticks.max(1) as f32);
            k += 1;
            o[k] = (st.score[t as usize] as f32 - st.score[1 - t as usize] as f32) / 3.0;
            out[i] = o;
        }
        out
    }

    pub fn mask(&self, i: usize) -> [bool; NACT] {
        let st = &self.eng.st;
        let t = team_of(i);
        let mut m = [false; NACT];
        let is_holder = st.holder == i as i16;
        if is_holder {
            for a in 0..N_DIR { m[a] = true; }
            m[A_HOLD] = true;
            let dg = ((goal_x(t) - st.pos[i][0]).powi(2) + (PITCH_W * 0.5 - st.pos[i][1]).powi(2)).sqrt();
            if dg < 32.0 {
                for a in A_SHOOT0..=A_SHOOT0 + 3 {
                    m[a] = true;
                }
            }
            for k in 0..TEAM_SIZE {
                let j = t as usize * TEAM_SIZE + k;
                if j == i {
                    continue;
                }
                let dd = ((st.pos[j][0] - st.pos[i][0]).powi(2) + (st.pos[j][1] - st.pos[i][1]).powi(2)).sqrt();
                if dd < 45.0 {
                    m[A_PASS0 + k] = true;
                }
            }
        } else {
            for a in 0..N_DIR { m[a] = true; }
            m[A_HOLD] = true;
            m[A_PRESS] = true;
            m[A_TACKLE] = true;
            m[A_IDLE] = true;
        }
        m
    }

    fn decode(&self, i: usize, a: usize) -> Action {
        let st = &self.eng.st;
        let t = team_of(i);
        let d = dir_of(t);
        match a {
            0..=7 => {
                let dv = DIRS[a];
                let (dx, dy) = (if d > 0.0 { dv[0] } else { -dv[0] }, dv[1]);
                if st.holder == i as i16 {
                    Action::Dribble((dx * 100.0) as i16, (dy * 100.0) as i16)
                } else {
                    let tx: f32 = st.pos[i][0] + dx * 12.0;
                    let ty: f32 = st.pos[i][1] + dy * 12.0;
                    Action::move_to(tx.clamp(1.0, PITCH_L - 1.0), ty.clamp(1.0, PITCH_W - 1.0))
                }
            }
            A_HOLD => {
                let s = st.slot_pos(i);
                Action::move_to(s[0], s[1])
            }
            A_PRESS => Action::Press,
            A_TACKLE => Action::Tackle,
            x if x >= A_PASS0 && x < A_PASS0 + TEAM_SIZE => {
                let k = (x - A_PASS0) as usize;
                let j = t as usize * TEAM_SIZE + k;
                let dd = ((st.pos[j][0] - st.pos[i][0]).powi(2) + (st.pos[j][1] - st.pos[i][1]).powi(2)).sqrt();
                Action::Pass(k as u8, (55.0 + dd.min(40.0)) as u8)
            }
            x if x >= A_SHOOT0 && x < A_SHOOT0 + 4 => {
                let k = x - A_SHOOT0;
                let ay = if k % 2 == 0 { 250 } else { -250 } * (d as i16);
                let z = if k < 2 { 1.75 } else { 0.55 };
                Action::Shoot(ay, (z * 100.0) as u8, 0)
            }
            _ => Action::Idle,
        }
    }

    /// 在 1v1 摆位的基础上加一个接应点：主队 10 号在斜后方，客队 15 号封住 9→10 的回头线路。
    fn reset_two_v_two_support(&mut self, seed: u64) {
        let mut rng = sim::rng::Rng::new(seed ^ 0xbeef_5678);
        let st = &mut self.eng.st;
        let ax = st.pos[9][0];
        let by = st.pos[9][1];
        // 接应点：侧前方 10~13 m —— 让"回做"也能推进，而不是把球往回传
        let dy = if by < 34.0 { 11.0 } else { -11.0 };
        st.pos[10] = [ax + 2.0 + rng.range(0.0, 2.0), (by + dy).clamp(4.0, 64.0)];
        st.vel[10] = [0.0, 0.0];
        // 客队第二名防守者：站在 9 与 10 的连线中间偏后，专门封"回做"线路
        // 15 号站在 9 与球门之间，专门封"直塞身后"的线路
        st.pos[15] = [ax + 5.0 + rng.range(0.0, 2.0), by + rng.range(-1.5, 1.5)];
        st.vel[15] = [0.0, 0.0];
    }

    /// 推进一个决策步（若干 tick），返回两队奖励与是否结束。
    pub fn step(&mut self, acts: &[usize; N]) -> ([f32; 2], bool) {
        if self.stage != Stage::Full {
            let st = &self.eng.st;
            if st.holder == 9 && st.pos[9][0] > st.pos[14][0] + 2.0 {
                self.beat = true;
            }
        }
        let mut sim_act = [Action::Idle; N];
        for i in 0..N {
            sim_act[i] = self.decode(i, acts[i]);
        }
        self.goal_this_dec = [0.0; 2];
        for _ in 0..self.ticks_per_dec.max(1) {
            self.eng.step(&sim_act);
            self.eng.resolve();
            self.t += 1;
            for ev in self.eng.events.iter() {
                match ev {
                    sim::Ev::Goal(tt) => self.goal_this_dec[*tt as usize] += 1.0,
                    // 2v2 里给"传成功"一点钱：否则 6 秒窗口内传球永远被带球支配
                    sim::Ev::PassOk(tt, _) => {
                        self.last_pass_tick[*tt as usize] = self.t;
                        // 2v2 里给"传成功"一点钱：否则 6 秒窗口内传球永远被带球支配
                        if self.stage == Stage::TwoVTwo {
                            self.pass_bonus[*tt as usize] += 0.06;
                        }
                    }
                    _ => {}
                }
            }
        }
        // 奖励
        let st = &self.eng.st;
        let mut r = [0.0f32; 2];
        for tt in 0..2 {
            r[tt] += self.goal_this_dec[tt];
            r[tt] -= self.goal_this_dec[1 - tt];
            r[tt] += self.pass_bonus[tt];
            // 助攻奖励：进球前 3 秒内传成过 → 这次进球多给 0.05，让"传出去再进"比"一路带到进"值钱
            if self.goal_this_dec[tt] > 0.0 && self.t.saturating_sub(self.last_pass_tick[tt]) <= 60 {
                r[tt] += 0.15;
            }
        }
        self.pass_bonus = [0.0; 2];
        let ht: i8 = if st.holder >= 0 { team_of(st.holder as usize) as i8 } else { -1 };
        if self.prev_holder_team >= 0 && ht >= 0 && ht != self.prev_holder_team {
            r[self.prev_holder_team as usize] -= 0.03; // 丢球
        }
        self.prev_holder_team = ht;
        // 势函数塑形（Ng et al. 1999）：r = γΦ(s') − Φ(s)，不改变最优策略，只加速学习。
        // Φ = λ · xT/0.07（把 12×8 表的 0.03~0.07 归一到 0~1 量级）
        let holder_t = if ht >= 0 { ht as u8 } else { 0 };
        let xt_now = sim::policy::xt_at(holder_t, st.ball[0], st.ball[1]);
        const GAMMA: f32 = 0.995;
        let phi_now = self.lambda * xt_now / 0.07;
        let phi_prev = self.lambda * self.prev_xt[holder_t as usize] / 0.07;
        if self.started[holder_t as usize] {
            // 零和塑形：进攻方得多少，防守方就被扣多少。
            // 否则"永远不碰球"是最优策略（不碰球 = 不会丢球 = 不吃 −0.1）。
            let shape = GAMMA * phi_now - phi_prev;
            r[holder_t as usize] += shape;
            r[1 - holder_t as usize] += -shape;
        }
        self.started[holder_t as usize] = true;
        self.prev_xt[holder_t as usize] = xt_now;
        // 1v1 回合：主队一旦丢掉球权就收工（否则 1 个人会被 11 个人围剿，指标全失真）
        let lost = self.end_on_loss
            && self.stage == Stage::FinalThird
            && st.holder >= 11;
        // 二过一计数：主队内部 9→10 之后 40 tick 内又回到 9
        if self.stage == Stage::TwoVTwo {
            let h = st.holder;
            if h != self.prev_home_holder {
                if self.prev_home_holder == 9 && h == 10 { self.pass_9_10 += 1; }
                if self.prev_home_holder == 10 && h == 9 { self.pass_10_9 += 1; }
                if self.prev_home_holder == 9 && h == 10 {
                    self.one_two_from = Some(self.t);
                } else if self.prev_home_holder == 10
                    && h == 9
                    && self.one_two_from.map(|t0| self.t - t0 <= 40).unwrap_or(false)
                {
                    self.one_two += 1;
                    self.one_two_from = None;
                }
                self.prev_home_holder = h;
            }
        }
        let done = self.t >= self.max_ticks || lost;
        (r, done)
    }
}
