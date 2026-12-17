//! 引擎：50 ms 决策 tick + 10 个 5 ms 物理子步。
//! 球在飞时 player 不能凭空改向，所以拦截发生在子步里，而不是决策时。

use crate::action::Action;
use crate::world::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Ev {
    Save(u8),
    Kick(u8, u8),          // 队, 球员序号
    PassOk(u8, u8),
    PassFail(u8, u8),
    Shot(u8, u8, u8),      // 队, 球员, 目标区（1 上左 … 6 下右）
    Goal(u8),
    Offside(u8),
    OutOfPlay(u8),
    Tackle(u8),
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Stats {
    pub pass_len_sum: f32,
    pub pass_len_n: u32,
    pub passes: [u32; 2],
    pub passes_ok: [u32; 2],
    pub shots: [u32; 2],
    pub goals: [u32; 2],
    pub tackles: [u32; 2],
    pub offsides: [u32; 2],
    pub out: [u32; 2],
    pub saves: [u32; 2],
    pub on_target: [u32; 2],
    pub cross_plane: [u32; 2],
    pub cross_frame: [u32; 2],
    pub dist: [f32; 2],
    pub gap_sum: [f32; 2],
    pub gap_n: [u32; 2],
    pub poss_n: [u32; 2],
    pub shot_dist_sum: [f32; 2],
    pub goal_nocross: u32,
    pub idle_ticks: [u32; 2],
}

pub struct Engine {
    pub st: State,
    pub stats: Stats,
    /// 篮球式"谁最近"缓存，避免每 tick 重算 22 次距离
    pub events: Vec<Ev>,
}

impl Engine {
    pub fn new(seed: u64) -> Engine {
        Engine { st: State::new(seed), stats: Stats::default(), events: Vec::with_capacity(8) }
    }

    pub fn reset(&mut self, seed: u64) {
        self.st = State::new(seed);
        self.stats = Stats::default();
        self.events.clear();
    }

    /// 一个决策 tick。
    pub fn step(&mut self, act: &[Action; N]) {
        self.events.clear();
        self.st.prev_ball = self.st.ball;
        // 1) 先处理持球者的动作（传球/射门立刻改变球的所有权与速度）
        let holder = self.st.holder;
        if holder >= 0 {
            let i = holder as usize;
            match act[i] {
                Action::Pass(to, power) => {
                    let j = (team_of(i) as usize) * TEAM_SIZE + (to as usize % TEAM_SIZE);
                    if j != i {
                        self.kick_pass(i, j, power);
                    }
                }
                Action::Shoot(ay, z, tech) => {
                    self.kick_shot(i, ay, z, tech);
                }
                // 不再直接改速度：带球走"加速逼近目标速度"，于是持球者也有惯性
                Action::Dribble(..) => {}
                _ => {}
            }
        }
        // 1.5) 抢断：无球者贴到持球者身边按概率断球
        if self.st.holder >= 0 {
            let h = self.st.holder as usize;
            let ht = team_of(h);
            let mut steal: Option<usize> = None;
            // 贴身逼抢：1.2 m 内每 tick 12%，避免持球者被围住却永远不丢球
            for i in 0..N {
                if team_of(i) == ht { continue; }
                let dx = self.st.pos[i][0] - self.st.pos[h][0];
                let dy = self.st.pos[i][1] - self.st.pos[h][1];
                if dx * dx + dy * dy < 1.44 && self.st.rng.chance(0.12) {
                    steal = Some(i);
                    break;
                }
            }
            for i in 0..N {
                if steal.is_some() { break; }
                if team_of(i) == ht || act[i] != Action::Tackle {
                    continue;
                }
                let dx = self.st.pos[i][0] - self.st.pos[h][0];
                let dy = self.st.pos[i][1] - self.st.pos[h][1];
                let d = (dx * dx + dy * dy).sqrt();
                if d < 2.2 {
                    let p = 0.55 - 0.06 * d;
                    if self.st.rng.chance(p.max(0.08)) {
                        steal = Some(i);
                        break;
                    }
                }
            }
            if let Some(i) = steal {
                self.st.holder = i as i16;
                self.st.last_touch = i as i16;
                self.st.offside_wait = -1;
                self.stats.tackles[team_of(i) as usize] += 1;
                self.events.push(Ev::Tackle(team_of(i) as u8));
            }
        }
        let st = &mut self.st;
        // 2) 其余球员的意图 → 期望速度，交给子步积分
        let mut want = [[0.0f32; 2]; N];
        for i in 0..N {
            let d = match act[i] {
                Action::Move(x, y) => {
                    let (tx, ty) = (x as f32 / 10.0, y as f32 / 10.0);
                    let dx = tx - st.pos[i][0];
                    let dy = ty - st.pos[i][1];
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist < 0.3 { [0.0, 0.0] } else {
                        let s = MAX_SPEED.min(dist * 3.0);
                        [dx / dist * s, dy / dist * s]
                    }
                }
                Action::Press => {
                    let dx = st.ball[0] - st.pos[i][0];
                    let dy = st.ball[1] - st.pos[i][1];
                    let d = (dx * dx + dy * dy).sqrt().max(1e-3);
                    [dx / d * MAX_SPEED, dy / d * MAX_SPEED]
                }
                Action::Dribble(dx, dy) => {
                    let (dx, dy) = (dx as f32, dy as f32);
                    let n = (dx * dx + dy * dy).sqrt().max(1.0);
                    [dx / n * MAX_SPEED * 0.8, dy / n * MAX_SPEED * 0.8]
                }
                _ => [0.0, 0.0],
            };
            // 持球者：只有 Dribble 能移动，其余动作原地（速度按 ACCEL 衰减）
            if st.holder == i as i16 {
                want[i] = match act[i] {
                    Action::Dribble(..) => d,
                    _ => [0.0, 0.0],
                };
            } else {
                want[i] = d;
            }
        }
        // 3) 物理子步
        let _ = st;
        for _ in 0..SUBSTEPS {
            self.phys(DT_PHYS, &want);
        }
        let st = &mut self.st;
        st.tick += 1;
        for i in 0..N {
            if st.cd[i] > 0 {
                st.cd[i] -= 1;
            }
        }
        for c in st.ctrl_cd.iter_mut() {
            *c = c.saturating_sub(1);
        }
        for k in 0..2 {
            if st.shot_cd[k] > 0 {
                st.shot_cd[k] -= 1;
            }
        }
        if st.holder >= 0 {
            let t = team_of(st.holder as usize);
            if st.poss_team != t as i8 {
                st.poss_team = t as i8;
                self.stats.poss_n[t as usize] += 1;
            }
            st.poss_ticks[t as usize] += 1;
        }
    }

    fn phys(&mut self, dt: f32, want: &[[f32; 2]; N]) {
        let st = &mut self.st;
        // 球员
        for i in 0..N {
            let dv = [want[i][0] - st.vel[i][0], want[i][1] - st.vel[i][1]];
            let dn = (dv[0] * dv[0] + dv[1] * dv[1]).sqrt();
            let a = ACCEL * dt;
            let k = if dn > a { a / dn } else { 1.0 };
            st.vel[i][0] += dv[0] * k;
            st.vel[i][1] += dv[1] * k;
            let sp = (st.vel[i][0].powi(2) + st.vel[i][1].powi(2)).sqrt();
            if sp > MAX_SPEED {
                st.vel[i][0] *= MAX_SPEED / sp;
                st.vel[i][1] *= MAX_SPEED / sp;
            }
            st.pos[i][0] += st.vel[i][0] * dt;
            st.pos[i][1] += st.vel[i][1] * dt;
            let sp2 = (st.vel[i][0].powi(2) + st.vel[i][1].powi(2)).sqrt();
            if sp2 < 0.2 { self.stats.idle_ticks[team_of(i) as usize] += 1; }
            let t = team_of(i) as usize;
            self.stats.dist[t] += sp2 * dt;
            // 场上边界（球员可以贴边但不能出界）
            st.pos[i][0] = st.pos[i][0].clamp(0.3, PITCH_L - 0.3);
            st.pos[i][1] = st.pos[i][1].clamp(0.3, PITCH_W - 0.3);
        }
        // 球
        if st.holder >= 0 {
            let h = st.holder as usize;
            st.ball = [st.pos[h][0], st.pos[h][1], BALL_R];
            st.ball_vel = [st.vel[h][0], st.vel[h][1], 0.0];
            st.spin = 0.0;
            return;
        }
        let v = st.ball_vel;
        let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        // 阻力 + 重力 + 马格努斯（与 P0 的常量一致：Cd≈0.2 等效系数）
        let drag = 0.0075 * sp;
        let mut acc = [-drag * v[0], -drag * v[1], -drag * v[2] - 9.81];
        if st.spin.abs() > 0.5 && sp > 1.0 {
            // ω 沿 +z，加速度方向 ω × v 的水平分量
            let hx = v[1];
            let hy = -v[0];
            let hn = (hx * hx + hy * hy).sqrt().max(1e-3);
            let a = 0.0038 * st.spin * sp;
            acc[0] += hx / hn * a;
            acc[1] += hy / hn * a;
        }
        st.ball_vel = [v[0] + acc[0] * dt, v[1] + acc[1] * dt, v[2] + acc[2] * dt];
        // 自转衰减
        st.spin *= (-dt / 4.0f32).exp();
        let b0 = st.ball;
        st.ball[0] += st.ball_vel[0] * dt;
        st.ball[1] += st.ball_vel[1] * dt;
        st.ball[2] += st.ball_vel[2] * dt;
        // 子步级门线穿越：记录真实交点，避免整 tick 跨越时被判成"没穿线"
        if st.cross_point.is_none() {
            let crossed = (b0[0] >= 0.0 && st.ball[0] < 0.0) || (b0[0] <= PITCH_L && st.ball[0] > PITCH_L);
            if crossed && st.holder < 0 {
                let line = if st.ball[0] < 0.0 { 0.0 } else { PITCH_L };
                let den = (b0[0] - st.ball[0]).abs().max(1e-6);
                let u = ((line - b0[0]) / (st.ball[0] - b0[0])).clamp(0.0, 1.0);
                let _ = den;
                let y = b0[1] + (st.ball[1] - b0[1]) * u;
                let z = b0[2] + (st.ball[2] - b0[2]) * u;
                st.cross_point = Some([y, z]);
                if std::env::var_os("SIM_CR").is_some() { eprintln!("DBGCR b0={:?} b={:?} y={:.2}", b0, st.ball, y); }
            }
        }
        if st.ball[2] < BALL_R {
            st.ball[2] = BALL_R;
            if st.ball_vel[2] < 0.0 {
                st.ball_vel[2] = -st.ball_vel[2] * 0.45;
                st.ball_vel[0] *= 0.92;
                st.ball_vel[1] *= 0.92;
                st.spin *= 0.8;
            }
        }
    }

    fn kick_pass(&mut self, i: usize, j: usize, power: u8) {
        let st = &mut self.st;
        let speed = 9.0 + power as f32 * 0.18; // 9..=27 m/s
        // 提前量：按球速估计飞行时间，瞄准接球人那时的位置
        let dx0 = st.pos[j][0] - st.pos[i][0];
        let dy0 = st.pos[j][1] - st.pos[i][1];
        let d0 = (dx0 * dx0 + dy0 * dy0).sqrt().max(1.0);
        let t = d0 / speed;
        let lead = 0.55 * t;
        let tx = st.pos[j][0] + st.vel[j][0] * lead;
        let ty = st.pos[j][1] + st.vel[j][1] * lead;
        let dx = tx - st.pos[i][0];
        let dy = ty - st.pos[i][1];
        let d = (dx * dx + dy * dy).sqrt().max(0.5);
        let loft: f32 = if d > 28.0 { 0.42 } else { 0.05 };
        let vz = speed * loft.sin();
        let vh = speed * loft.cos();
        st.ball = [st.pos[i][0], st.pos[i][1], BALL_R];
        st.ball_vel = [dx / d * vh, dy / d * vh, vz];
        st.spin = 0.0;
        self.stats.pass_len_sum += d;
        self.stats.pass_len_n += 1;
        let team_u = team_of(i) as usize;
        if st.last_kick_tick[team_u] > 0 {
            self.stats.gap_sum[team_u] += (st.tick - st.last_kick_tick[team_u]) as f32 * DT_DEC;
            self.stats.gap_n[team_u] += 1;
        }
        st.last_kick_tick[team_u] = st.tick;
        st.holder = -1;
        st.last_touch = i as i16;
        st.cd[i] = 8;
        st.poss_ticks[team_of(i) as usize] += 3;
        let team = team_of(i) as usize;
        self.stats.passes[team] += 1;
        // 越位线：防守方倒数第二名球员
        let def_team = 1 - team;
        let mut xs: Vec<f32> = (0..N).filter(|k| team_of(*k) as usize == def_team).map(|k| st.pos[k][0]).collect();
        xs.sort_by(|a, b| b.partial_cmp(a).unwrap());
        st.offside_line = xs.get(1).copied().unwrap_or(PITCH_L * 0.5);
        let rx = st.pos[j][0];
        let beyond = if team == 0 { rx > st.offside_line + 0.3 && rx > PITCH_L * 0.5 }
                     else { rx < st.offside_line - 0.3 && rx < PITCH_L * 0.5 };
        st.offside_wait = if beyond { j as i16 } else { -1 };
        self.events.push(Ev::Kick(team as u8, (i % TEAM_SIZE) as u8));
    }

    fn kick_shot(&mut self, i: usize, ay: i16, z: u8, tech: u8) {
        let st = &mut self.st;
        let team = team_of(i);
        let gx = goal_x(team);
        // 执行噪声：真实球员不是狙击手，横向 ~0.35 m、纵向 ~0.25 m
        let g = |rng: &mut crate::rng::Rng, s: f32| -> f32 {
            let u1 = rng.f32().max(1e-6);
            let u2 = rng.f32();
            s * (-2.0 * u1.ln()).sqrt() * (6.2831853 * u2).cos()
        };
        let gx_d = (gx - st.pos[i][0]).abs();
        let jy = g(&mut st.rng, 0.46 + 0.028 * gx_d);
        let jz = g(&mut st.rng, 0.34 + 0.022 * gx_d);
        let shank = st.rng.chance(0.06);
        let jy = if shank { jy + if st.rng.chance(0.5) { 1.9 } else { -1.9 } } else { jy };
        let target = [
            gx,
            (PITCH_W * 0.5 + ay as f32 / 100.0 + jy).clamp(PITCH_W * 0.5 - GOAL_HALF - 1.6, PITCH_W * 0.5 + GOAL_HALF + 1.6),
            ((z as f32 / 100.0).clamp(0.2, GOAL_H - 0.2) + jz).clamp(0.12, GOAL_H + 1.2),
        ];
        if std::env::var_os("SIM_DBG").is_some() {
            eprintln!("DBGSHOT team={} from=({:.1},{:.1}) target=({:.1},{:.1},{:.2})", team, st.pos[i][0], st.pos[i][1], target[0], target[1], target[2]);
        }
        let speed = match tech {
            0 => 33.0,
            1 | 2 => 26.0,
            3 => 18.0,
            _ => 28.0,
        };
        let dx = target[0] - st.pos[i][0];
        let dy = target[1] - st.pos[i][1];
        let d = (dx * dx + dy * dy).sqrt().max(1.0);
        let t = d / speed;
        // 抛体补偿：用无阻力近似算需要的 vz
        let vz = (target[2] - BALL_R + 0.5 * 9.81 * t * t) / t;
        st.ball = [st.pos[i][0], st.pos[i][1], BALL_R];
        st.ball_vel = [dx / d * speed, dy / d * speed, vz.min(14.0)];
        st.spin = match tech {
            1 => 34.0,   // 内脚背
            2 => -34.0,  // 外脚背
            3 => 6.0,    // 挑射
            _ => 0.0,
        };
        let team_u = team_of(i) as usize;
        if st.last_kick_tick[team_u] > 0 {
            self.stats.gap_sum[team_u] += (st.tick - st.last_kick_tick[team_u]) as f32 * DT_DEC;
            self.stats.gap_n[team_u] += 1;
        }
        st.last_kick_tick[team_u] = st.tick;
        st.holder = -1;
        st.last_touch = i as i16;
        st.cd[i] = 12;
        st.shot_from = [st.pos[i][0], st.pos[i][1]];
        st.shot_speed = speed;
        st.shot_tick = st.tick;
        st.shot_team = team;
        st.shot_cd[team as usize] = 100;
        self.stats.shots[team as usize] += 1;
        self.stats.shot_dist_sum[team as usize] += d;
        let zone = if target[1] < PITCH_W * 0.5 - 1.2 { 1 } else if target[1] > PITCH_W * 0.5 + 1.2 { 2 } else { 3 };
        self.events.push(Ev::Shot(team, (i % TEAM_SIZE) as u8, zone));
    }

    /// 子步结束后的规则检查：谁能控球、进球、出界。
    pub fn resolve(&mut self) {
        let st = &mut self.st;
        if st.holder >= 0 {
            // 越位哨
            if st.offside_wait == st.holder {
                let t = team_of(st.holder as usize);
                self.stats.offsides[t as usize] += 1;
                self.events.push(Ev::Offside(t));
                st.offside_wait = -1;
                // 交换球权
                st.holder = -1;
                st.ball_vel = [0.0; 3];
            }
            return;
        }
        // 球到门线：用上一帧到这一帧的连线求过线点，先问门将能不能扑到
        let pb = st.prev_ball;
        let b = st.ball;
        let cross_point = st.cross_point.take();
        if std::env::var_os("SIM_DBG").is_some() && (b[0] > 100.0 || pb[0] > 100.0) {
            eprintln!("DBGTRACE pb={:?} b={:?} v={:?}", pb, b, st.ball_vel);
        }
        let crossed = cross_point.is_some()
            || (pb[0] >= 0.0 && b[0] < 0.0)
            || (pb[0] <= PITCH_L && b[0] > PITCH_L);
        let cr = if let Some(cp) = cross_point {
            cp
        } else if crossed {
            let t = if pb[0] >= 0.0 && b[0] < 0.0 { pb[0] / (pb[0] - b[0]).max(1e-6) } else { (pb[0] - PITCH_L) / (pb[0] - b[0]).max(1e-6) };
            [b[1] + (pb[1] - b[1]) * (1.0 - t), b[2] + (pb[2] - b[2]) * (1.0 - t)]
        } else { [b[1], b[2]] };
        let in_y = (cr[0] - PITCH_W * 0.5).abs() < GOAL_HALF;
        if crossed {
            let stt = st.shot_team as usize;
            self.stats.cross_plane[stt] += 1;
            if in_y && cr[1] < GOAL_H {
                self.stats.cross_frame[stt] += 1;
            }
        }
        if crossed && cr[1] < GOAL_H && in_y {
            let def_team = if b[0] > PITCH_L * 0.5 { 1u8 } else { 0u8 };
            let gk = (def_team as usize) * TEAM_SIZE;
            // 只有"真的在飞行中的射门"才走门将扑救；否则（传球/解围撞进门）
            // 门将要能没收，不能把每一脚过线的球都当成射门去算扑救概率
            let live_shot = st.tick.wrapping_sub(st.shot_tick) <= 40 && st.shot_speed > 5.0 && st.shot_team == 1 - def_team;
            if !live_shot {
                let spd = (st.ball_vel[0] * st.ball_vel[0] + st.ball_vel[1] * st.ball_vel[1]).sqrt();
                let att = 1 - def_team;
                let by_att = st.last_touch >= 0 && team_of(st.last_touch as usize) == att;
                if !by_att || spd < 10.0 {
                    let gp0 = st.pos[gk];
                    st.holder = gk as i16;
                    st.ctrl_cd[gk] = 16;
                    st.last_touch = gk as i16;
                    st.ball = [gp0[0], gp0[1], BALL_R];
                    st.ball_vel = [0.0; 3];
                    st.spin = 0.0;
                    return;
                }
            }
            let line_x = if b[0] < PITCH_L * 0.5 { 0.0 } else { PITCH_L };
            let flight = (((line_x - st.shot_from[0]).powi(2) + (cr[0] - st.shot_from[1]).powi(2)).sqrt())
                / st.shot_speed.max(1.0);
            let t_avail = (flight - 0.20).max(0.0);
            // 0.90 m 臂展 + 2.20 m 的站位/预判（真实门将站在球门中心偏球侧 1.5~2 m，
            // 加上侧向跨步，能覆盖门框的一半以上；P0 只算了伸手半径，这里把站位补上）
            let reach = (3.4 * t_avail).min(2.6) + 0.90 + 2.20;
            let z_hi = 1.05 + 1.25 * (t_avail / 0.55).min(1.0);
            let gp = st.pos[gk];
            let lateral = ((cr[0] - gp[1]).abs() - reach).max(0.0);
            let vertical = (cr[1] - z_hi).max(0.0);
            let d = (lateral * lateral + vertical * vertical).sqrt();
            let p_save = 1.0 / (1.0 + (d / 0.18).exp());
            if std::env::var_os("SIM_DBG").is_some() {
                eprintln!("DBG cross b={:?} cr={:?} gk={} gp={:?} flight={:.2} reach={:.2} lat={:.2} ver={:.2} psave={:.3}",
                    b, cr, gk, gp, flight, reach, lateral, vertical, p_save);
            }
            if st.rng.chance(p_save) {
                st.holder = gk as i16;
                st.ctrl_cd[gk] = 16;
                st.last_touch = gk as i16;
                st.ball = [gp[0], gp[1], BALL_R];
                st.ball_vel = [0.0; 3];
                st.spin = 0.0;
                self.stats.saves[def_team as usize] += 1;
                self.events.push(Ev::Save(def_team));
                return;
            }
        }
        let live = st.tick.wrapping_sub(st.shot_tick) <= 40 && st.shot_speed > 5.0;
        let fast = (st.ball_vel[0] * st.ball_vel[0] + st.ball_vel[1] * st.ball_vel[1]).sqrt() > 12.0;
        if b[2] < GOAL_H && in_y && (b[0] < 0.12 || b[0] > PITCH_L - 0.12) && live && (crossed || fast) {
            if std::env::var_os("SIM_DBG").is_some() {
                eprintln!("DBGGOAL crossed={} b={:?} pb={:?} cr={:?}", crossed, b, pb, cr);
            }
            if !crossed {
                self.stats.goal_nocross += 1;
            }
            let t = if b[0] > PITCH_L * 0.5 { 0 } else { 1 };
            st.score[t as usize] += 1;
            self.stats.goals[t as usize] += 1;
            self.stats.on_target[t as usize] += 1;
            self.events.push(Ev::Goal(t));
            self.kickoff(1 - t);
            return;
        }
        // 出界
        if b[0] < -0.1 || b[0] > PITCH_L + 0.1 || b[1] < -0.1 || b[1] > PITCH_W + 0.1 {
            let t = if st.last_touch >= 0 { 1 - team_of(st.last_touch as usize) } else { 0 };
            self.stats.out[t as usize] += 1;
            self.events.push(Ev::OutOfPlay(t));
            self.restart(t);
            return;
        }
        // 控球判定
        let mut best = -1i16;
        let mut best_d = f32::INFINITY;
        let mut best_p = 0.0f32;
        // 射门飞行中：本方球员不会"接住"自己的射门；高空球不能用 2D 距离判定
        let is_shot = st.shot_tick + 40 > st.tick;
        let high = st.ball[2] > 1.9;
        for i in 0..N {
            if is_shot && team_of(i) == st.shot_team {
                continue;
            }
            if high {
                continue;
            }
            let d = st.dist_to_ball(i);
            let rad = if st.is_keeper(i) { 1.7 } else { 1.15 };
            if d > rad {
                continue;
            }
            let sp = (st.ball_vel[0].powi(2) + st.ball_vel[1].powi(2)).sqrt();
            let mut p = (0.92 - 0.012 * sp).clamp(0.15, 0.95);
            let _ = &mut p;
            if st.is_keeper(i) && (st.pos[i][0] - goal_x(1 - team_of(i))).abs() < 16.0 {
                p = (p + 0.2).min(0.98);
            }
            // 传球者自己 1 秒内不能立刻收回
            if st.cd[i] > 0 && st.last_touch == i as i16 {
                continue;
            }
            if d < best_d {
                best_d = d;
                best = i as i16;
                best_p = p;
            }
        }
        if best >= 0 && st.rng.chance(best_p) {
            let i = best as usize;
            let t = team_of(i);
            // 传球成功/失败统计
            if st.last_touch >= 0 {
                let lt = team_of(st.last_touch as usize);
                if lt == t {
                    self.stats.passes_ok[t as usize] += 1;
                    self.events.push(Ev::PassOk(t, (st.last_touch % TEAM_SIZE as i16) as u8));
                } else {
                    self.stats.passes_ok[lt as usize] = self.stats.passes_ok[lt as usize].saturating_sub(0);
                    self.events.push(Ev::PassFail(lt, (st.last_touch % TEAM_SIZE as i16) as u8));
                }
            }
            if st.is_keeper(i) && is_shot && team_of(i) != st.shot_team {
                self.stats.saves[t as usize] += 1;
                self.stats.on_target[t as usize] += 1;
                self.events.push(Ev::Save(t as u8));
            }
            if st.holder != best as i16 {
                st.ctrl_cd[best as usize] = 16; // 0.8 s 停球/观察，不能立刻再传
            }
            st.holder = best;
            st.last_touch = best;
            st.ball_vel = [0.0; 3];
            st.spin = 0.0;
            if st.offside_wait == best {
                st.offside_wait = -1;
            }
        }
    }

    /// 中圈开球：所有人回位，球给该队中锋。
    fn kickoff(&mut self, team: u8) {
        let st = &mut self.st;
        for i in 0..N {
            st.pos[i] = st.slot_pos(i);
            st.vel[i] = [0.0, 0.0];
            st.cd[i] = 0;
        }
        let cf = (team as usize) * TEAM_SIZE + 9;
        st.holder = cf as i16;
        st.last_touch = cf as i16;
        st.ball = [st.pos[cf][0], st.pos[cf][1], BALL_R];
        st.ball_vel = [0.0; 3];
        st.spin = 0.0;
        st.offside_wait = -1;
        st.shot_tick = 0;
    }

    fn restart(&mut self, team: u8) {
        let st = &mut self.st;
        // 把球放到最近的本方球员脚下
        let mut best = usize::MAX;
        let mut bd = f32::INFINITY;
        for i in 0..N {
            if team_of(i) == team {
                let d = st.dist_to_ball(i);
                if d < bd {
                    bd = d;
                    best = i;
                }
            }
        }
        if best != usize::MAX {
            let p = st.pos[best];
            st.ball = [p[0], p[1], BALL_R];
            st.holder = best as i16;
            st.last_touch = best as i16;
            st.ball_vel = [0.0; 3];
            st.spin = 0.0;
        }
    }
}
