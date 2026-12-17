//! 脚本 AI。P2 的目标不是"强"，是"能踢出完整回合、可复现"。
//! Smart 用 P1 的 xT 当价值函数：传球看落点的 xT 增益，射门看距离×角度。

use crate::action::Action;
use crate::world::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    Random,
    Chase,
    Hold,
    Smart,
    /// 传球目标由行为克隆（条件 logit，`bc_params.rs`）打分，其余行为复用 Smart
    Bc,
}

impl Script {
    pub fn parse(s: &str) -> Script {
        match s {
            "bc" => Script::Bc,
            "random" => Script::Random,
            "chase" => Script::Chase,
            "hold" => Script::Hold,
            _ => Script::Smart,
        }
    }
}

/// 12×8 的 xT 表（列 = 从后场到前场，行 = 从右到左），按 P1 的形态拟合：
/// 后场 ≈ 0.031，禁区弧顶 ≈ 0.066，越靠中路越高。
pub fn xt_at(team: u8, x: f32, y: f32) -> f32 {
    // 换成"本方进攻方向"的归一化坐标
    let fx = if team == 0 { x / PITCH_L } else { 1.0 - x / PITCH_L };
    let fy = (y / PITCH_W).clamp(0.0, 1.0);
    let col = (fx * 11.0).clamp(0.0, 11.0);
    let row = (fy * 7.0).clamp(0.0, 7.0);
    let fwd = (col / 11.0).powf(2.1);
    let central = 1.0 - ((row - 3.5).abs() / 4.0).min(1.0);
    0.029 + 0.040 * fwd * (0.55 + 0.45 * central) - 0.004 * ((row - 3.5).abs() / 3.5)
}

fn shot_xg(from_x: f32, from_y: f32, team: u8) -> f32 {
    let gx = goal_x(team);
    let gy = PITCH_W * 0.5;
    let dx = (gx - from_x).abs();
    let dy = (gy - from_y).abs();
    let d = (dx * dx + dy * dy).sqrt();
    // 角度：球门两端张开的角度
    let half = GOAL_HALF;
    let ang = ((half / (d.max(1.0))).atan()) * 2.0; // 0..~0.9
    let base = 0.92 * (-d / 9.5).exp();
    (base * (ang / 0.62).min(1.15)).clamp(0.0, 0.92)
}

fn hash01(a: u32, b: u32) -> f32 {
    let mut x = a.wrapping_mul(0x9E3779B1) ^ b.wrapping_mul(0x85EBCA77);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2545F491);
    x ^= x >> 13;
    ((x >> 8) & 0xFFFF) as f32 / 65536.0
}

pub fn decide(st: &State, scripts: [Script; 2]) -> [Action; N] {
    let mut act = [Action::Idle; N];
    let ball_team: i8 = if st.holder >= 0 { team_of(st.holder as usize) as i8 } else { -1 };
    // 每队"离球最近的人"
    let mut nearest = [usize::MAX; 2];
    let mut nd = [f32::INFINITY; 2];
    for i in 0..N {
        let t = team_of(i) as usize;
        let d = st.dist_to_ball(i);
        if d < nd[t] {
            nd[t] = d;
            nearest[t] = i;
        }
    }
    // 每次决策只让"最近的两个人"去抢，其余保持站位
    for i in 0..N {
        let t = team_of(i);
        let ti = t as usize;
        let k = i % TEAM_SIZE;
        let script = scripts[ti];
        let has_ball = st.holder == i as i16;

        if has_ball {
            act[i] = match script {
                Script::Random => Action::move_to(st.rng_hack(i), 10.0 + hash01(st.tick, i as u32) * 48.0),
                Script::Hold => Action::Pass((k as u8 + 4) % 10, 20),
                Script::Chase => {
                    let gx = goal_x(t);
                    let dx = gx - st.pos[i][0];
                    let dy = PITCH_W * 0.5 - st.pos[i][1];
                    let d = (dx * dx + dy * dy).sqrt().max(1.0);
                    Action::Dribble((dx / d * 100.0) as i16, (dy / d * 100.0) as i16)
                }
                Script::Smart | Script::Bc => smart_ball(st, i, k, t, script),
            };
            continue;
        }

        act[i] = match script {
            Script::Hold => Action::move_to(st.slot_pos(i)[0], st.slot_pos(i)[1]),
            // BC 的无球跑位沿用 Smart 的规则（P3 只学了"传给谁"，没学跑位）
            Script::Bc => smart_off_ball(st, i, k, t, ball_team, nearest[ti]),
            Script::Random => {
                let x = 5.0 + hash01(st.tick / 7, i as u32) * (PITCH_L - 10.0);
                let y = 4.0 + hash01(st.tick / 5 + 11, i as u32) * (PITCH_W - 8.0);
                Action::move_to(x, y)
            }
            Script::Chase => {
                if ball_team == -1 || ball_team != t as i8 {
                    if nearest[ti] == i {
                        Action::Press
                    } else {
                        let s = st.slot_pos(i);
                        Action::move_to(s[0], s[1])
                    }
                } else {
                    let s = st.slot_pos(i);
                    Action::move_to(s[0], s[1])
                }
            }
            Script::Smart => smart_off_ball(st, i, k, t, ball_team, nearest[ti]),
        };
    }
    act
}

fn smart_off_ball(st: &State, i: usize, _k: usize, t: u8, ball_team: i8, nearest_i: usize) -> Action {
    let p = st.pos[i];
    let s = st.slot_pos(i);
    // 门将：站在"球—球门中心"连线上、离门 1.6 m，把角度切掉一半
    if i % TEAM_SIZE == 0 {
        // 门将守的是"对手进攻的那个门"
        let gx = goal_x(1 - t);
        let gy = PITCH_W * 0.5;
        let bx = st.ball[0];
        let by = st.ball[1];
        let dx = bx - gx;
        let dy = by - gy;
        let d = (dx * dx + dy * dy).sqrt().max(1.0);
        let off = 1.6f32.min(d * 0.25);
        return Action::move_to(gx - dx / d * off, (gy + dy / d * off).clamp(1.0, PITCH_W - 1.0));
    }
    let dir = attack_dir(t);
    if ball_team == t as i8 {
        // 本方控球：拉开、压上
        let bx = st.ball[0];
        let push = 5.0 * dir;
        let lateral = (p[1] - s[1]) * 0.2;
        Action::move_to((s[0] + (bx - s[0]) * 0.18 + push).clamp(1.0, PITCH_L - 1.0), (s[1] + lateral).clamp(1.0, PITCH_W - 1.0))
    } else if ball_team < 0 {
        if nearest_i == i {
            Action::Press
        } else {
            Action::move_to(s[0], s[1])
        }
    } else {
        // 对方控球：最近的人扑向持球者的预测位置
        let d = st.dist_to_ball(i);
        if nearest_i == i {
            if st.holder >= 0 {
                let h = st.holder as usize;
                return Action::move_to(
                    st.pos[h][0] + st.vel[h][0] * 0.35,
                    st.pos[h][1] + st.vel[h][1] * 0.35,
                );
            }
            return Action::Press;
        }
        if d < 2.2 {
            return Action::Tackle;
        }
        // 退防：站到球与本方球门之间
        let gx = goal_x(t);
        let gxd = gx - p[0];
        let gyd = PITCH_W * 0.5 - p[1];
        let gd = (gxd * gxd + gyd * gyd).sqrt().max(1.0);
        let back = 0.35;
        Action::move_to(
            (p[0] + gxd / gd * 3.0 + (st.ball[0] - p[0]) * back * 0.25).clamp(1.0, PITCH_L - 1.0),
            (p[1] + gyd / gd * 3.0 + (st.ball[1] - p[1]) * back * 0.25).clamp(1.0, PITCH_W - 1.0),
        )
    }
}

fn smart_ball(st: &State, i: usize, k: usize, t: u8, script: Script) -> Action {
    let p = st.pos[i];
    let gx = goal_x(t);
    let dgoal = ((gx - p[0]).powi(2) + (PITCH_W * 0.5 - p[1]).powi(2)).sqrt();
    // 1) 射门：先看线路有没有被封
    let xg = shot_xg(p[0], p[1], t);
    let mut lane_block = false;
    {
        let segx = gx - p[0];
        let segy = PITCH_W * 0.5 - p[1];
        let L2 = (segx * segx + segy * segy).max(1e-3);
        for o in 0..N {
            if team_of(o) == t { continue; }
            let ox = st.pos[o][0] - p[0];
            let oy = st.pos[o][1] - p[1];
            let u = ((ox * segx + oy * segy) / L2).clamp(0.0, 1.0);
            let px = p[0] + segx * u;
            let py = p[1] + segy * u;
            let dd = ((st.pos[o][0] - px).powi(2) + (st.pos[o][1] - py).powi(2)).sqrt();
            if u < 0.7 && dd < 0.9 { lane_block = true; break; }
        }
    }
    if !lane_block && ((dgoal < 16.5 && xg > 0.24) || (dgoal < 8.0 && xg > 0.12)) && st.shot_cd[t as usize] == 0 {
        // 瞄远角：射门方向偏向离门将远的一侧
        let dk = if t == 0 { 11 } else { 0 };
        let side = if st.pos[dk][1] > PITCH_W * 0.5 { -1.0 } else { 1.0 };
        let ay = (side * 2.2 * 100.0) as i16;
        let z = if xg > 0.22 { 160 } else { 110 };
        return Action::Shoot(ay, z, 0);
    }
    // 2) 传球：xT 增益 × 到位率（BC 模式改用条件 logit 打分选人）
    let mut best = (Action::Idle, 0.0f32);
    let mut bestd = f32::INFINITY;
    let mut best_key = f32::MIN;
    let me_xt = xt_at(t, p[0], p[1]);
    for j in 0..N {
        if j == i || team_of(j) != t {
            continue;
        }
        if j % TEAM_SIZE == 0 && dgoal > 30.0 {
            continue; // 不往回传门将
        }
        let q = st.pos[j];
        let dist = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
        if dist < 4.0 || dist > 42.0 {
            continue;
        }
        // BC 特征（进攻参考系）
        let bgu = [goal_x(1 - t) - p[0], PITCH_W * 0.5 - p[1]];
        let bgl = (bgu[0] * bgu[0] + bgu[1] * bgu[1]).sqrt().max(1e-3);
        let bu = [bgu[0] / bgl, bgu[1] / bgl];
        let bv = [bu[1], -bu[0]];
        let rel = [q[0] - p[0], q[1] - p[1]];
        let bdu = rel[0] * bu[0] + rel[1] * bu[1];
        let bdv = rel[0] * bv[0] + rel[1] * bv[1];
        let qg = [goal_x(1 - t) - q[0], PITCH_W * 0.5 - q[1]];
        let qgd = (qg[0] * qg[0] + qg[1] * qg[1]).sqrt().max(1e-3);
        let mut bc_score = 0.0f32;
        // 传球线路上的压迫
        let mut block = 0.0f32;
        for o in 0..N {
            if team_of(o) == t {
                continue;
            }
            let op = st.pos[o];
            let t_on_line = ((op[0] - p[0]) * (q[0] - p[0]) + (op[1] - p[1]) * (q[1] - p[1])) / (dist * dist).max(1e-3);
            if t_on_line > 0.05 && t_on_line < 0.95 {
                let px = p[0] + (q[0] - p[0]) * t_on_line;
                let py = p[1] + (q[1] - p[1]) * t_on_line;
                let dd = ((op[0] - px).powi(2) + (op[1] - py).powi(2)).sqrt();
                if dd < 2.2 {
                    block = block.max(1.0 - dd / 2.2);
                }
            }
        }
        let completion = (1.0 / (1.0 + (dist / 22.0).powi(2))) * (1.0 - 0.55 * block);
        let gain = xt_at(t, q[0], q[1]) - me_xt;
        let val = completion * (gain + 0.012) - 0.02 * (1.0 - completion);
        // BC 模式下用条件 logit 当排序键；是否真的出球仍由 xT 价值(val) 决定
        if script == Script::Bc {
            let f = [
                1.0f32,
                bdu / 30.0,
                bdv / 30.0,
                dist / 30.0,
                block,
                (1.0 - qgd / 105.0) + (bdu / dist) * 0.5,
            ];
            let mut sc = 0.0f32;
            for (k, x) in f.iter().enumerate() {
                sc += crate::bc_params::BC_CW[k] * x;
            }
            if sc > best_key {
                best_key = sc;
                best = (Action::Pass((j % TEAM_SIZE) as u8, (55.0 + dist.min(40.0)) as u8), val);
                bestd = dist;
            }
        } else if val > best.1 && dist < bestd + 8.0 {
            best = (Action::Pass((j % TEAM_SIZE) as u8, (55.0 + dist.min(40.0)) as u8), val);
            bestd = dist;
        }
    }
    // 2.5) 被贴身时不允许继续带球，必须传出去
    let mut pressed = false;
    for o in 0..N {
        if team_of(o) == t { continue; }
        let dx = st.pos[o][0] - p[0];
        let dy = st.pos[o][1] - p[1];
        if dx * dx + dy * dy < 6.25 { pressed = true; break; }
    }
    if st.ctrl_cd[i] > 0 {
        // 停球期间不传球：先带一步（真实球员也要 0.5~1 s 才能出球）
        return Action::Dribble(0, 0);
    }
    if pressed && best.1 > 0.0 {
        return best.0;
    }
    // 3) 带球推进
    let dirx = gx - p[0];
    let diry = PITCH_W * 0.5 - p[1];
    let n = (dirx * dirx + diry * diry).sqrt().max(1.0);
    let ahead = [p[0] + dirx / n * 6.0, p[1] + diry / n * 6.0];
    let drib_val = xt_at(t, ahead[0], ahead[1]) - me_xt + 0.004;
    if best.1 > drib_val + 0.004 && best.1 > 0.015 {
        best.0
    } else {
        let _ = k;
        Action::Dribble((dirx / n * 100.0) as i16, (diry / n * 100.0) as i16)
    }
}

impl State {
    /// Random 脚本用的确定性伪随机（不动引擎 rng，保证脚本不改变物理随机流）
    pub fn rng_hack(&self, i: usize) -> f32 {
        5.0 + hash01(self.tick / 9, i as u32 + 7) * (PITCH_L - 10.0)
    }
}
