//! xT（expected threat）网格：把"当前位置值多少球"变成一个马尔可夫链。
//!
//! 做法完全照 Karun Singh 的原始定义：
//!   xT[i] = p_shot[i] · xG[i] + (1 − p_shot[i]) · Σ_j P[i→j] · xT[j]
//! 其中 i→j 来自带球/传球（完成）的位移，p_shot 是该格子里"下一步是射门"的比例。
//! 网格 12 列 × 8 行（0.875 m × 0.85 m 的格子不实用，原版也是 96 格）。

pub const COLS: usize = 12;
pub const ROWS: usize = 8;

#[derive(Debug, Clone)]
pub struct XtModel {
    pub grid: [[f64; ROWS]; COLS],
    /// 每个格子的采样数，用于挑网格时避开空区。
    pub support: [[u32; ROWS]; COLS],
    pub shots: [[u32; ROWS]; COLS],
    pub xg_sum: [[f64; ROWS]; COLS],
}

pub fn cell_of(loc: [f64; 2]) -> Option<(usize, usize)> {
    let cx = (loc[0] / 105.0 * COLS as f64).floor();
    let cy = (loc[1] / 68.0 * ROWS as f64).floor();
    if !(0.0..COLS as f64).contains(&cx) || !(0.0..ROWS as f64).contains(&cy) {
        return None;
    }
    Some((cx as usize, cy as usize))
}

impl XtModel {
    /// 从一组 (起点, 终点) 位移 计数出转移矩阵。终点用 carry/pass 的 end_location。
    pub fn from_moves(moves: &[(usize, usize, usize, usize)], shots: &[([f64; 2], f64)], iters: usize) -> XtModel {
        let mut trans = [[[0.0f64; ROWS]; COLS]; COLS * ROWS];
        let mut count = [[0u32; ROWS]; COLS];
        for &(ax, ay, bx, by) in moves {
            trans[ax * ROWS + ay][bx][by] += 1.0;
            count[ax][ay] += 1;
        }
        let mut shots_n = [[0u32; ROWS]; COLS];
        let mut xg_sum = [[0.0f64; ROWS]; COLS];
        for &(loc, xg) in shots {
            if let Some((cx, cy)) = cell_of(loc) {
                shots_n[cx][cy] += 1;
                xg_sum[cx][cy] += xg;
            }
        }

        // 行归一化成 P[i→j]
        let mut grid = [[0.0f64; ROWS]; COLS];
        for iter in 0..iters {
            let mut next = [[0.0f64; ROWS]; COLS];
            for cx in 0..COLS {
                for cy in 0..ROWS {
                    let n = count[cx][cy] + shots_n[cx][cy];
                    if n == 0 {
                        continue;
                    }
                    let p_shot = shots_n[cx][cy] as f64 / n as f64;
                    let mean_xg = if shots_n[cx][cy] > 0 {
                        xg_sum[cx][cy] / shots_n[cx][cy] as f64
                    } else {
                        0.0
                    };
                    let mut acc = 0.0;
                    let row = &trans[cx * ROWS + cy];
                    let total: f64 = count[cx][cy] as f64;
                    if total > 0.0 {
                        for nx in 0..COLS {
                            for ny in 0..ROWS {
                                acc += row[nx][ny] / total * grid[nx][ny];
                            }
                        }
                    }
                    next[cx][cy] = p_shot * mean_xg + (1.0 - p_shot) * acc;
                }
            }
            grid = next;
            let _ = iter;
        }

        XtModel { grid, support: count, shots: shots_n, xg_sum }
    }

    pub fn at(&self, loc: [f64; 2]) -> f64 {
        cell_of(loc).map(|(cx, cy)| self.grid[cx][cy]).unwrap_or(0.0)
    }

    /// 一次位移的期望收益（球从 a 到 b）。
    pub fn delta(&self, a: [f64; 2], b: [f64; 2]) -> f64 {
        self.at(b) - self.at(a)
    }

    /// 把网格摊平成 96 个数，方便算相关性 / 出图。
    pub fn flat(&self) -> Vec<f64> {
        let mut v = Vec::with_capacity(COLS * ROWS);
        for cx in 0..COLS {
            for cy in 0..ROWS {
                v.push(self.grid[cx][cy]);
            }
        }
        v
    }
}

/// 皮尔逊相关系数：用来做"两个独立训练出来的网格是否一致"的稳定性检验。
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len()) as f64;
    if n < 2.0 {
        return 0.0;
    }
    let ma = a.iter().take(a.len().min(b.len())).sum::<f64>() / n;
    let mb = b.iter().take(a.len().min(b.len())).sum::<f64>() / n;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for i in 0..a.len().min(b.len()) {
        let x = a[i] - ma;
        let y = b[i] - mb;
        num += x * y;
        da += x * x;
        db += y * y;
    }
    if da == 0.0 || db == 0.0 {
        0.0
    } else {
        num / (da.sqrt() * db.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_mapping_is_clipped() {
        assert_eq!(cell_of([0.0, 0.0]), Some((0, 0)));
        assert_eq!(cell_of([104.9, 67.9]), Some((11, 7)));
        assert_eq!(cell_of([105.0, 10.0]), None);
        assert_eq!(cell_of([-0.1, 10.0]), None);
    }

    #[test]
    fn forward_moves_are_worth_more() {
        // 一条"从后场一路推进到禁区内"的链，价值必须单调上升。
        let mut moves = Vec::new();
        for cx in 0..11 {
            for cy in 0..7 {
                moves.push((cx, cy, cx + 1, cy));
                moves.push((cx, cy, cx + 1, cy + 1));
                if cy > 0 {
                    moves.push((cx, cy, cx + 1, cy - 1));
                }
            }
        }
        let shots = vec![([98.0, 34.0], 0.3)];
        let m = XtModel::from_moves(&moves, &shots, 60);
        let back = m.at([10.0, 34.0]);
        let mid = m.at([52.0, 34.0]);
        let front = m.at([95.0, 34.0]);
        assert!(front > mid, "{front} > {mid}");
        assert!(mid > back, "{mid} > {back}");
    }

    #[test]
    fn pearson_basic() {
        assert!((pearson(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1e-9);
        assert!((pearson(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-9);
    }
}
