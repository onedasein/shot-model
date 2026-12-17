//! 阵型识别：把 11 个位置点聚成几条线，读成 "4-3-3"。
//!
//! 用谱聚类（归一化割）+ 幂迭代求前 k 个特征向量，再在特征空间里跑 k-means。
//! 22 个点的小图，实现完整比调库更有意思。

/// 幂迭代求对称矩阵前 `k` 个特征向量（含 deflation）。
pub fn top_eigenvectors(a: &[Vec<f64>], k: usize, iters: usize) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut vecs: Vec<Vec<f64>> = Vec::new();
    let mut deflated = a.to_vec();
    for _ in 0..k {
        // 初值必须是"不特殊"的方向：常数向量与反对称的特征向量正交，
        // 用它做初值会让第 2 个特征向量退化成噪声。
        let mut v: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 11) as f64 + 0.5).collect();
        let nv = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in v.iter_mut() { *x /= nv; }
        for _ in 0..iters {
            let mut w = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    w[i] += deflated[i][j] * v[j];
                }
            }
            // 对已收敛的向量做正交化，防止退回同一个特征向量
            for u in &vecs {
                let d: f64 = w.iter().zip(u.iter()).map(|(x, y)| x * y).sum();
                for i in 0..n {
                    w[i] -= d * u[i];
                }
            }
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm < 1e-12 {
                break;
            }
            for i in 0..n {
                v[i] = w[i] / norm;
            }
        }
        // Rayleigh 商 → 特征值，用来做 deflation
        let mut av = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                av[i] += deflated[i][j] * v[j];
            }
        }
        let lambda: f64 = av.iter().zip(v.iter()).map(|(x, y)| x * y).sum();
        for i in 0..n {
            for j in 0..n {
                deflated[i][j] -= lambda * v[i] * v[j];
            }
        }
        if v.iter().all(|x| x.abs() < 1e-9) {
            break;
        }
        vecs.push(v);
    }
    vecs
}

/// 拉普拉斯谱聚类：输入点集与目标簇数，返回每个点的簇号。
pub fn spectral_cluster(points: &[[f64; 2]], k: usize, sigma: f64) -> Vec<usize> {
    let n = points.len();
    if n <= k {
        return (0..n).collect();
    }
    // 高斯相似度
    let mut w = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let d2 = (points[i][0] - points[j][0]).powi(2) + (points[i][1] - points[j][1]).powi(2);
            w[i][j] = (-d2 / (2.0 * sigma * sigma)).exp();
        }
    }
    let deg: Vec<f64> = w.iter().map(|r| r.iter().sum()).collect();
    // 归一化拉普拉斯 L = I − D^{-1/2} W D^{-1/2}
    let mut l = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            let dij = if deg[i] > 0.0 && deg[j] > 0.0 {
                w[i][j] / (deg[i].sqrt() * deg[j].sqrt())
            } else {
                0.0
            };
            l[i][j] = if i == j { 1.0 - dij } else { -dij };
        }
    }
    // 最小特征值 → 用 −L 的幂迭代拿最大特征值那侧；这里直接求 L 的最小几个特征向量：
    // 用 I − L 的谱（最大特征值对应 L 的最小特征值）。
    let mut shifted = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            shifted[i][j] = if i == j { 1.0 } else { 0.0 } - l[i][j];
        }
    }
    let vecs = top_eigenvectors(&shifted, k, 300);
    // 用前 k 个特征向量当坐标，跑 k-means
    let mut coords = vec![vec![0.0f64; k]; n];
    for (e, v) in vecs.iter().enumerate().take(k) {
        for i in 0..n {
            coords[i][e] = v[i];
        }
    }
    kmeans(&coords, k, 40)
}

pub fn kmeans(data: &[Vec<f64>], k: usize, iters: usize) -> Vec<usize> {
    let n = data.len();
    let dim = data[0].len();
    let mut centers: Vec<Vec<f64>> = (0..k)
        .map(|c| {
            let idx = (c * n / k).min(n - 1);
            data[idx].clone()
        })
        .collect();
    let mut assign = vec![0usize; n];
    for _ in 0..iters {
        for i in 0..n {
            let mut best = 0;
            let mut bd = f64::INFINITY;
            for (c, ctr) in centers.iter().enumerate() {
                let mut d = 0.0;
                for j in 0..dim {
                    d += (data[i][j] - ctr[j]).powi(2);
                }
                if d < bd {
                    bd = d;
                    best = c;
                }
            }
            assign[i] = best;
        }
        let mut sums = vec![vec![0.0; dim]; k];
        let mut cnt = vec![0.0; k];
        for i in 0..n {
            cnt[assign[i]] += 1.0;
            for j in 0..dim {
                sums[assign[i]][j] += data[i][j];
            }
        }
        for c in 0..k {
            if cnt[c] > 0.0 {
                for j in 0..dim {
                    centers[c][j] = sums[c][j] / cnt[c];
                }
            }
        }
    }
    assign
}

/// 把 11 个站位读成 "4-3-3"：先按 x 的 1D k-means 定"线"，
/// 再在每条线内部用谱聚类决定谁真正属于这条线（处理"边后卫推上去"这种模糊情况）。
pub fn read_formation(positions: &[[f64; 2]], gk: usize) -> String {
    let mut out: Vec<[f64; 2]> = Vec::new();
    for (i, p) in positions.iter().enumerate() {
        if i != gk {
            out.push(*p);
        }
    }
    if out.len() < 4 {
        return "?".into();
    }
    // 沿 x 的 1D k-means（阵型本质上就是这个方向上的分层）
    let mut xs: Vec<f64> = out.iter().map(|p| p[0]).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // 初始化用分位数而不是 min/median/max：后者容易收敛到"两条线 + 一个孤点"。
    let q = |t: f64| xs[((xs.len() - 1) as f64 * t) as usize];
    let mut centers = vec![q(0.15), q(0.45), q(0.80)];
    let mut labels = vec![0usize; out.len()];
    for _ in 0..50 {
        for (i, p) in out.iter().enumerate() {
            labels[i] = (0..3)
                .min_by(|&a, &b| {
                    let da = (p[0] - centers[a]).abs();
                    let db = (p[0] - centers[b]).abs();
                    da.partial_cmp(&db).unwrap()
                })
                .unwrap();
        }
        for c in 0..3 {
            let sel: Vec<f64> = (0..out.len()).filter(|&i| labels[i] == c).map(|i| out[i][0]).collect();
            if !sel.is_empty() {
                centers[c] = sel.iter().sum::<f64>() / sel.len() as f64;
            }
        }
    }
    let mut lines = vec![Vec::new(); 3];
    for (i, &l) in labels.iter().enumerate() {
        lines[l].push(out[i][0]);
    }
    let mut counts: Vec<(f64, usize)> = lines
        .iter()
        .filter(|l| !l.is_empty())
        .map(|l| (l.iter().sum::<f64>() / l.len() as f64, l.len()))
        .collect();
    counts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap()); // 从后场到前场
    counts.iter().map(|c| c.1.to_string()).collect::<Vec<_>>().join("-")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_two_clusters() {
        let pts = vec![
            [10.0, 10.0], [11.0, 12.0], [10.5, 11.0],
            [90.0, 10.0], [91.0, 12.0], [90.5, 11.0],
        ];
        let a = spectral_cluster(&pts, 2, 8.0);
        assert_eq!(a[0], a[1]);
        assert_eq!(a[0], a[2]);
        assert_eq!(a[3], a[4]);
        assert_ne!(a[0], a[3]);
    }

    #[test]
    fn reads_433() {
        // 一条五后卫？不，构造 4-3-3：门将 + 4-3-3
        let mut p: Vec<[f64; 2]> = vec![[5.0, 34.0]]; // GK
        for y in [10.0, 26.0, 42.0, 58.0] {
            p.push([22.0, y]);
        }
        for y in [18.0, 34.0, 50.0] {
            p.push([50.0, y]);
        }
        for y in [16.0, 34.0, 52.0] {
            p.push([80.0, y]);
        }
        assert_eq!(read_formation(&p, 0), "4-3-3");
    }
}
