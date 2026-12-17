//! 图论三件套：
//! 1. 传球网络（节点 = 球员，边 = 传球次数 / 成功率）
//! 2. 最大流 / 最小割（Dinic）——"三人逼抢预算下，切断哪几条通道最伤对方"
//! 3. 最短路（Dijkstra）——从后场到禁区的期望耗时最短路线

#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub to: usize,
    pub cap: f64,
    pub rev: usize,
}

#[derive(Debug, Clone, Default)]
pub struct FlowNet {
    pub adj: Vec<Vec<Edge>>,
}

fn dfs(
    adj: &mut Vec<Vec<Edge>>,
    it: &mut [usize],
    level: &[i32],
    v: usize,
    t: usize,
    f: f64,
) -> f64 {
    if v == t {
        return f;
    }
    while it[v] < adj[v].len() {
        let (to, cap, rev) = {
            let e = adj[v][it[v]];
            (e.to, e.cap, e.rev)
        };
        if cap > 1e-9 && level[to] == level[v] + 1 {
            let d = dfs(adj, it, level, to, t, f.min(cap));
            if d > 1e-9 {
                adj[v][it[v]].cap -= d;
                adj[to][rev].cap += d;
                return d;
            }
        }
        it[v] += 1;
    }
    0.0
}

impl FlowNet {
    pub fn new(n: usize) -> FlowNet {
        FlowNet { adj: vec![Vec::new(); n] }
    }

    pub fn add_edge(&mut self, a: usize, b: usize, cap: f64) {
        let ia = self.adj[a].len();
        let ib = self.adj[b].len();
        self.adj[a].push(Edge { to: b, cap, rev: ib });
        self.adj[b].push(Edge { to: a, cap: 0.0, rev: ia });
    }

    /// Dinic：返回 (最大流, 残留图可达集)。可达集就是 min-cut 的源侧。
    pub fn max_flow_min_cut(&mut self, s: usize, t: usize) -> (f64, Vec<bool>) {
        let n = self.adj.len();
        let mut flow = 0.0;
        loop {
            let mut level = vec![-1i32; n];
            level[s] = 0;
            let mut q = std::collections::VecDeque::new();
            q.push_back(s);
            while let Some(v) = q.pop_front() {
                for e in &self.adj[v] {
                    if e.cap > 1e-9 && level[e.to] < 0 {
                        level[e.to] = level[v] + 1;
                        q.push_back(e.to);
                    }
                }
            }
            if level[t] < 0 {
                break;
            }
            let mut it = vec![0usize; n];
            loop {
                let f = dfs(&mut self.adj, &mut it, &level, s, t, f64::INFINITY);
                if f <= 1e-9 {
                    break;
                }
                flow += f;
            }
        }
        let mut seen = vec![false; n];
        let mut q = std::collections::VecDeque::new();
        seen[s] = true;
        q.push_back(s);
        while let Some(v) = q.pop_front() {
            for e in &self.adj[v] {
                if e.cap > 1e-9 && !seen[e.to] {
                    seen[e.to] = true;
                    q.push_back(e.to);
                }
            }
        }
        (flow, seen)
    }
}

/// min-cut 真正切断的原边：容量 > 0 且从源侧指向汇侧。
pub fn cut_edges(
    side: &[bool],
    original: &[(usize, usize, f64)],
) -> Vec<(usize, usize, f64)> {
    let mut out = Vec::new();
    for &(a, b, c) in original {
        if c > 0.0 && side[a] && !side[b] {
            out.push((a, b, c));
        }
    }
    out.sort_by(|x, y| y.2.partial_cmp(&x.2).unwrap());
    out
}

/// 稠密小图的 Dijkstra（n ≤ 几十，O(n²) 比堆更快也更不容易写错）。
pub fn dijkstra(n: usize, edges: &[(usize, usize, f64)], src: usize) -> (Vec<f64>, Vec<usize>) {
    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![usize::MAX; n];
    let mut done = vec![false; n];
    dist[src] = 0.0;
    for _ in 0..n {
        let mut u = usize::MAX;
        for v in 0..n {
            if !done[v] && (u == usize::MAX || dist[v] < dist[u]) {
                u = v;
            }
        }
        if u == usize::MAX || dist[u].is_infinite() {
            break;
        }
        done[u] = true;
        for &(a, b, w) in edges {
            if a != u {
                continue;
            }
            if dist[u] + w < dist[b] {
                dist[b] = dist[u] + w;
                prev[b] = u;
            }
        }
    }
    (dist, prev)
}

pub fn path_from(prev: &[usize], t: usize) -> Vec<usize> {
    let mut p = Vec::new();
    let mut v = t;
    while v != usize::MAX && p.len() < 64 {
        p.push(v);
        v = prev[v];
    }
    p.reverse();
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_min_cut() {
        // 0 → {1,2} → 3。左侧容量 3+1，右侧 3+2，中间还有 1→2 容量 1。
        // 最大流 = 4（0→1→3 用 3，0→1→2→3 用 1 中的 1）。
        let mut net = FlowNet::new(4);
        let orig = vec![
            (0usize, 1usize, 3.0),
            (0, 2, 1.0),
            (1, 3, 3.0),
            (2, 3, 2.0),
            (1, 2, 1.0),
        ];
        for &(a, b, c) in &orig {
            net.add_edge(a, b, c);
        }
        let (flow, side) = net.max_flow_min_cut(0, 3);
        assert!((flow - 4.0).abs() < 1e-9, "{flow}");
        let ce = cut_edges(&side, &orig);
        let total: f64 = ce.iter().map(|e| e.2).sum();
        assert!((total - 4.0).abs() < 1e-9, "{:?}", ce);
    }

    #[test]
    fn dijkstra_picks_shorter_path() {
        let e = vec![(0usize, 1usize, 5.0), (1, 3, 1.0), (0, 2, 2.0), (2, 3, 2.0)];
        let (d, prev) = dijkstra(4, &e, 0);
        assert!((d[3] - 4.0).abs() < 1e-9, "{:?}", d);
        assert_eq!(path_from(&prev, 3), vec![0, 2, 3]);
    }
}
