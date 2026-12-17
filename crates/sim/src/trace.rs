//! 回放：每 tick 记一条压缩记录（球位 + 22 个球员位 + 控球者 + 比分）。
//! 存成 JSON 后可以用 web/replay.html 直接播放。

use crate::world::{State, N};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub b: [f32; 3],
    pub holder: i16,
    pub s: [u8; 2],
    /// 22 个球员的 xy（厘米量化，减小文件）
    pub p: Vec<[i16; 2]>,
}

impl From<&crate::engine::Engine> for Record {
    fn from(e: &crate::engine::Engine) -> Record {
        Record::from(&e.st)
    }
}

impl From<&State> for Record {
    fn from(st: &State) -> Record {
        let mut p = Vec::with_capacity(N);
        for i in 0..N {
            p.push([(st.pos[i][0] * 10.0) as i16, (st.pos[i][1] * 10.0) as i16]);
        }
        Record { b: st.ball, holder: st.holder, s: st.score, p }
    }
}
