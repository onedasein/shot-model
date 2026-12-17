//! 混合动作空间。全部量化成整数，保证跨进程/跨机器可复现，也方便日后做 RL 的离散化 ABI。

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Action {
    /// 跑到目标点（厘米量化：tx/ty 单位 0.1 m）
    Move(i16, i16),
    /// 带球朝某方向推进（方向单位化后乘 0.01）
    Dribble(i16, i16),
    /// 传球：to = 队内序号（0..10，按全局编号的队友），power 0..=100
    Pass(u8, u8),
    /// 射门：瞄准点 (ay 相对球门中心, z) 厘米量化，tech 0..=3（0 抽射 1 内脚背 2 外脚背 3 挑射）
    Shoot(i16, u8, u8),
    /// 朝球方向压迫
    Press,
    /// 抢断（对最近持球者）
    Tackle,
    Idle,
}

impl Action {
    pub fn move_to(x: f32, y: f32) -> Action {
        Action::Move((x * 10.0) as i16, (y * 10.0) as i16)
    }
    pub fn target(self) -> Option<(f32, f32)> {
        match self {
            Action::Move(x, y) => Some((x as f32 / 10.0, y as f32 / 10.0)),
            _ => None,
        }
    }
}
