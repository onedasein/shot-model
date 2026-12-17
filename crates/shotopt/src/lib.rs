//! 射门优化层：给定落点和球速，反解出脚方向（两点边值问题），
//! 再在 4 维参数空间上做网格搜索。
//!
//! 分层：
//! - [`solve`]：**一个**落点 → 出脚方向。这是"物理"到"决策"的边界。
//! - [`search`]：4 维网格 + 门将 + 执行噪声 → xG 曲面。

pub mod search;
pub mod solve;

pub use search::{
    curve_of, eval_cell, eval_full, scan, sweep, Cell, Grid, GridSpec, Noise, Settings, SweepPoint,
};
pub use solve::{direction, LaunchSolver};
