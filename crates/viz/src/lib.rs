//! 三张图：xG 曲面、射门轨迹对比、距离扫描曲线。
//!
//! 全部手写 SVG，尺寸按浏览器/截图友好设计（1140 宽）。

pub mod figures;
pub mod svg;

pub use figures::{heatmap, sweep_chart, trajectories, TrajItem};
