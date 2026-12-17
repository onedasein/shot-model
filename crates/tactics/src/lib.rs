//! P1 分析层：真实比赛数据 → 传球图 / 球场控制 / 时空最短路。
//!
//! 数据来自 StatsBomb open-data（事件流 + 360 帧），坐标系 105×68。

pub mod control;
pub mod formation;
pub mod graph;
pub mod passmodel;
pub mod report;
pub mod bc;
pub mod statsbomb;
pub mod viz;
pub mod xt;
