//! 球飞行物理层：坐标约定、空气动力系数、RK4 积分器。
//!
//! 坐标系（球场系，右手系）：
//! - `x` 横向，`+x` = 射门球员的**左侧**
//! - `y` 纵深，球门线在 `y = 0`，射手在 `y > 0`，射门方向为 `-y`
//! - `z` 竖直向上，地面 `z = 0`
//!
//! 球门尺寸按 FIFA 标准：宽 7.32 m（半宽 3.66），高 2.44 m。

pub mod aero;
pub mod flight;
pub mod goal;
pub mod vec3;

pub use flight::{simulate, Crossing, Flight, Foot, Sample, Shot, SimConfig};
pub use goal::Goal;
pub use vec3::V3;
