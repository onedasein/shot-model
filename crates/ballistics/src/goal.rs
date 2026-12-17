/// 球门几何。整个项目只有这一处定义尺寸，改这里即全项目生效。
#[derive(Clone, Copy, Debug)]
pub struct Goal {
    /// 半宽（m），FIFA 标准 7.32/2 = 3.66
    pub half_width: f64,
    /// 横梁高度（m），FIFA 标准 2.44
    pub height: f64,
    /// 球门线所在纵深（m）
    pub line_y: f64,
}

impl Goal {
    pub const fn fifa() -> Self {
        Self {
            half_width: 3.66,
            height: 2.44,
            line_y: 0.0,
        }
    }

    /// 球门平面上的点是否在门框内（贴柱算进）。
    pub fn inside(&self, x: f64, z: f64) -> bool {
        x.abs() <= self.half_width && (0.0..=self.height).contains(&z)
    }

    pub fn center(&self) -> (f64, f64) {
        (0.0, self.height * 0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inside_respects_frame() {
        let g = Goal::fifa();
        assert!(g.inside(0.0, 1.0));
        assert!(g.inside(3.66, 2.44));
        assert!(!g.inside(3.67, 1.0));
        assert!(!g.inside(0.0, 2.45));
        assert!(!g.inside(0.0, -0.1));
    }
}
