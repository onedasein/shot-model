//! 极简 SVG 画布：不引入任何绘图依赖，输出可直接用浏览器打开的静态图。
//!
//! 选 SVG 而不是 PNG 的理由：文本可搜索、体积小、diff 友好，
//! 而且不需要在本机装字体光栅化工具链。

/// 深色底、高对比的调色板（与终端/编辑器主题一致）。
pub struct Canvas {
    pub w: f64,
    pub h: f64,
    pub bg: String,
    items: Vec<String>,
}

impl Canvas {
    pub fn new(w: f64, h: f64) -> Self {
        Self {
            w,
            h,
            bg: "#0b0f14".to_string(),
            items: Vec::new(),
        }
    }

    pub fn raw(&mut self, s: String) {
        self.items.push(s);
    }

    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, fill: &str, opacity: f64) {
        self.raw(format!(
            r#"<rect x="{x:.2}" y="{y:.2}" width="{w:.2}" height="{h:.2}" fill="{fill}" fill-opacity="{opacity:.3}"/>"#
        ));
    }

    pub fn frame(&mut self, x: f64, y: f64, w: f64, h: f64, color: &str, sw: f64, opacity: f64) {
        self.raw(format!(
            r#"<rect x="{x:.2}" y="{y:.2}" width="{w:.2}" height="{h:.2}" fill="none" stroke="{color}" stroke-width="{sw:.2}" stroke-opacity="{opacity:.3}"/>"#
        ));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn line(
        &mut self,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        color: &str,
        sw: f64,
        opacity: f64,
        dash: Option<&str>,
    ) {
        let dash_attr = dash
            .map(|d| format!(r#" stroke-dasharray="{d}""#))
            .unwrap_or_default();
        self.raw(format!(
            r#"<line x1="{x1:.2}" y1="{y1:.2}" x2="{x2:.2}" y2="{y2:.2}" stroke="{color}" stroke-width="{sw:.2}" stroke-opacity="{opacity:.3}"{dash_attr}/>"#
        ));
    }

    pub fn circle(&mut self, cx: f64, cy: f64, r: f64, fill: &str, opacity: f64) {
        self.raw(format!(
            r#"<circle cx="{cx:.2}" cy="{cy:.2}" r="{r:.2}" fill="{fill}" fill-opacity="{opacity:.3}"/>"#
        ));
    }

    pub fn ring(&mut self, cx: f64, cy: f64, r: f64, color: &str, sw: f64, opacity: f64) {
        self.raw(format!(
            r#"<circle cx="{cx:.2}" cy="{cy:.2}" r="{r:.2}" fill="none" stroke="{color}" stroke-width="{sw:.2}" stroke-opacity="{opacity:.3}"/>"#
        ));
    }

    pub fn polyline(&mut self, pts: &[(f64, f64)], color: &str, sw: f64, opacity: f64) {
        if pts.len() < 2 {
            return;
        }
        let d: String = pts
            .iter()
            .enumerate()
            .map(|(i, (x, y))| {
                if i == 0 {
                    format!("M{x:.2},{y:.2}")
                } else {
                    format!("L{x:.2},{y:.2}")
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        self.raw(format!(
            r#"<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw:.2}" stroke-opacity="{opacity:.3}" stroke-linecap="round" stroke-linejoin="round"/>"#
        ));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn text(
        &mut self,
        x: f64,
        y: f64,
        size: f64,
        fill: &str,
        anchor: &str,
        weight: u32,
        s: &str,
    ) {
        let t = escape(s);
        self.raw(format!(
            r#"<text x="{x:.2}" y="{y:.2}" font-size="{size:.1}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>"#
        ));
    }

    pub fn render(&self) -> String {
        let body = self.items.join("\n");
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0}" height="{h:.0}" viewBox="0 0 {w:.0} {h:.0}" font-family="ui-sans-serif, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
<rect width="{w:.0}" height="{h:.0}" fill="{bg}"/>
{body}
</svg>"#,
            w = self.w,
            h = self.h,
            bg = self.bg,
            body = body
        )
    }
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// viridis 色带（9 个控制点，线性插值）。用于 xG 曲面：低值深紫，高值亮黄。
pub fn viridis(t: f64) -> String {
    const STOPS: [(f64, [u8; 3]); 9] = [
        (0.000, [0x44, 0x01, 0x54]),
        (0.125, [0x48, 0x28, 0x78]),
        (0.250, [0x3e, 0x49, 0x89]),
        (0.375, [0x31, 0x68, 0x8e]),
        (0.500, [0x26, 0x82, 0x8e]),
        (0.625, [0x1f, 0x9e, 0x89]),
        (0.750, [0x35, 0xb7, 0x79]),
        (0.875, [0x6e, 0xce, 0x58]),
        (1.000, [0xfd, 0xe7, 0x25]),
    ];
    let t = t.clamp(0.0, 1.0);
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = if (t1 - t0).abs() < 1e-12 {
                0.0
            } else {
                (t - t0) / (t1 - t0)
            };
            let mix = |a: u8, b: u8| -> u8 {
                (a as f64 + (b as f64 - a as f64) * f).round().clamp(0.0, 255.0) as u8
            };
            return format!(
                "#{:02x}{:02x}{:02x}",
                mix(c0[0], c1[0]),
                mix(c0[1], c1[1]),
                mix(c0[2], c1[2])
            );
        }
    }
    "#fde725".to_string()
}

/// 线性映射：把 `v ∈ [a,b]` 映到 `[c,d]`。
pub fn map(v: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    if (b - a).abs() < 1e-12 {
        c
    } else {
        c + (v - a) / (b - a) * (d - c)
    }
}
