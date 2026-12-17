//! P1 的可视化：一张 105×68 的 SVG 叠加图（球场 + 控制场 + 传球网络 + 最优割）。

use std::fmt::Write;

pub struct Canvas {
    pub w: f64,
    pub h: f64,
    pub s: String,
}

impl Canvas {
    pub fn new(w: f64, h: f64) -> Canvas {
        let mut c = Canvas { w, h, s: String::new() };
        c.rect(0.0, 0.0, w, h, "#0b1016", None, 0.0);
        c
    }
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, fill: &str, stroke: Option<&str>, sw: f64) {
        let mut a = format!("<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" fill=\"{fill}\"");
        if let Some(s) = stroke {
            let _ = write!(a, " stroke=\"{s}\" stroke-width=\"{sw:.1}\"");
        }
        a.push_str("/>");
        self.s.push_str(&a);
    }
    pub fn line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, stroke: &str, w: f64, dash: Option<&str>) {
        let mut a = format!("<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{stroke}\" stroke-width=\"{w:.1}\"");
        if let Some(d) = dash {
            let _ = write!(a, " stroke-dasharray=\"{d}\"");
        }
        a.push_str("/>");
        self.s.push_str(&a);
    }
    pub fn circle(&mut self, x: f64, y: f64, r: f64, fill: &str, stroke: Option<&str>, sw: f64) {
        let mut a = format!("<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{r:.1}\" fill=\"{fill}\"");
        if let Some(s) = stroke {
            let _ = write!(a, " stroke=\"{s}\" stroke-width=\"{sw:.1}\"");
        }
        a.push_str("/>");
        self.s.push_str(&a);
    }
    pub fn text(&mut self, x: f64, y: f64, t: &str, size: f64, fill: &str, anchor: &str, weight: u32) {
        let _ = write!(
            self.s,
            "<text x=\"{x:.1}\" y=\"{y:.1}\" font-size=\"{size:.1}\" fill=\"{fill}\" text-anchor=\"{anchor}\" font-weight=\"{weight}\">{}</text>",
            esc(t)
        );
    }
    pub fn render(&self) -> String {
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\">\n{}</svg>\n",
            self.w, self.h, self.w, self.h, self.s
        )
    }
}

pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// 冷色→暖色的连续色标（控制场用）。
pub fn heat(t: f64) -> String {
    let t = t.clamp(0.0, 1.0);
    let (r, g, b) = if t < 0.5 {
        let u = t * 2.0;
        (20.0 + 30.0 * u, 40.0 + 120.0 * u, 90.0 + 60.0 * u)
    } else {
        let u = (t - 0.5) * 2.0;
        (50.0 + 205.0 * u, 160.0 + 60.0 * u, 150.0 - 60.0 * u)
    };
    format!("#{:02x}{:02x}{:02x}", r as u8, g as u8, b as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_is_well_formed() {
        let mut c = Canvas::new(100.0, 60.0);
        c.line(0.0, 0.0, 10.0, 10.0, "#fff", 1.0, None);
        c.text(5.0, 5.0, "a<b", 10.0, "#fff", "start", 400);
        let s = c.render();
        assert!(s.starts_with("<svg"));
        assert!(s.contains("a&lt;b"));
        assert!(s.trim_end().ends_with("</svg>"));
    }
}
