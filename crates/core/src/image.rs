//! RGB image buffer and a tiny list of drawing primitives that can be written as PNG or SVG.

use anyhow::Result;
use font8x8::UnicodeFonts;

#[derive(Clone)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[u8; 3]>,
}

impl Image {
    pub fn new(w: usize, h: usize, bg: [u8; 3]) -> Image {
        Image { w, h, px: vec![bg; w * h] }
    }
    pub fn png(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut e = png::Encoder::new(&mut out, self.w as u32, self.h as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        let mut w = e.write_header()?;
        w.write_image_data(self.px.as_flattened())?;
        w.finish()?;
        Ok(out)
    }
    /// Fills a rectangle with fractional edge coverage.
    pub fn fill(&mut self, x: f64, y: f64, w: f64, h: f64, c: [u8; 3], a: f32) {
        let (x1, y1) = ((x + w).min(self.w as f64), (y + h).min(self.h as f64));
        let (x, y) = (x.max(0.0), y.max(0.0));
        if x1 <= x || y1 <= y {
            return;
        }
        let part = |i: usize, lo: f64, hi: f64| ((i as f64 + 1.0).min(hi) - (i as f64).max(lo)) as f32;
        for j in y as usize..(y1.ceil() as usize).min(self.h) {
            for i in x as usize..(x1.ceil() as usize).min(self.w) {
                let p = &mut self.px[j * self.w + i];
                *p = mix(*p, c, a * part(i, x, x1) * part(j, y, y1));
            }
        }
    }
    pub fn text(&mut self, x: f64, y: f64, s: &str, c: [u8; 3], k: usize) {
        for (n, ch) in s.chars().enumerate() {
            // The basic font has no micro sign; "um" is clearer at this size anyway.
            let ch = if ch == 'µ' { 'u' } else { ch };
            let Some(g) = font8x8::BASIC_FONTS.get(ch) else {
                continue;
            };
            for (r, bits) in g.iter().enumerate() {
                for b in 0..8 {
                    if bits >> b & 1 == 1 {
                        let q = k as f64;
                        self.fill(x.round() + (n * 8 + b) as f64 * q, y.round() + r as f64 * q, q, q, c, 1.0);
                    }
                }
            }
        }
    }
    /// Fills a trapezoid. `(x0, x1)` is the edge at `y0`; `(x3, x2)` is the edge at `y1`.
    pub fn fill_trap(&mut self, y0: f64, x0: f64, x1: f64, y1: f64, x2: f64, x3: f64, c: [u8; 3], a: f32) {
        let (y_lo, y_hi) = (y0.min(y1), y0.max(y1));
        if y_hi <= y_lo || a <= 0.0 {
            return;
        }
        let rows0 = y_lo.max(0.0) as usize;
        let rows1 = (y_hi.ceil() as usize).min(self.h);
        for j in rows0..rows1 {
            let ycov = ((j as f64 + 1.0).min(y_hi) - (j as f64).max(y_lo)) as f32;
            if ycov <= 0.0 {
                continue;
            }
            let mid = ((j as f64 + 0.5).clamp(y_lo, y_hi) - y0) / (y1 - y0);
            let (left, right) = (x0 + (x3 - x0) * mid, x1 + (x2 - x1) * mid);
            let (l, r) = (left.min(right), left.max(right));
            self.fill(l, j as f64, (r - l).max(0.0), 1.0, c, a * ycov);
        }
    }
    pub fn draw(&mut self, prims: &[Prim]) {
        for p in prims {
            match p {
                Prim::Rect { x, y, w, h, fill, alpha, .. } => self.fill(*x, *y, *w, *h, *fill, *alpha),
                Prim::Trap { x0, x1, y0, x2, x3, y1, fill, alpha, .. } => self.fill_trap(*y0, *x0, *x1, *y1, *x2, *x3, *fill, *alpha),
                Prim::Text { x, y, s, color, size } => {
                    let k = (size / 8.0).round().max(1.0);
                    self.text(*x, *y - 8.0 * k, s, *color, k as usize)
                }
            }
        }
    }
    /// Box filter by an integer factor.
    pub fn shrink(&self, k: usize) -> Image {
        if k == 1 {
            return self.clone();
        }
        let mut o = Image::new(self.w / k, self.h / k, [0; 3]);
        for y in 0..o.h {
            for x in 0..o.w {
                let mut s = [0u32; 3];
                for j in 0..k {
                    for i in 0..k {
                        let p = self.px[(y * k + j) * self.w + x * k + i];
                        (0..3).for_each(|c| s[c] += p[c] as u32);
                    }
                }
                o.px[y * o.w + x] = s.map(|v| (v / (k * k) as u32) as u8);
            }
        }
        o
    }
}

#[inline]
pub fn mix(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [0, 1, 2].map(|i| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * t + 0.5) as u8)
}
pub fn luma(c: [u8; 3]) -> f32 {
    (c[0] as f32 * 0.3 + c[1] as f32 * 0.59 + c[2] as f32 * 0.11) / 255.0
}
/// Black or white, whichever reads better on `bg`.
pub fn ink(bg: [u8; 3]) -> [u8; 3] {
    if luma(bg) > 0.5 {
        [25, 28, 33]
    } else {
        [232, 235, 240]
    }
}

#[derive(Clone, Debug)]
pub enum Prim {
    Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        fill: [u8; 3],
        alpha: f32,
        title: String,
    },
    /// Trapezoid. `(x0, x1, y0)` is one edge and `(x3, x2, y1)` the other.
    Trap {
        x0: f64,
        x1: f64,
        y0: f64,
        x2: f64,
        x3: f64,
        y1: f64,
        fill: [u8; 3],
        alpha: f32,
        title: String,
    },
    /// `y` is the baseline.
    Text {
        x: f64,
        y: f64,
        s: String,
        color: [u8; 3],
        size: f64,
    },
}

pub fn svg(w: usize, h: usize, bg: [u8; 3], prims: &[Prim]) -> String {
    use std::fmt::Write;
    let esc = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    let hex = |c: &[u8; 3]| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]);
    let mut o = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"sans-serif\">\n<rect width=\"100%\" height=\"100%\" fill=\"{}\"/>\n",
        hex(&bg)
    );
    for p in prims {
        match p {
            Prim::Rect { x, y, w, h, fill, alpha, title } => {
                let _ = write!(o, "<rect x=\"{x:.3}\" y=\"{y:.3}\" width=\"{w:.3}\" height=\"{h:.3}\" fill=\"{}\"", hex(fill));
                if *alpha < 1.0 {
                    let _ = write!(o, " fill-opacity=\"{alpha:.3}\"");
                }
                if title.is_empty() {
                    o.push_str("/>\n");
                } else {
                    let _ = writeln!(o, "><title>{}</title></rect>", esc(title));
                }
            }
            Prim::Trap { x0, x1, y0, x2, x3, y1, fill, alpha, title } => {
                let _ = write!(o, "<polygon points=\"{x0:.3},{y0:.3} {x1:.3},{y0:.3} {x2:.3},{y1:.3} {x3:.3},{y1:.3}\" fill=\"{}\"", hex(fill));
                if *alpha < 1.0 {
                    let _ = write!(o, " fill-opacity=\"{alpha:.3}\"");
                }
                if title.is_empty() {
                    o.push_str("/>\n");
                } else {
                    let _ = writeln!(o, "><title>{}</title></polygon>", esc(title));
                }
            }
            Prim::Text { x, y, s, color, size } => {
                let _ = writeln!(o, "<text x=\"{x:.2}\" y=\"{y:.2}\" font-size=\"{:.1}\" fill=\"{}\">{}</text>", size * 1.2, hex(color), esc(s));
            }
        }
    }
    o.push_str("</svg>\n");
    o
}

/// Largest 1, 2 or 5 times a power of ten that is not above `v`.
pub fn nice(v: f64) -> f64 {
    let p = 10f64.powf(v.log10().floor());
    [5.0, 2.0, 1.0].into_iter().map(|k| k * p).find(|k| *k <= v * 1.0001).unwrap_or(p)
}
pub fn length_label(um: f64) -> String {
    if um >= 1000.0 {
        format!("{} mm", um / 1000.0)
    } else if um >= 0.999 {
        format!("{} µm", (um * 1000.0).round() / 1000.0)
    } else {
        format!("{} nm", (um * 1e6).round() / 1000.0)
    }
}
