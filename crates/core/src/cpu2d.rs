//! Top view software renderer with exact area coverage.
//!
//! The image is split into horizontal bands that are rendered in parallel. Within a
//! band, each body accumulates signed edge coverage for all its polygons and is then
//! composited in process order.

use crate::geom::{Rect, Xf};
use crate::image::{ink, length_label, mix, nice, Image, Prim};
use crate::scene::Scene;
use crate::tech::Kind;
use crate::walk::{walk, Sink, View2};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Opts2d {
    pub width: usize,
    pub height: usize,
    /// Region in dbu, or the whole top cell.
    pub region: Option<Rect>,
    pub background: [u8; 3],
    pub mask: u64,
    /// Subtrees smaller than this many pixels become coverage boxes.
    pub min_px: f64,
    pub decorations: bool,
    /// Draw the pins and text labels of the viewed cell.
    pub pins: bool,
}

/// The dbu window that shows `region` centred in a `w` x `h` image.
pub fn frame(region: &Rect, w: usize, h: usize, margin: f64) -> View2 {
    let s = ((w as f64) / region.w().max(1.0)).min(h as f64 / region.h().max(1.0)) * (1.0 - margin);
    let (cx, cy) = region.center();
    let (hw, hh) = (w as f64 / s / 2.0, h as f64 / s / 2.0);
    View2 { rect: Rect::new(cx - hw, cy - hh, cx + hw, cy + hh), px_per_dbu: s }
}

pub fn render(sc: &Scene, o: &Opts2d) -> Image {
    let margin = if o.region.is_some() { 0.0 } else { 0.04 };
    let view = frame(&o.region.unwrap_or(sc.extent()), o.width, o.height, margin);
    let (w, h) = (o.width, o.height);
    let mut img = Image::new(w, h, o.background);
    const BAND: usize = 64;
    img.px.par_chunks_mut(BAND * w).enumerate().for_each(|(b, rows)| {
        band(sc, o, &view, b * BAND, rows.len() / w, rows);
    });
    if o.pins {
        draw_pins(sc, o, &view, &mut img);
    }
    if o.decorations {
        img.draw(&scale_bar(w as f64, h as f64, view.px_per_dbu / sc.dbu(), ink(o.background)));
    }
    img
}

/// Labels of visible layers: a dot in the layer's colour and the text on a dark backdrop.
/// Labels that would overlap one already drawn are left out.
fn draw_pins(sc: &Scene, o: &Opts2d, view: &View2, img: &mut Image) {
    let k = if o.width.max(o.height) >= 1600 { 2usize } else { 1 };
    let ch = 8.0 * k as f64;
    let mut taken: Vec<Rect> = vec![];
    for p in sc.pins() {
        // Shown when a body of its layer is drawn (the mask counts solids, not layers).
        let shown = |l: usize| sc.solids.iter().enumerate().any(|(i, s)| s.layer == l && o.mask >> i & 1 == 1);
        if p.layer.is_some_and(|l| !shown(l)) {
            continue;
        }
        let x = (p.at.0 - view.rect.x0) * view.px_per_dbu;
        let y = (view.rect.y1 - p.at.1) * view.px_per_dbu;
        if x < 0.0 || y < 0.0 || x >= o.width as f64 || y >= o.height as f64 {
            continue;
        }
        let tw = p.text.chars().count() as f64 * ch + 6.0;
        let mut r = Rect::new(x + 5.0, y - ch / 2.0 - 3.0, x + 5.0 + tw, y + ch / 2.0 + 3.0);
        if r.x1 > o.width as f64 {
            r = Rect::new(r.x0 - tw - 10.0, r.y0, r.x1 - tw - 10.0, r.y1);
        }
        if taken.iter().any(|t| t.overlaps(&r)) {
            continue;
        }
        taken.push(r);
        let c = p.layer.map_or([235, 235, 235], |l| sc.tech.rgb(l));
        let d = 2.0 * k as f64;
        img.fill(x - d, y - d, 2.0 * d, 2.0 * d, c, 1.0);
        img.fill(r.x0, r.y0, r.w(), r.h(), [16, 18, 22], 0.8);
        img.text(r.x0 + 3.0, r.y0 + 3.0, &p.text, [240, 240, 240], k);
    }
}

pub fn scale_bar(w: f64, h: f64, px_per_um: f64, c: [u8; 3]) -> Vec<Prim> {
    let um = nice(w * 0.2 / px_per_um);
    let l = um * px_per_um;
    let y = h - 18.0;
    let r = |x, y, w, h| Prim::Rect { x, y, w, h, fill: c, alpha: 1.0, title: String::new() };
    vec![
        r(16.0, y, l, 3.0),
        r(16.0, y - 5.0, 2.0, 8.0),
        r(14.0 + l, y - 5.0, 2.0, 8.0),
        Prim::Text { x: 22.0, y: y - 7.0, s: length_label(um), color: c, size: 16.0 },
    ]
}

struct Band<'a> {
    sc: &'a Scene,
    /// Top-level dbu to band pixels (y down).
    to_px: Xf,
    w: usize,
    h: usize,
    acc: Vec<f32>,
    mask: u64,
    used: bool,
}

/// Fill opacity by layer type: cuts and gates stay readable over metal.
pub fn fill_alpha(k: Kind) -> f32 {
    match k {
        Kind::DeepWell | Kind::Well => 0.35,
        Kind::Implant | Kind::Pad | Kind::Active => 0.25,
        // The gate hides the oxide below it.
        Kind::GateOxide => 0.0,
        Kind::Contact | Kind::Via => 0.9,
        Kind::Marker => 0.6,
        _ => 0.6,
    }
}

/// Exact area coverage (0 to 1) of the solids in `mask` over a `w` x `h` raster that shows
/// `view.rect`, rows from the top. Overlapping shapes count once.
pub fn coverage(sc: &Scene, view: &View2, w: usize, h: usize, mask: u64, min_px: f64) -> Vec<f32> {
    const BAND: usize = 64;
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(BAND * w).enumerate().for_each(|(bi, rows)| {
        let y0 = bi * BAND;
        let n = rows.len() / w;
        let hh = n + 2;
        let k = view.px_per_dbu;
        let to_px = Xf { a: k, b: 0.0, c: 0.0, d: -k, tx: -view.rect.x0 * k, ty: view.rect.y1 * k - (y0 as f64 - 1.0) };
        let top = view.rect.y1 - (y0 as f64 - 1.0) / k;
        let v = View2 { rect: Rect::new(view.rect.x0, top - hh as f64 / k, view.rect.x1, top), px_per_dbu: k };
        let mut b = Band { sc, to_px, w, h: hh, acc: vec![0.0; (w + 2) * hh], mask, used: false };
        walk(sc, &v, mask, min_px, &mut b);
        if !b.used {
            return;
        }
        let stride = w + 2;
        for (y, row) in b.acc.chunks_exact_mut(stride).enumerate().skip(1).take(n) {
            let mut acc = 0.0;
            for (x, a) in row.iter().take(w).enumerate() {
                acc += *a;
                rows[(y - 1) * w + x] = if acc < 0.003 { 0.0 } else { acc.min(1.0) };
            }
        }
    });
    out
}

fn band(sc: &Scene, o: &Opts2d, view: &View2, y0: usize, n: usize, out: &mut [[u8; 3]]) {
    let w = o.width;
    // One extra row on each side so that outlines do not depend on the band split.
    let h = n + 2;
    let k = view.px_per_dbu;
    let to_px = Xf { a: k, b: 0.0, c: 0.0, d: -k, tx: -view.rect.x0 * k, ty: view.rect.y1 * k - (y0 as f64 - 1.0) };
    let top = view.rect.y1 - (y0 as f64 - 1.0) / k;
    let v = View2 { rect: Rect::new(view.rect.x0, top - h as f64 / k, view.rect.x1, top), px_per_dbu: k };
    let mut b = Band { sc, to_px, w, h, acc: vec![0.0; (w + 2) * h], mask: 0, used: false };
    for s in &sc.solids {
        // Alternative landings belong to the same drawn layer and share one pass.
        if s.lands_on.is_some() || s.part != crate::tech::Part::Body {
            continue;
        }
        let layer = &sc.tech.layers[s.layer];
        b.mask = sc.solids.iter().enumerate().filter(|(_, t)| t.layer == s.layer).fold(0, |m, (i, _)| m | 1 << i) & o.mask;
        if b.mask == 0 {
            continue;
        }
        b.used = false;
        let m = b.mask;
        walk(sc, &v, m, o.min_px, &mut b);
        if !b.used {
            continue;
        }
        let stride = w + 2;
        for row in b.acc.chunks_exact_mut(stride) {
            let mut s = 0.0;
            for a in row.iter_mut() {
                s += *a;
                *a = if s < 0.003 { 0.0 } else { s.min(1.0) };
            }
        }
        let c = sc.tech.rgb(s.layer);
        let fill = fill_alpha(layer.kind) * layer.opacity;
        let edge = (fill + 0.35).min(1.0) * layer.opacity;
        for y in 0..n {
            let r = (y + 1) * stride;
            for x in 0..w {
                let v = b.acc[r + x];
                if v == 0.0 {
                    continue;
                }
                let i = r + x;
                let inner = v > 0.5
                    && b.acc[i - stride] > 0.5
                    && b.acc[i + stride] > 0.5
                    && (x == 0 || b.acc[i - 1] > 0.5)
                    && (x + 1 == w || b.acc[i + 1] > 0.5);
                let p = &mut out[y * w + x];
                *p = mix(*p, c, v * if inner { fill } else { edge });
            }
        }
        b.acc.fill(0.0);
    }
}

impl Band<'_> {
    /// Adds the signed coverage of one edge to the accumulation buffer.
    fn edge(&mut self, p: (f64, f64), q: (f64, f64), weight: f32) {
        if p.1 == q.1 {
            return;
        }
        let (a, b, dir) = if p.1 < q.1 { (p, q, weight) } else { (q, p, -weight) };
        let (hf, wf) = (self.h as f64, self.w as f64);
        if b.1 <= 0.0 || a.1 >= hf {
            return;
        }
        let dxdy = (b.0 - a.0) / (b.1 - a.1);
        let (ys, ye) = (a.1.max(0.0), b.1.min(hf));
        let mut x = a.0 + (ys - a.1) * dxdy;
        let mut y = ys;
        let mut row = ys as usize;
        while y < ye && row < self.h {
            let yn = ((row + 1) as f64).min(ye);
            let dy = yn - y;
            let xn = x + dxdy * dy;
            let d = dir * dy as f32;
            let (l, r) = if x < xn { (x, xn) } else { (xn, x) };
            let (l, r) = (l.clamp(0.0, wf), r.clamp(0.0, wf));
            let line = &mut self.acc[row * (self.w + 2)..(row + 1) * (self.w + 2)];
            let (li, ri) = (l as usize, r.ceil() as usize);
            if ri <= li + 1 {
                let m = (0.5 * (l + r) - li as f64) as f32;
                line[li] += d * (1.0 - m);
                line[li + 1] += d * m;
            } else {
                // Coverage of a sloped edge spread over the pixels it crosses.
                let s = 1.0 / (r - l);
                let f = 1.0 - (l - li as f64);
                let a0 = 0.5 * s * f * f;
                let g = r - ri as f64 + 1.0;
                let am = 0.5 * s * g * g;
                line[li] += d * a0 as f32;
                if ri == li + 2 {
                    line[li + 1] += d * (1.0 - a0 - am) as f32;
                } else {
                    let a1 = s * (1.5 - (l - li as f64));
                    line[li + 1] += d * (a1 - a0) as f32;
                    for k in li + 2..ri - 1 {
                        line[k] += d * s as f32;
                    }
                    let a2 = a1 + (ri - li - 3) as f64 * s;
                    line[ri - 1] += d * (1.0 - a2 - am) as f32;
                }
                line[ri] += d * am as f32;
            }
            x = xn;
            y = yn;
            row += 1;
        }
        self.used = true;
    }
}

impl Sink for Band<'_> {
    fn chunk(&mut self, c: usize, i: usize, xf: &Xf, px: f64) {
        let sc = self.sc;
        let t = self.to_px.mul(xf);
        let (wf, hf) = (self.w as f64, self.h as f64);
        for p in &sc.cells[c].chunks[i].parts {
            if self.mask >> p.cov.solid & 1 == 0 {
                continue;
            }
            for k in p.start..p.end {
                let ring = sc.poly(c, k as usize);
                // Small chunks are on screen as a whole; large ones are culled per polygon.
                if px > 512.0 {
                    let b = t.rect(&Rect::of_points(ring));
                    if b.y1 <= 0.0 || b.y0 >= hf || b.x1 <= 0.0 || b.x0 >= wf {
                        continue;
                    }
                }
                // Positive weight for every orientation, so overlaps never cancel.
                let ccw = crate::geom::signed_area2(ring) * t.det() > 0.0;
                let sign = if ccw { -1.0 } else { 1.0 };
                let mut a = t.apply(ring[ring.len() - 1][0] as f64, ring[ring.len() - 1][1] as f64);
                for q in ring {
                    let b = t.apply(q[0] as f64, q[1] as f64);
                    self.edge(a, b, sign);
                    a = b;
                }
            }
        }
    }
    fn proxy(&mut self, _: u16, r: &Rect, cov: f32) {
        let b = self.to_px.rect(r);
        self.edge((b.x0, b.y0), (b.x0, b.y1), cov);
        self.edge((b.x1, b.y0), (b.x1, b.y1), -cov);
    }
}
