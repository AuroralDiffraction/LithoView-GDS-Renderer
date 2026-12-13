//! Vertical cross sections along any straight line.
//!
//! The line is intersected with the hierarchy directly. Overlaps are resolved in one
//! dimension: device regions follow from the masks along the line, and contacts stop on
//! the poly or capacitor plate they land on, even when those live in different cells.

use crate::devices::classify;
use crate::geom::{Rect, Xf};
use crate::image::{ink, length_label, mix, nice, svg, Image, Prim};
use crate::scene::Scene;
use crate::tech::{Kind, Part, Tech};
use crate::walk::{walk, Sink, View};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Slab {
    /// Generic layer id.
    pub layer: String,
    #[serde(skip)]
    pub solid: usize,
    /// Distance from the start of the cut, in micrometres.
    pub t0: f64,
    pub t1: f64,
    pub z0: f64,
    pub z1: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Section {
    /// End points in micrometres.
    pub from: [f64; 2],
    pub to: [f64; 2],
    pub length: f64,
    /// Bodies in painting order.
    pub slabs: Vec<Slab>,
}

struct Line<'a> {
    sc: &'a Scene,
    p: (f64, f64),
    d: (f64, f64),
    len: f64,
    px_per_dbu: f64,
    hits: Vec<Vec<(f64, f64)>>,
    cross: Vec<f64>,
    mask: u64,
}

impl Line<'_> {
    /// Parameter range of the line inside a rectangle.
    fn clip(&self, r: &Rect) -> Option<(f64, f64)> {
        let (mut a, mut b) = (0.0f64, self.len);
        for (p, d, lo, hi) in [(self.p.0, self.d.0, r.x0, r.x1), (self.p.1, self.d.1, r.y0, r.y1)] {
            if d.abs() < 1e-12 {
                if p < lo || p > hi {
                    return None;
                }
            } else {
                let (u, v) = ((lo - p) / d, (hi - p) / d);
                a = a.max(u.min(v));
                b = b.min(u.max(v));
            }
        }
        (a < b).then_some((a, b))
    }
}

struct Probe {
    p: (f64, f64),
    d: (f64, f64),
    len: f64,
    k: f64,
}
impl View for Probe {
    fn visible(&self, r: &Rect) -> bool {
        // Separating axis test between the segment and the rectangle.
        let (cx, cy) = r.center();
        let (hx, hy) = (r.w() * 0.5, r.h() * 0.5);
        let (mx, my) = (self.p.0 + self.d.0 * self.len * 0.5 - cx, self.p.1 + self.d.1 * self.len * 0.5 - cy);
        let h = self.len * 0.5;
        mx.abs() <= hx + h * self.d.0.abs()
            && my.abs() <= hy + h * self.d.1.abs()
            && (mx * self.d.1 - my * self.d.0).abs() <= hx * self.d.1.abs() + hy * self.d.0.abs() + 1e-6
    }
    fn px(&self, r: &Rect) -> f64 {
        r.w().max(r.h()) * self.k
    }
}

impl Sink for Line<'_> {
    fn chunk(&mut self, c: usize, i: usize, xf: &Xf, _: f64) {
        let sc = self.sc;
        for part in &sc.cells[c].chunks[i].parts {
            if self.mask >> part.cov.solid & 1 == 0 || self.clip(&xf.rect(&part.cov.bbox)).is_none() {
                continue;
            }
            for k in part.start..part.end {
                let ring = sc.poly(c, k as usize);
                self.cross.clear();
                let at = |q: &[i32; 2]| {
                    let (x, y) = xf.apply(q[0] as f64, q[1] as f64);
                    let (x, y) = (x - self.p.0, y - self.p.1);
                    (x * self.d.0 + y * self.d.1, y * self.d.0 - x * self.d.1)
                };
                let mut a = at(&ring[ring.len() - 1]);
                for q in ring {
                    let b = at(q);
                    if (a.1 > 0.0) != (b.1 > 0.0) {
                        self.cross.push(a.0 + (b.0 - a.0) * a.1 / (a.1 - b.1));
                    }
                    a = b;
                }
                self.cross.sort_by(f64::total_cmp);
                for w in self.cross.chunks_exact(2) {
                    let (s, e) = (w[0].max(0.0), w[1].min(self.len));
                    if e > s {
                        self.hits[part.cov.solid as usize].push((s, e));
                    }
                }
            }
        }
    }
    fn proxy(&mut self, solid: u16, r: &Rect, cov: f32) {
        if cov > 0.3 {
            if let Some(h) = self.clip(r) {
                self.hits[solid as usize].push(h);
            }
        }
    }
}

type Spans = Vec<(f64, f64)>;

fn union(mut v: Spans) -> Spans {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut o: Spans = Vec::with_capacity(v.len());
    for (a, b) in v {
        match o.last_mut() {
            Some(l) if a <= l.1 + 1e-6 => l.1 = l.1.max(b),
            _ => o.push((a, b)),
        }
    }
    o
}
/// Splits `a` into the parts inside and outside `b`. Both must be sorted unions.
fn divide(a: &Spans, b: &Spans) -> (Spans, Spans) {
    let (mut inside, mut outside) = (vec![], vec![]);
    let mut j = 0;
    for &(s, e) in a {
        while j < b.len() && b[j].1 <= s {
            j += 1;
        }
        let (mut x, mut k) = (s, j);
        while k < b.len() && b[k].0 < e {
            if b[k].0 > x {
                outside.push((x, b[k].0));
            }
            inside.push((x.max(b[k].0), e.min(b[k].1)));
            x = b[k].1;
            k += 1;
        }
        if x < e {
            outside.push((x, e));
        }
    }
    (inside, outside)
}

/// Cuts the scene from `p` to `q` (dbu). `px_per_dbu` enables level of detail;
/// `None` gives exact geometry.
///
/// Device regions are computed along the line from the masks themselves, so a section
/// does not depend on how the hierarchy was divided into cell variants.
pub fn cut(sc: &Scene, p: (f64, f64), q: (f64, f64), mask: u64, px_per_dbu: Option<f64>) -> Section {
    section(sc, p, q, mask, px_per_dbu, true)
}

/// Like [`cut`], but takes device regions from the derived polygons that the other views
/// draw. Both must agree, which the tests use as a check.
pub fn cut_polygons(sc: &Scene, p: (f64, f64), q: (f64, f64), mask: u64) -> Section {
    section(sc, p, q, mask, None, false)
}

fn section(sc: &Scene, p: (f64, f64), q: (f64, f64), mask: u64, px_per_dbu: Option<f64>, masks: bool) -> Section {
    let dbu = sc.dbu();
    let (dx, dy) = (q.0 - p.0, q.1 - p.1);
    let len = dx.hypot(dy);
    let mut out = Section {
        from: [p.0 * dbu, p.1 * dbu],
        to: [q.0 * dbu, q.1 * dbu],
        length: len * dbu,
        slabs: vec![],
    };
    if len <= 0.0 {
        return out;
    }
    let d = (dx / len, dy / len);
    // A sub-nanometre offset avoids running exactly along polygon edges.
    let p = (p.0 - d.1 * 0.0137, p.1 + d.0 * 0.0137);
    let k = px_per_dbu.unwrap_or(1.0);
    let kind = |i: usize| sc.tech.layers[sc.solids[i].layer].kind;
    let bits = |f: &dyn Fn(usize) -> bool| (0..sc.solids.len()).filter(|i| f(*i)).fold(0u64, |m, i| m | 1 << i);
    // Masks and landing surfaces are needed even if hidden.
    let helper = bits(&|i| matches!(kind(i), Kind::Active | Kind::Implant | Kind::Poly | Kind::Mim | Kind::Well));
    let derived = bits(&|i| kind(i).derived() || sc.solids[i].part != Part::Body);
    let seen = if masks { (mask | helper) & !derived } else { mask | helper };
    let mut line = Line { sc, p, d, len, px_per_dbu: k, hits: vec![vec![]; sc.solids.len()], cross: vec![], mask: seen };
    let probe = Probe { p, d, len, k: line.px_per_dbu };
    walk(sc, &probe, seen, if px_per_dbu.is_some() { 0.75 } else { 0.0 }, &mut line);
    let mut hits: Vec<Spans> = line.hits.into_iter().map(union).collect();
    let of = |hits: &[Spans], id: &str| -> Spans {
        let i = sc.tech.index(id).and_then(|l| sc.solids.iter().position(|s| s.layer == l));
        i.map_or(vec![], |i| hits[i].clone())
    };
    let nwell = of(&hits, "nwell");
    if let Some(i) = sc.solids.iter().position(|s| sc.tech.layers[s.layer].id == "pwell") {
        hits[i] = divide(&hits[i], &nwell).1;
    }
    if masks {
        let (active, poly) = (of(&hits, "active"), of(&hits, "poly"));
        let (n, p) = (of(&hits, "nimplant"), of(&hits, "pimplant"));
        let (gate, rest) = divide(&active, &poly);
        for (v, gate) in [(gate, true), (rest, false)] {
            let (inside, outside) = divide(&v, &nwell);
            for (v, well) in [(inside, true), (outside, false)] {
                let (nd, other) = divide(&v, &n);
                let (pd, bare) = divide(&other, &p);
                for (v, n, p) in [(nd, true, false), (pd, false, true), (bare, false, false)] {
                    for s in Tech::region_solids(&sc.solids, &sc.tech, classify(gate, well, n, p, sc.doping)) {
                        hits[s as usize].extend(&v);
                    }
                }
            }
        }
        for h in &mut hits {
            *h = union(std::mem::take(h));
        }
    }
    for i in 0..sc.solids.len() {
        let s = &sc.solids[i];
        if let Some(on) = s.lands_on {
            let base = sc.solids.iter().position(|t| t.layer == s.layer && t.lands_on.is_none()).unwrap();
            let target = sc.solids.iter().position(|t| t.layer == on).unwrap();
            let mut all = std::mem::take(&mut hits[i]);
            all.append(&mut hits[base]);
            (hits[i], hits[base]) = divide(&union(all), &hits[target]);
        }
    }
    for (i, h) in hits.iter().enumerate() {
        let s = &sc.solids[i];
        if mask >> i & 1 == 0 || s.z1 <= s.z0 {
            continue;
        }
        let layer = &sc.tech.layers[s.layer].id;
        out.slabs.extend(h.iter().map(|&(a, b)| Slab {
            layer: layer.clone(),
            solid: i,
            t0: a * dbu,
            t1: b * dbu,
            z0: s.z0,
            z1: s.z1,
        }));
    }
    out
}

#[derive(Clone, Debug)]
pub struct SectionOpts {
    pub width: usize,
    pub height: usize,
    pub background: [u8; 3],
    /// Vertical exaggeration. `None` fills the height.
    pub z_scale: Option<f64>,
    pub decorations: bool,
    /// Height range to show, usually [`Scene::z_range`].
    pub z: (f64, f64),
}

/// Colours of the silicon bulk and of the dielectric between layers.
pub const SILICON: [u8; 3] = [122, 128, 140];
pub const OXIDE: [u8; 3] = [196, 208, 222];
/// Trench isolation: a dark gray that differs from both.
pub const STI: [u8; 3] = [44, 45, 48];

impl Section {
    /// What lies at a distance along the cut and a height, in micrometres.
    pub fn name_at<'a>(&self, tech: &'a Tech, t: f64, z: f64) -> &'a str {
        match self.slabs.iter().rev().find(|b| t >= b.t0 && t <= b.t1 && z >= b.z0 && z <= b.z1) {
            Some(b) => tech.find(&b.layer).map_or("", |l| &tech.layers[l].name),
            None if z < -tech.sti() => "Silicon substrate",
            None if z < 0.0 => "Trench isolation (STI)",
            None => "Dielectric",
        }
    }
}

/// Lays the section out as drawing primitives.
pub fn layout(sc: &Scene, s: &Section, o: &SectionOpts) -> (Vec<Prim>, f64) {
    let (lo, hi) = (o.z.0, o.z.1 + (o.z.1 - o.z.0) * 0.04);
    let m = if o.decorations { (64.0, 24.0, 118.0, 44.0) } else { (0.0, 0.0, 0.0, 0.0) };
    let (w, h) = (o.width as f64 - m.0 - m.2, o.height as f64 - m.1 - m.3);
    let kx = w / s.length.max(1e-9);
    let kz = (h / (hi - lo)).min(o.z_scale.map_or(f64::INFINITY, |z| z * kx));
    let y0 = m.1 + (h + (hi - lo) * kz) / 2.0;
    let x = |t: f64| m.0 + t * kx;
    let y = |z: f64| y0 - (z - lo) * kz;
    let mut v = Vec::new();
    let mut rect = |t0: f64, t1: f64, z0: f64, z1: f64, fill, alpha, title: String| {
        v.push(Prim::Rect { x: x(t0), y: y(z1), w: (t1 - t0) * kx, h: (z1 - z0) * kz, fill, alpha, title })
    };
    let oxide = mix(o.background, OXIDE, 0.28);
    let silicon = mix(o.background, SILICON, 0.75);
    let sti = -sc.tech.sti();
    rect(0.0, s.length, lo, sti, silicon, 1.0, "silicon substrate".into());
    rect(0.0, s.length, sti, hi, oxide, 1.0, "dielectric".into());
    rect(0.0, s.length, sti, 0.0, STI, 1.0, "trench isolation (STI)".into());
    for b in &s.slabs {
        let l = &sc.tech.layers[sc.solids[b.solid].layer];
        let t = format!("{}: {:.3} to {:.3} um, z {:.3} to {:.3} um", l.name, b.t0, b.t1, b.z0, b.z1);
        rect(b.t0, b.t1, b.z0, b.z1, sc.tech.rgb(sc.solids[b.solid].layer), l.opacity, t);
    }
    if o.decorations {
        let c = ink(o.background);
        let mut text = |x: f64, y: f64, s: String, size| v.push(Prim::Text { x, y, s, color: c, size });
        // z axis
        let step = nice((hi - lo) / 6.0) * 1.0;
        let mut z = (lo / step).ceil() * step;
        while z <= hi {
            text(6.0, y(z) + 4.0, format!("{:.2}", z + 0.0), 8.0);
            z += step;
        }
        text(6.0, 14.0, "z (µm)".into(), 8.0);
        let f = |p: [f64; 2]| format!("({:.3}, {:.3})", p[0], p[1]);
        text(m.0, o.height as f64 - 8.0, format!("{} to {} µm, vertical x{:.2}", f(s.from), f(s.to), kz / kx), 8.0);
        // Labels on the right, spread out so that they do not overlap.
        let mut tags: Vec<(f64, usize)> = Vec::new();
        for b in &s.slabs {
            let l = sc.solids[b.solid].layer;
            if !tags.iter().any(|t| t.1 == l) {
                tags.push((y((b.z0 + b.z1) / 2.0), l));
            }
        }
        tags.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut last = f64::INFINITY;
        for (ty, l) in tags {
            let ty = ty.min(last - 12.0);
            last = ty;
            let x = m.0 + w + 8.0;
            v.push(Prim::Rect { x, y: ty - 4.0, w: 8.0, h: 8.0, fill: sc.tech.rgb(l), alpha: 1.0, title: String::new() });
            v.push(Prim::Text { x: x + 13.0, y: ty + 4.0, s: sc.tech.layers[l].id.clone(), color: c, size: 8.0 });
        }
        let um = nice(s.length * 0.2);
        let (bx, by) = (m.0 + w - um * kx, y0 + 12.0);
        v.push(Prim::Rect { x: bx, y: by, w: um * kx, h: 3.0, fill: c, alpha: 1.0, title: String::new() });
        v.push(Prim::Text { x: bx, y: by + 16.0, s: length_label(um), color: c, size: 8.0 });
    }
    (v, kz / kx)
}

pub fn render(sc: &Scene, s: &Section, o: &SectionOpts) -> Image {
    let mut img = Image::new(o.width, o.height, o.background);
    img.draw(&layout(sc, s, o).0);
    img
}

pub fn render_svg(sc: &Scene, s: &Section, o: &SectionOpts) -> String {
    svg(o.width, o.height, o.background, &layout(sc, s, o).0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spans() {
        let a = union(vec![(5.0, 8.0), (0.0, 3.0), (2.0, 4.0)]);
        assert_eq!(a, [(0.0, 4.0), (5.0, 8.0)]);
        let (i, o) = divide(&a, &vec![(1.0, 2.0), (3.0, 6.0)]);
        assert_eq!(i, [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]);
        assert_eq!(o, [(0.0, 1.0), (2.0, 3.0), (6.0, 8.0)]);
    }
}
