//! Vertical cross sections along any straight line.
//!
//! The line is intersected with the hierarchy directly. Overlaps are resolved in one
//! dimension: device regions follow from the masks along the line, and contacts stop on
//! the poly or capacitor plate they land on, even when those live in different cells.

use crate::devices::classify;
use crate::geom::{signed_area2, Rect, Xf};
use crate::image::{ink, length_label, mix, nice, svg, Image, Prim};
use crate::mesh::{collapse_limit, corner_insets, offset_ring};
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
    /// Bottom edge, distance from the start of the cut, in micrometres.
    pub t0: f64,
    pub t1: f64,
    /// Top edge. Equals `t0`/`t1` when the wall is vertical.
    pub t0_top: f64,
    pub t1_top: f64,
    pub z0: f64,
    pub z1: f64,
}

impl Slab {
    /// Whether `(t, z)`, in micrometres, lies inside this trapezoid.
    pub fn contains(&self, t: f64, z: f64) -> bool {
        if z < self.z0 || z > self.z1 {
            return false;
        }
        let span = (self.z1 - self.z0).max(1e-15);
        let u = ((z - self.z0) / span).clamp(0.0, 1.0);
        let (a, b) = (self.t0 + (self.t0_top - self.t0) * u, self.t1 + (self.t1_top - self.t1) * u);
        t >= a.min(b) - 1e-9 && t <= a.max(b) + 1e-9
    }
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
    /// Inset footprint of sloped bodies, in the same parameter as `hits`.
    tops: Vec<Vec<(f64, f64)>>,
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
        mx.abs() <= hx + h * self.d.0.abs() && my.abs() <= hy + h * self.d.1.abs() && (mx * self.d.1 - my * self.d.0).abs() <= hx * self.d.1.abs() + hy * self.d.0.abs() + 1e-6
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
            let solid = &sc.solids[part.cov.solid as usize];
            let sloped = solid.run_um().abs() > 1e-9 && solid.z1 > solid.slope_from + 1e-12;
            for k in part.start..part.end {
                let mut ring = sc.poly(c, k as usize).to_vec();
                if signed_area2(&ring) < 0.0 {
                    ring.reverse();
                }
                let world: Vec<[f64; 2]> = ring
                    .iter()
                    .map(|q| {
                        let (x, y) = xf.apply(q[0] as f64, q[1] as f64);
                        [x, y]
                    })
                    .collect();
                for (s, e) in crossings(&world, self.p, self.d, self.len) {
                    self.hits[part.cov.solid as usize].push((s, e));
                }
                if sloped {
                    let insets = corner_insets(&ring);
                    let limit = collapse_limit(&ring, &insets) as f64;
                    let run = solid.run_dbu(sc.dbu());
                    let run = if run > 0.0 { run.min(limit) } else { run };
                    let off = offset_ring(&ring, &insets, run);
                    let world: Vec<[f64; 2]> = off
                        .iter()
                        .map(|q| {
                            let (x, y) = xf.apply(q[0], q[1]);
                            [x, y]
                        })
                        .collect();
                    for (s, e) in crossings(&world, self.p, self.d, self.len) {
                        self.tops[part.cov.solid as usize].push((s, e));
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
    let nsolids = sc.solids.len();
    let mut line = Line {
        sc,
        p,
        d,
        len,
        px_per_dbu: k,
        hits: vec![vec![]; nsolids],
        tops: vec![vec![]; nsolids],
        mask: seen,
    };
    let probe = Probe { p, d, len, k: line.px_per_dbu };
    walk(sc, &probe, seen, if px_per_dbu.is_some() { 0.75 } else { 0.0 }, &mut line);
    let sloped: Vec<bool> = sc.solids.iter().map(|s| s.run_um().abs() > 1e-9 && s.z1 > s.slope_from + 1e-12).collect();
    let tops: Vec<Spans> = line.tops.into_iter().map(union).collect();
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
        let layer = sc.tech.layers[s.layer].id.clone();
        let rect = |a: f64, b: f64, z0: f64, z1: f64| Slab {
            layer: layer.clone(),
            solid: i,
            t0: a * dbu,
            t1: b * dbu,
            t0_top: a * dbu,
            t1_top: b * dbu,
            z0,
            z1,
        };
        if !sloped[i] {
            out.slabs.extend(h.iter().map(|&(a, b)| rect(a, b, s.z0, s.z1)));
            continue;
        }
        let foot = s.slope_from > s.z0 + 1e-9;
        if foot {
            out.slabs.extend(h.iter().map(|&(a, b)| rect(a, b, s.z0, s.slope_from)));
        }
        let z0 = if foot { s.slope_from } else { s.z0 };
        out.slabs.extend(pair_spans(h, &tops[i]).into_iter().map(|(a, b, c, d)| Slab {
            layer: layer.clone(),
            solid: i,
            t0: a * dbu,
            t1: b * dbu,
            t0_top: c * dbu,
            t1_top: d * dbu,
            z0,
            z1: s.z1,
        }));
    }
    out
}

/// Parameter intervals where a polyline crosses the cut. Points are in the same units as `p`.
fn crossings(pts: &[[f64; 2]], p: (f64, f64), d: (f64, f64), len: f64) -> Vec<(f64, f64)> {
    let n = pts.len();
    if n < 3 {
        return vec![];
    }
    let at = |q: [f64; 2]| {
        let (x, y) = (q[0] - p.0, q[1] - p.1);
        (x * d.0 + y * d.1, y * d.0 - x * d.1)
    };
    let mut cross = Vec::new();
    let mut a = at(pts[n - 1]);
    for q in pts {
        let b = at(*q);
        if (a.1 > 0.0) != (b.1 > 0.0) && (a.1 - b.1).abs() > 1e-15 {
            cross.push(a.0 + (b.0 - a.0) * a.1 / (a.1 - b.1));
        }
        a = b;
    }
    cross.sort_by(f64::total_cmp);
    let mut spans = Vec::new();
    for w in cross.chunks_exact(2) {
        let (s, e) = (w[0].max(0.0), w[1].min(len));
        if e > s {
            spans.push((s, e));
        }
    }
    spans
}

/// Pairs each bottom interval with the top intervals that overlap it.
/// An empty top collapses that interval to a point.
fn pair_spans(bottom: &[(f64, f64)], top: &[(f64, f64)]) -> Vec<(f64, f64, f64, f64)> {
    let mut out = Vec::new();
    for &(a, b) in bottom {
        let mut any = false;
        for &(c, d) in top {
            if d > a && c < b {
                any = true;
                out.push((a, b, c, d));
            }
        }
        if !any {
            let m = (a + b) * 0.5;
            out.push((a, b, m, m));
        }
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
        match self.slabs.iter().rev().find(|b| b.contains(t, z)) {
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
    let mut push_rect = |t0: f64, t1: f64, z0: f64, z1: f64, fill, alpha, title: String| {
        v.push(Prim::Rect {
            x: x(t0),
            y: y(z1),
            w: (t1 - t0) * kx,
            h: (z1 - z0) * kz,
            fill,
            alpha,
            title,
        })
    };
    let oxide = mix(o.background, OXIDE, 0.28);
    let silicon = mix(o.background, SILICON, 0.75);
    let sti = -sc.tech.sti();
    push_rect(0.0, s.length, lo, sti, silicon, 1.0, "silicon substrate".into());
    push_rect(0.0, s.length, sti, hi, oxide, 1.0, "dielectric".into());
    push_rect(0.0, s.length, sti, 0.0, STI, 1.0, "trench isolation (STI)".into());
    for b in &s.slabs {
        let l = &sc.tech.layers[sc.solids[b.solid].layer];
        let t = format!("{}: {:.3} to {:.3} um (top {:.3} to {:.3}), z {:.3} to {:.3} um", l.name, b.t0, b.t1, b.t0_top, b.t1_top, b.z0, b.z1);
        v.push(Prim::Trap {
            x0: x(b.t0),
            x1: x(b.t1),
            y0: y(b.z0),
            x2: x(b.t1_top),
            x3: x(b.t0_top),
            y1: y(b.z1),
            fill: sc.rgb3(sc.solids[b.solid].layer),
            alpha: if sc.connector(sc.solids[b.solid].layer) { crate::scene::CONNECTOR_ALPHA } else { l.opacity },
            title: t,
        });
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
            v.push(Prim::Rect {
                x,
                y: ty - 4.0,
                w: 8.0,
                h: 8.0,
                fill: sc.tech.rgb(l),
                alpha: 1.0,
                title: String::new(),
            });
            v.push(Prim::Text {
                x: x + 13.0,
                y: ty + 4.0,
                s: sc.tech.layers[l].id.clone(),
                color: c,
                size: 8.0,
            });
        }
        let um = nice(s.length * 0.2);
        let (bx, by) = (m.0 + w - um * kx, y0 + 12.0);
        v.push(Prim::Rect {
            x: bx,
            y: by,
            w: um * kx,
            h: 3.0,
            fill: c,
            alpha: 1.0,
            title: String::new(),
        });
        v.push(Prim::Text {
            x: bx,
            y: by + 16.0,
            s: length_label(um),
            color: c,
            size: 8.0,
        });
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

    use crate::gds::{Cell, Library};
    use crate::mesh::{chunk_mesh, ROLE_TOP};
    use crate::scene::Scene;
    use crate::tech::{Kind, Layer, Tech};

    /// Generic SOI numbers from the gdsfactory layer-stack tutorial:
    /// https://gdsfactory.github.io/gdsfactory/notebooks/03_layer_stack/
    /// a 220 nm film leaves a 90 nm slab after a 130 nm deep etch.
    const FILM_UM: f64 = 0.22;
    const SLAB_UM: f64 = 0.09;
    const ETCH_UM: f64 = 0.13;

    fn layer(id: &str, thickness: f64, gds: &str, angle: f64, etch: Option<f64>) -> Layer {
        Layer {
            id: id.into(),
            name: id.into(),
            kind: Kind::Metal,
            thickness,
            color: "#39bfff".into(),
            gds: vec![gds.into()],
            visible: true,
            opacity: 1.0,
            glass: None,
            sidewall_deg: angle,
            etch_depth_um: etch,
            formula: None,
            place: None,
        }
    }

    fn scene(layers: Vec<Layer>, rects: &[((u16, u16), i32, i32, i32, i32)]) -> Scene {
        let mut cell = Cell { name: "TOP".into(), ..Default::default() };
        for &(key, x0, y0, x1, y1) in rects {
            cell.add_rect(key, x0, y0, x1, y1);
        }
        let lib = Library::from_cells("L", vec![cell]).unwrap();
        let mut tech = Tech {
            name: "rib".into(),
            description: String::new(),
            gate_oxide: 0.0,
            mim_dielectric: 0.04,
            substrate: 1.0,
            die_thickness: crate::tech::die(),
            die_to_scale: false,
            bare_active: None,
            translucent: false,
            layers,
        };
        tech.complete();
        tech.validate().unwrap();
        Scene::build(&lib, tech, 0)
    }

    fn cut_layer(sc: &Scene, p: (f64, f64), q: (f64, f64), id: &str) -> Vec<Slab> {
        cut(sc, p, q, sc.visible_mask(false), None).slabs.into_iter().filter(|b| b.layer == id).collect()
    }

    #[test]
    fn vertical_cut_stays_a_rectangle() {
        let sc = scene(vec![layer("met1", 0.36, "1/0", 0.0, None)], &[((1, 0), 0, 0, 1000, 2000)]);
        let v = cut_layer(&sc, (0.0, 1000.0), (1000.0, 1000.0), "met1");
        let b = &v[0];
        assert!((b.t0_top - b.t0).abs() < 1e-6 && (b.t1_top - b.t1).abs() < 1e-6, "{b:?}");
        assert!((b.z1 - b.z0 - 0.36).abs() < 1e-9);
    }

    #[test]
    fn sidewall_insets_the_top() {
        // 1 µm drawn width, 130 nm step, 10° from vertical.
        let sc = scene(vec![layer("met1", ETCH_UM, "1/0", 10.0, None)], &[((1, 0), 0, 0, 1000, 2000)]);
        let v = cut_layer(&sc, (0.0, 1000.0), (1000.0, 1000.0), "met1");
        let b = &v[0];
        let run = ETCH_UM * 10.0_f64.to_radians().tan();
        assert!((b.t1 - b.t0 - 1.0).abs() < 1e-4, "bottom {}", b.t1 - b.t0);
        assert!((b.t1_top - b.t0_top - (1.0 - 2.0 * run)).abs() < 1e-4, "top {}", b.t1_top - b.t0_top);
        assert!((b.z1 - b.z0 - ETCH_UM).abs() < 1e-9);
    }

    #[test]
    fn partial_etch_keeps_a_vertical_foot() {
        let sc = scene(vec![layer("met1", FILM_UM, "1/0", 10.0, Some(ETCH_UM))], &[((1, 0), 0, 0, 1000, 2000)]);
        let v = cut_layer(&sc, (0.0, 1000.0), (1000.0, 1000.0), "met1");
        assert_eq!(v.len(), 2, "{v:?}");
        let foot = v.iter().find(|b| (b.z1 - b.z0 - SLAB_UM).abs() < 1e-6).unwrap();
        let step = v.iter().find(|b| (b.z1 - b.z0 - ETCH_UM).abs() < 1e-6).unwrap();
        assert!((foot.t0_top - foot.t0).abs() < 1e-6 && (foot.t1_top - foot.t1).abs() < 1e-6);
        let run = ETCH_UM * 10.0_f64.to_radians().tan();
        assert!((step.t1_top - step.t0_top - (1.0 - 2.0 * run)).abs() < 1e-4, "{step:?}");
        assert!((step.z0 - foot.z1).abs() < 1e-9);
    }

    #[test]
    fn rib_shoulders_are_a_second_layer() {
        // 2 µm slab of the remaining 90 nm, 0.45 µm rib of the 130 nm etch, 10°.
        let sc = scene(
            vec![layer("met1", SLAB_UM, "1/0", 0.0, None), layer("met2", ETCH_UM, "2/0", 10.0, None)],
            &[((1, 0), 0, 0, 2000, 1000), ((2, 0), 775, 0, 1225, 1000)],
        );
        let slab_v = cut_layer(&sc, (0.0, 500.0), (2000.0, 500.0), "met1");
        let rib_v = cut_layer(&sc, (0.0, 500.0), (2000.0, 500.0), "met2");
        let slab = &slab_v[0];
        let rib = &rib_v[0];
        assert!((slab.t1 - slab.t0 - 2.0).abs() < 1e-3, "{slab:?}");
        assert!((slab.z1 - slab.z0 - SLAB_UM).abs() < 1e-9);
        assert!(slab.t0 < rib.t0 && slab.t1 > rib.t1, "shoulders {slab:?} {rib:?}");
        assert!((rib.z0 - slab.z1).abs() < 1e-9);
        let run = ETCH_UM * 10.0_f64.to_radians().tan();
        assert!((rib.t1 - rib.t0 - 0.45).abs() < 1e-3, "{rib:?}");
        assert!((rib.t1_top - rib.t0_top - (0.45 - 2.0 * run)).abs() < 1e-3, "{rib:?}");
    }

    #[test]
    fn oblique_cut_matches_the_offset_ring() {
        let sc = scene(vec![layer("met1", ETCH_UM, "1/0", 10.0, None)], &[((1, 0), 0, 0, 1000, 4000)]);
        let rise = (1000.0 * 30.0_f64.to_radians().tan()).round() as i32;
        let v = cut_layer(&sc, (0.0, 1000.0), (1000.0, 1000.0 + rise as f64), "met1");
        let b = &v[0];
        let run = ETCH_UM * 10.0_f64.to_radians().tan();
        let gap = b.t0_top - b.t0;
        assert!(gap > run * 1.1, "oblique gap {gap} should exceed the perpendicular inset {run}");
        let expect = run / 30.0_f64.to_radians().cos();
        assert!((gap - expect).abs() < 1e-3, "gap {gap} expect {expect}");
    }

    #[test]
    fn over_inset_collapses_without_inverted_triangles() {
        // 40 nm wide and 1 µm tall at 10°: the top would cross itself if the run were not clamped.
        let sc = scene(vec![layer("met1", 1.0, "1/0", 10.0, None)], &[((1, 0), 0, 0, 40, 2000)]);
        let v = cut_layer(&sc, (0.0, 1000.0), (40.0, 1000.0), "met1");
        let b = &v[0];
        assert!(b.t1_top - b.t0_top < 0.002, "top width {}", b.t1_top - b.t0_top);
        let mesh = chunk_mesh(&sc, sc.top, 0);
        let run = sc.solids.iter().find(|s| sc.tech.layers[s.layer].id == "met1").unwrap().run_dbu(sc.dbu());
        let part = &mesh.parts[0];
        for tri in mesh.idx[part.caps.start as usize..part.caps.end as usize].chunks_exact(3) {
            let p = |i: u32| {
                let v = &mesh.verts[i as usize];
                let applied = run.min(v.limit as f64);
                [v.x as f64 + v.ix as f64 * applied, v.y as f64 + v.iy as f64 * applied]
            };
            let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            assert!(area >= -1e-3, "inverted top triangle {area}");
            assert_eq!(mesh.verts[tri[0] as usize].role, ROLE_TOP);
        }
    }

    #[test]
    fn angle_and_thickness_do_not_change_the_mesh() {
        let mut sc = scene(vec![layer("met1", ETCH_UM, "1/0", 10.0, Some(ETCH_UM))], &[((1, 0), 0, 0, 1000, 2000)]);
        let before = chunk_mesh(&sc, sc.top, 0);
        let snap = |m: &crate::mesh::Mesh| m.verts.iter().map(|v| (v.x.to_bits(), v.y.to_bits(), v.ix.to_bits(), v.iy.to_bits(), v.role, v.limit.to_bits())).collect::<Vec<_>>();
        let verts = snap(&before);
        let idx = before.idx.clone();
        sc.tech.layers[0].sidewall_deg = 25.0;
        sc.tech.layers[0].thickness = 0.4;
        sc.tech.layers[0].etch_depth_um = Some(0.1);
        sc.restack();
        let after = chunk_mesh(&sc, sc.top, 0);
        assert_eq!(snap(&after), verts);
        assert_eq!(after.idx, idx);
        let s = sc.solids.iter().find(|s| sc.tech.layers[s.layer].id == "met1").unwrap();
        assert!((s.sidewall_deg - 25.0).abs() < 1e-9);
        assert!((s.slope_from - (s.z1 - 0.1)).abs() < 1e-9);
    }

    #[test]
    fn steep_sidewall_is_rejected() {
        let mut tech = Tech {
            name: "bad".into(),
            description: String::new(),
            gate_oxide: 0.0,
            mim_dielectric: 0.04,
            substrate: 1.0,
            die_thickness: crate::tech::die(),
            die_to_scale: false,
            bare_active: None,
            translucent: false,
            layers: vec![layer("met1", 0.2, "1/0", 80.0, None)],
        };
        tech.complete();
        assert!(tech.validate().is_err());
    }
}
