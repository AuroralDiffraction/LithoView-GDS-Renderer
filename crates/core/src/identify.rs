//! Guesses what each GDS layer is from its shapes alone.
//!
//! The size of a shape says little by itself: a wire, a gate and a strip of silicon can look
//! the same. What gives a layer away is what it overlaps. So points are sampled inside the
//! shapes of every layer, wherever they are placed, and each is asked which other layers
//! cover it. Then:
//!
//! 1. Small identical squares are *cuts*: contacts and vias.
//! 2. The contact is the cut whose squares lie partly on one layer and partly on another,
//!    never on both, while these two cross each other elsewhere: active and poly.
//! 3. What covers every contact is the first metal. The cut that lies in it, too, is the first
//!    via, and what else covers that is the second metal, and so on, however many there are.
//! 4. Two layers that share the active silicon between them are the implants. The well holds
//!    all gates of one implant type.
//!
//! Points are looked up through the hierarchy, so the cost does not grow with the number of
//! placements.

use crate::custom::{array_hits, computed};
use crate::devices::extents;
use crate::gds::{LayerKey, Library};
use crate::geom::{point_in_poly, signed_area2, Pt, Rect, Xf};
use crate::region::Bvh;
use crate::tech::{Kind, Tech};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sure {
    Low,
    Medium,
    High,
}

/// One possible meaning of a layer.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Pick {
    /// Generic layer id; `None` leaves the layer out of the stack.
    pub id: Option<String>,
    pub sure: Sure,
    pub why: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Guess {
    #[serde(skip)]
    pub key: LayerKey,
    /// The shapes in words.
    pub look: String,
    /// Usual width of its shapes, um.
    #[serde(skip)]
    pub width: f64,
    /// Best guess first.
    pub picks: Vec<Pick>,
    /// Points inside its shapes (dbu, top cell), where most other layers are present first.
    #[serde(skip)]
    pub places: Vec<(f64, f64)>,
}
impl Guess {
    pub fn best(&self) -> &Pick {
        &self.picks[0]
    }
}

/// Points sampled per layer.
const POINTS: usize = 500;
/// Layers beyond this many (the ones with the fewest shapes) are left alone.
const MAX_LAYERS: usize = 128;

type Bits = u128;

/// What the shapes of one layer look like, weighted by how often they are placed.
struct Look {
    key: LayerKey,
    count: f64,
    /// Sum of the shapes' areas, dbu².
    area: f64,
    /// Side of the usual square, um, and its share of the shapes and of their area.
    square: (f64, f64),
    /// Narrow, usual and wide widths (um): 10 %, 50 % and 90 % of the shapes are below.
    width: [f64; 3],
    aspect: f64,
}

struct Node {
    polys: Bvh,
    at: Vec<(u32, u32)>,
    refs: Bvh,
}

struct Probe<'a> {
    lib: &'a Library,
    index: HashMap<LayerKey, usize>,
    ext: Vec<Rect>,
    nodes: Vec<OnceLock<Node>>,
}

impl Probe<'_> {
    fn node(&self, c: usize) -> &Node {
        self.nodes[c].get_or_init(|| {
            let cell = &self.lib.cells[c];
            let (mut at, mut boxes) = (vec![], vec![]);
            for (si, s) in cell.sets.iter().enumerate().filter(|(_, s)| self.index.contains_key(&s.key)) {
                for i in 0..s.len() {
                    boxes.push((Rect::of_points(s.poly(i)), at.len() as u32));
                    at.push((si as u32, i as u32));
                }
            }
            let refs = cell.refs.iter().enumerate().map(|(k, r)| {
                let b = &self.ext[r.cell as usize];
                let b = if b.is_empty() { *b } else { crate::scene::array_rect(&r.xf.rect(b), r.col, r.row, (0, r.cols), (0, r.rows)) };
                (b, k as u32)
            });
            Node { polys: Bvh::new(boxes), at, refs: Bvh::new(refs) }
        })
    }
    /// Layers with a shape over a point.
    fn over(&self, c: usize, x: f64, y: f64, out: &mut Bits) {
        let n = self.node(c);
        let cell = &self.lib.cells[c];
        let q = Rect { x0: x, y0: y, x1: x, y1: y };
        n.polys.query(&q, |k, _| {
            let (s, i) = n.at[k as usize];
            let set = &cell.sets[s as usize];
            let bit = 1 << self.index[&set.key];
            if *out & bit == 0 && point_in_poly(set.poly(i as usize), x, y) {
                *out |= bit;
            }
        });
        n.refs.query(&q, |k, _| {
            let r = &cell.refs[k as usize];
            array_hits(r, &self.ext[r.cell as usize], x, y, &mut |xf| {
                let (u, v) = xf.inv().apply(x, y);
                self.over(r.cell as usize, u, v, out);
            });
        });
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / 2f64.powi(31)
    }
}

/// First entry of a rising list that exceeds `v`.
fn slot(cum: &[f64], v: f64) -> usize {
    cum.partition_point(|&c| c <= v).min(cum.len() - 1)
}

/// Random points in the shapes of one layer below `top`, evenly spread over their area.
fn sample(lib: &Library, top: usize, key: LayerKey) -> Vec<(f64, f64)> {
    let n = lib.cells.len();
    let (mut own, mut sub) = (vec![0.0; n], vec![0.0; n]);
    let area = |p: &[Pt]| signed_area2(p).abs() * 0.5;
    for &c in &lib.order {
        own[c] = lib.cells[c].sets.iter().filter(|s| s.key == key).map(|s| (0..s.len()).map(|i| area(s.poly(i))).sum::<f64>()).sum();
        sub[c] = own[c] + lib.cells[c].refs.iter().map(|r| sub[r.cell as usize] * r.xf.det().abs() * r.cols as f64 * r.rows as f64).sum::<f64>();
    }
    if sub[top] <= 0.0 {
        return vec![];
    }
    let mut rng = Rng(key.0 as u64 * 65536 + key.1 as u64 + 1);
    let mut refs: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut polys: HashMap<usize, Vec<f64>> = HashMap::new();
    let run = |mut v: Vec<f64>| {
        let mut s = 0.0;
        v.iter_mut().for_each(|x| {
            s += *x;
            *x = s;
        });
        v
    };
    let mut out = Vec::with_capacity(POINTS);
    for _ in 0..POINTS {
        let (mut c, mut xf) = (top, Xf::ID);
        loop {
            let v = rng.next() * sub[c];
            if v < own[c] || lib.cells[c].refs.is_empty() {
                break;
            }
            let cum = refs.entry(c).or_insert_with(|| run(lib.cells[c].refs.iter().map(|r| sub[r.cell as usize] * r.xf.det().abs() * r.cols as f64 * r.rows as f64).collect()));
            let r = &lib.cells[c].refs[slot(cum, v - own[c])];
            let (i, j) = ((rng.next() * r.cols as f64).floor(), (rng.next() * r.rows as f64).floor());
            xf = xf.mul(&r.xf.shifted(r.col[0] * i + r.row[0] * j, r.col[1] * i + r.row[1] * j));
            c = r.cell as usize;
        }
        let Some(set) = lib.cells[c].sets.iter().find(|s| s.key == key) else { continue };
        let cum = polys.entry(c).or_insert_with(|| run((0..set.len()).map(|i| area(set.poly(i))).collect()));
        let p = set.poly(slot(cum, rng.next() * cum.last().unwrap()));
        let b = Rect::of_points(p);
        // Thin shapes in a wide box are hard to hit; a point just inside an edge will do.
        let hit = (0..40).map(|_| (b.x0 + b.w() * rng.next(), b.y0 + b.h() * rng.next())).find(|q| point_in_poly(p, q.0, q.1)).or_else(|| {
            (0..p.len()).find_map(|i| {
                let (a, b) = (p[i].map(|v| v as f64), p[(i + 1) % p.len()].map(|v| v as f64));
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l = dx.hypot(dy).max(1.0);
                [1.0, -1.0].iter().map(|s| ((a[0] + b[0]) * 0.5 - dy / l * s * 2.0, (a[1] + b[1]) * 0.5 + dx / l * s * 2.0)).find(|q| point_in_poly(p, q.0, q.1))
            })
        });
        if let Some(q) = hit {
            // Slightly off the grid, so that a point never lies on an edge.
            let (x, y) = xf.apply(q.0, q.1);
            out.push((x + 0.0137, y + 0.0071));
        }
    }
    out
}

fn looks(lib: &Library, top: usize, keys: &[LayerKey]) -> Vec<Look> {
    let mut mult = vec![0.0; lib.cells.len()];
    mult[top] = 1.0;
    for &c in lib.order.iter().rev() {
        if mult[c] > 0.0 {
            for r in &lib.cells[c].refs {
                mult[r.cell as usize] += mult[c] * r.cols as f64 * r.rows as f64;
            }
        }
    }
    let u = lib.dbu_um;
    keys.par_iter()
        .map(|&key| {
            let (mut sizes, mut widths): (HashMap<(i64, i64), f64>, Vec<(f64, f64, f64)>) = Default::default();
            let (mut count, mut total) = (0.0, 0.0);
            for (c, m) in mult.iter().enumerate().filter(|m| *m.1 > 0.0) {
                for s in lib.cells[c].sets.iter().filter(|s| s.key == key) {
                    for i in 0..s.len() {
                        let p = s.poly(i);
                        let b = Rect::of_points(p);
                        let (a, box_a) = (signed_area2(p).abs() * 0.5, b.area());
                        count += m;
                        total += m * a;
                        if a > 0.97 * box_a || (p.len() >= 8 && a > 0.75 * box_a) {
                            let k = (b.w().min(b.h()) as i64, b.w().max(b.h()) as i64);
                            if sizes.len() < 4096 || sizes.contains_key(&k) {
                                *sizes.entry(k).or_default() += m;
                            }
                        }
                        // The strip with the same area and outline: exact for rectangles, and the
                        // line width for anything made of lines.
                        let half = (0..p.len()).map(|i| (p[i], p[(i + 1) % p.len()])).map(|(a, b)| (b[0] as f64 - a[0] as f64).hypot(b[1] as f64 - a[1] as f64)).sum::<f64>() * 0.5;
                        let d = half * half - 4.0 * a;
                        let w = if d > 0.0 { (half - d.sqrt()) * 0.5 } else { a.sqrt() };
                        widths.push((w * u, (half - w) / w.max(1e-9), *m));
                    }
                }
            }
            // Contacts shared by two mirrored cells can be drawn as halves in each.
            let mode = sizes.iter().filter(|(k, _)| k.1 as f64 <= k.0 as f64 * 2.1).max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)));
            // Corner cuts of a grid can round by a unit or two, so near sizes count together.
            let square = mode.map_or((0.0, 0.0), |(k, _)| {
                let side = k.1 as f64;
                let like = |q: &(i64, i64)| (q.1 as f64 - side).abs() <= (side * 0.06).max(2.0) && q.0 as f64 >= side * 0.45;
                let (n, area) = sizes.iter().filter(|(q, _)| like(q)).fold((0.0, 0.0), |s, (q, m)| (s.0 + m, s.1 + m * q.0 as f64 * q.1 as f64));
                (side * u, (n / count).min(area / total.max(1.0)))
            });
            let mut at = |f: f64, by: fn(&(f64, f64, f64)) -> f64| {
                widths.sort_by(|a, b| by(a).total_cmp(&by(b)));
                let mut s = 0.0;
                widths.iter().find(|w| { s += w.2; s >= f * count }).map_or(0.0, by)
            };
            let width = [0.1, 0.5, 0.9].map(|f| at(f, |w| w.0));
            Look { key, count, area: total, square, width, aspect: at(0.5, |w| w.1) }
        })
        .collect()
}

fn um(v: f64) -> String {
    if v >= 10.0 { format!("{v:.0} µm") } else if v >= 1.0 { format!("{v:.1} µm") } else { format!("{v:.2} µm") }
}
fn pct(v: f64) -> String {
    format!("{:.0} %", v * 100.0)
}
pub fn key_name(k: LayerKey) -> String {
    format!("{}/{}", k.0, k.1)
}

/// Sampled points and what covers them.
struct Data {
    look: Vec<Look>,
    hits: Vec<Vec<Bits>>,
    /// Share of layer `x` that `y` covers.
    p: Vec<Vec<f64>>,
    /// Share of the whole layout that a layer covers.
    cov: Vec<f64>,
    /// Is it a layer of cuts, going by the shapes?
    cut: Vec<bool>,
}
impl Data {
    fn n(&self) -> usize {
        self.look.len()
    }
    fn share(hits: &[Bits], all: Bits) -> f64 {
        hits.iter().filter(|h| **h & all == all).count() as f64 / hits.len().max(1) as f64
    }
    fn any(&self, x: usize, of: Bits) -> f64 {
        self.hits[x].iter().filter(|h| **h & of != 0).count() as f64 / self.hits[x].len().max(1) as f64
    }
    fn same_number(&self, x: usize, y: usize) -> bool {
        self.look[x].key.0 == self.look[y].key.0
    }
}

/// What the layers were found to be.
#[derive(Default)]
struct Found {
    role: HashMap<usize, Pick>,
    order: Vec<usize>,
}
impl Found {
    fn set(&mut self, x: usize, id: &str, sure: Sure, why: String) {
        self.role.insert(x, Pick { id: Some(id.into()), sure, why });
        self.order.push(x);
    }
    fn free(&self, x: usize) -> bool {
        !self.role.contains_key(&x)
    }
}

/// Guesses the meaning of every layer below `top`.
pub fn identify(lib: &Library, top: usize) -> Vec<Guess> {
    let mut counts: Vec<(LayerKey, usize)> = lib.layer_counts().into_iter().filter(|(k, _)| !computed(*k)).collect();
    let all: Vec<LayerKey> = counts.iter().map(|c| c.0).collect();
    counts.sort_by_key(|c| std::cmp::Reverse(c.1));
    counts.truncate(MAX_LAYERS);
    let mut points: Vec<(LayerKey, Vec<(f64, f64)>)> = counts.par_iter().map(|(k, _)| (*k, sample(lib, top, *k))).collect();
    points.retain(|p| !p.1.is_empty());
    points.sort_by_key(|p| p.0);
    let keys: Vec<LayerKey> = points.iter().map(|p| p.0).collect();
    let index: HashMap<LayerKey, usize> = keys.iter().enumerate().map(|(i, k)| (*k, i)).collect();
    let probe = Probe { lib, ext: extents(lib, |k| index.contains_key(&k)), index, nodes: (0..lib.cells.len()).map(|_| OnceLock::new()).collect() };
    let ask = |v: &[(f64, f64)]| -> Vec<Bits> {
        v.iter()
            .map(|q| {
                let mut b = 0;
                probe.over(top, q.0, q.1, &mut b);
                b
            })
            .collect()
    };
    let hits: Vec<Vec<Bits>> = points.par_iter().enumerate().map(|(i, p)| ask(&p.1).into_iter().map(|h| h | 1 << i).collect()).collect();
    let e = probe.ext[top];
    let mut rng = Rng(5);
    let ground: Vec<(f64, f64)> = (0..if keys.is_empty() { 0 } else { 1000 }).map(|_| (e.x0 + e.w() * rng.next(), e.y0 + e.h() * rng.next())).collect();
    let ground: Vec<Bits> = ground.par_chunks(50).flat_map(&ask).collect();
    let look = looks(lib, top, &keys);
    let n = keys.len();
    let d = Data {
        p: hits.iter().map(|h| (0..n).map(|y| Data::share(h, 1 << y)).collect()).collect(),
        cov: (0..n).map(|y| Data::share(&ground, 1 << y)).collect(),
        cut: look.iter().map(|l| l.square.1 >= 0.5 && l.square.0 < 6.0).collect(),
        look,
        hits,
    };
    // Cuts hold no smaller cuts. Identical cells also repeat their wells and pads.
    // A via may stand on a smaller one, but then it also lies inside two metals.
    let joins = |x: usize| (0..n).filter(|&y| y != x && !d.cut[y] && d.cov[y] < 0.9 && d.p[x][y] > 0.95).count() >= 2;
    let holds = |x: usize| (0..n).any(|c| c != x && d.cut[c] && d.look[c].square.0 < 0.7 * d.look[x].square.0 && d.p[c][x] > 0.3) && !joins(x);
    let cut = (0..n).map(|x| d.cut[x] && !holds(x)).collect();
    let d = Data { cut, ..d };
    let found = assign(&d);
    let mut out: Vec<Guess> = (0..n).map(|x| describe(&d, &found, x, &points[x].1)).collect();
    // Layers that the top cell does not use, or that were too many.
    for k in all.into_iter().filter(|k| !keys.contains(k)) {
        let why = "it has no shapes in this cell".to_string();
        out.push(Guess { key: k, look: "Not used in this cell".into(), width: 1.0, picks: vec![Pick { id: None, sure: Sure::Low, why }], places: vec![] });
    }
    out.sort_by_key(|g| g.key);
    out
}

fn assign(d: &Data) -> Found {
    let n = d.n();
    let mut f = Found::default();
    let cuts: Vec<usize> = (0..n).filter(|&c| d.cut[c]).collect();
    let full = |c: usize, x: usize| d.p[c][x] >= 0.88;
    // Pins, labels and markers of a layer lie inside it and share its number.
    let purpose = |x: usize| (0..n).find(|&y| y != x && !d.cut[y] && d.same_number(x, y) && d.p[x][y] > 0.96 && d.look[x].area < 0.97 * d.look[y].area);
    let part: Vec<Option<usize>> = (0..n).map(|x| if d.cut[x] { None } else { purpose(x) }).collect();
    // A layer that holds most other layers is a boundary or a marker.
    let solid: Vec<usize> = (0..n).filter(|&x| !d.cut[x] && part[x].is_none()).collect();
    let blanket: Vec<bool> = (0..n)
        .map(|x| {
            let held = solid.iter().filter(|&&y| y != x && d.p[y][x] > 0.85).count();
            d.cov[x] > 0.97 || (held >= 4 && held as f64 > 0.35 * solid.len() as f64)
        })
        .collect();
    let body: Vec<usize> = solid.iter().copied().filter(|&x| !blanket[x]).collect();

    // Contact, active and poly.
    let mut best: Option<(f64, usize, usize, usize)> = None;
    // Wires hold all squares of some via, and so does the wire above.
    let most = cuts.iter().map(|&c| d.look[c].count).fold(0.0, f64::max);
    let wire: Vec<bool> = (0..n).map(|x| cuts.iter().any(|&c| d.look[c].count > 0.001 * most && full(c, x) && body.iter().any(|&y| y != x && full(c, y)))).collect();
    let apart = |x: usize, y: usize| d.p[x][y] < 0.03 && d.p[y][x] < 0.05;
    for &c in &cuts {
        let side = d.look[c].square.0;
        // Metal covers a contact from above only; a via lies between two metals.
        let roof = [0.6, 1.0, 0.5, 0.3][body.iter().filter(|&&m| full(c, m)).count().min(3)];
        for (i, &a) in body.iter().enumerate() {
            for &b in &body[i + 1..] {
                let (pa, pb) = (d.p[c][a], d.p[c][b]);
                if pa.min(pb) < 0.01 || pa.max(pb) > 0.985 || d.p[a][b].min(d.p[b][a]) < 0.004 || d.p[a][b].max(d.p[b][a]) > 0.92 {
                    continue;
                }
                let both = Data::share(&d.hits[c], 1 << a | 1 << b);
                // Gates are about as narrow as contacts; implants and wells are not.
                let thin = (2.5 * side / d.look[a].width[0].min(d.look[b].width[0]).max(1e-6)).clamp(0.6, 1.0);
                // Taps may be drawn on a layer of their own.
                let tap = body.iter().filter(|&&t| t != a && t != b && !wire[t] && !full(c, t) && apart(t, a) && apart(t, b)).map(|&t| d.p[c][t]).fold(0.0, f64::max);
                // Gates cover a good part of both; other layers only graze each other.
                let cross = (d.p[a][b].min(d.p[b][a]) / 0.1).clamp(0.4, 1.0);
                let wires = cross * [1.0, 0.6, 0.3][wire[a] as usize + wire[b] as usize];
                let score = ((pa + pb + tap).min(1.0) - 4.0 * both) * thin * roof * wires;
                if score > best.map_or(0.5, |b| b.0) {
                    best = Some((score, c, a, b));
                }
            }
        }
    }
    let (mut contact, mut poly, mut active) = (None, None, 0 as Bits);
    if let Some((score, c, a, b)) = best {
        // A gate is narrower than the active silicon, has fewer contacts, and sticks out of it.
        let lean = |a: usize, b: usize| (d.look[b].width[1] / d.look[a].width[1].max(1e-6)).ln() + 0.5 * (d.p[c][b] / d.p[c][a]).ln();
        let (a, b, s) = if lean(a, b) >= 0.0 { (a, b, lean(a, b)) } else { (b, a, lean(b, a)) };
        let sure = if score > 0.8 && s > 0.5 { Sure::High } else { Sure::Medium };
        let side = um(d.look[c].square.0);
        f.set(c, "contact", sure, format!("identical {side} squares, {} on {} and {} on {}, never on both", pct(d.p[c][b]), key_name(d.look[b].key), pct(d.p[c][a]), key_name(d.look[a].key)));
        f.set(a, "poly", sure, format!("narrow lines that cross {}, with contacts beside it", key_name(d.look[b].key)));
        f.set(b, "active", sure, format!("islands crossed by {}, with contacts on both sides", key_name(d.look[a].key)));
        (contact, poly, active) = (Some(c), Some(a), 1 << b);
        // Taps are sometimes drawn on a layer of their own.
        let rest: Vec<Bits> = d.hits[c].iter().copied().filter(|h| h & (1 << a | 1 << b) == 0).collect();
        if rest.len() as f64 > 0.01 * d.hits[c].len() as f64 {
            // They can be small enough to pass for cuts.
            for x in (0..n).filter(|&x| part[x].is_none() && !blanket[x]) {
                if f.free(x) && !wire[x] && Data::share(&rest, 1 << x) > 0.6 && d.p[c][x] < 0.95 && apart(x, a) && apart(x, b) {
                    active |= 1 << x;
                    f.set(x, "active", Sure::Medium, format!("holds contacts that lie on neither {} nor {}: well and substrate taps", key_name(d.look[a].key), key_name(d.look[b].key)));
                    break;
                }
            }
        }
    }

    // The chain of metals. Layers around all of the active silicon are no wires.
    let act: Vec<Bits> = (0..n).filter(|x| active >> x & 1 == 1).flat_map(|x| d.hits[x].iter().copied()).collect();
    // Implants and wells first, where they are clear: they can look like wires otherwise.
    if !act.is_empty() {
        silicon(d, &mut f, &act, poly, &blanket, true);
    }
    let around = |x: usize| !act.is_empty() && Data::share(&act, 1 << x) > 0.93;
    let wires: Vec<usize> = body.iter().copied().filter(|&x| f.free(x) && !around(x)).collect();
    let inside = |x: usize, y: usize| d.p[x][y] > 0.96 && d.p[y][x] < 0.9;
    let next = |f: &Found, m: usize, used: &[usize]| -> Option<(usize, usize)> {
        let mut best: Option<(f64, usize, usize)> = None;
        for &c in cuts.iter().filter(|&&c| f.free(c) && full(c, m)) {
            for &x in wires.iter().filter(|&&x| x != m && f.free(x) && !used.contains(&x) && full(c, x) && !inside(x, m)) {
                // Pins drawn as squares can lie in the same places as vias, but there are fewer.
                let many = 0.03 * d.look[c].count.max(1.0).ln();
                // Close calls go to the neighbouring number and the same datatype.
                let (a, b) = (d.look[x].key, d.look[m].key);
                let near = 0.02 / (1.0 + (a.0 as f64 - b.0 as f64).abs()) + if a.1 == b.1 { 0.01 } else { 0.0 };
                let s = d.p[c][m] + d.p[c][x] - 0.3 * d.cov[x] + many + near;
                if best.is_none_or(|b| s > b.0) {
                    best = Some((s, c, x));
                }
            }
        }
        best.map(|b| (b.1, b.2))
    };
    let start = match contact {
        Some(c) => {
            let score = |x: usize| d.p[c][x] - 0.4 * d.cov[x] + if next(&f, x, &[]).is_some() { 0.3 } else { 0.0 };
            wires.iter().copied().filter(|&x| full(c, x)).max_by(|&a, &b| score(a).total_cmp(&score(b)))
        }
        // Without transistors: an end of the chain, the one with the narrower lines.
        None => {
            let ends = |x: usize| cuts.iter().filter(|&&c| full(c, x) && wires.iter().any(|&y| y != x && full(c, y))).count();
            wires.iter().copied().filter(|&x| ends(x) == 1).min_by(|&a, &b| d.look[a].width[1].total_cmp(&d.look[b].width[1]).then(d.look[a].key.cmp(&d.look[b].key)))
        }
    };
    let mut metals: Vec<usize> = vec![];
    let mut vias: Vec<usize> = vec![];
    if let Some(m) = start {
        let (sure, why) = match contact {
            Some(c) => (Sure::High, format!("covers every contact ({})", key_name(d.look[c].key))),
            None => (Sure::Low, "wires with the narrowest lines at one end of the via chain; there is no contact layer to start from".into()),
        };
        f.set(m, "met1", sure, why);
        metals.push(m);
        while let Some((c, x)) = next(&f, *metals.last().unwrap(), &metals) {
            let (i, m) = (metals.len(), *metals.last().unwrap());
            let weak = d.p[c][m].min(d.p[c][x]) < 0.95 || d.hits[c].is_empty() || d.look[c].count < 4.0;
            let sure = if weak || contact.is_none() { Sure::Medium } else { Sure::High };
            f.set(c, &format!("via{i}"), sure, format!("identical {} squares, all inside both {} and {}", um(d.look[c].square.0), key_name(d.look[m].key), key_name(d.look[x].key)));
            f.set(x, &format!("met{}", i + 1), sure, format!("covers every via of {}, which joins it to the metal below", key_name(d.look[c].key)));
            metals.push(x);
            vias.push(c);
        }
    }
    // Plates: inside one metal, with vias that go up but none that come from below.
    for (i, &m) in metals.iter().enumerate() {
        let up = |x: usize| cuts.iter().any(|&c| d.p[c][x] > 0.02 && d.p[x][c] > 0.0 && (vias.get(i) == Some(&c) || (f.free(c) && full(c, x))));
        let plates: Vec<usize> = wires.iter().copied().filter(|&x| f.free(x) && inside(x, m) && !d.same_number(x, m) && d.look[x].width[1] > 1.0 && up(x) && (i == 0 || d.p[vias[i - 1]][x] < 0.01)).collect();
        if let Some(&x) = plates.iter().max_by(|a, b| d.p[**a][m].total_cmp(&d.p[**b][m])).filter(|_| i > 0) {
            f.set(x, &format!("mim{}", i + 1), Sure::Medium, format!("plates inside {}, with vias on top but none from below", key_name(d.look[m].key)));
        }
    }
    // More cuts between metals that are already known.
    for &c in &cuts {
        if !f.free(c) {
            continue;
        }
        let mim = (0..n).find(|&x| full(c, x) && f.role.get(&x).and_then(|r| r.id.as_deref()).is_some_and(|i| i.starts_with("mim")));
        if let Some(i) = (1..metals.len()).find(|&i| full(c, metals[i - 1]) && full(c, metals[i]) && d.p[c][vias[i - 1]] < 0.05 && !vias.iter().any(|&v| v != vias[i - 1] && d.p[c][v] > 0.3)) {
            f.set(c, &format!("via{i}"), Sure::Medium, format!("squares inside both {} and {}, like the vias there", key_name(d.look[metals[i - 1]].key), key_name(d.look[metals[i]].key)));
        } else if let (Some(x), Some(k)) = (mim, contact) {
            if c != k {
                let i: usize = f.role[&x].id.as_ref().unwrap()[3..].parse().unwrap();
                f.set(c, &format!("via{i}"), Sure::Medium, format!("squares on the plates of {}", key_name(d.look[x].key)));
            }
        }
    }
    if let Some(&t) = metals.last() {
        let pad = |x: &usize| f.free(*x) && !d.cut[*x] && !blanket[*x] && d.p[*x][t] > 0.9 && d.look[*x].width[0] > 15.0 && !d.same_number(*x, t);
        if let Some(x) = (0..n).filter(pad).max_by(|a, b| d.look[*a].width[1].total_cmp(&d.look[*b].width[1])) {
            f.set(x, "pad", Sure::Medium, format!("large openings inside the top metal {}", key_name(d.look[t].key)));
        }
    }

    // Further datatypes of a known layer.
    for x in 0..n {
        if !f.free(x) || blanket[x] {
            continue;
        }
        let known = |y: usize| y != x && d.same_number(x, y) && !d.cut[y] && f.role.get(&y).is_some_and(|r| r.id.is_some());
        if let Some(y) = part[x].or_else(|| (0..n).find(|&y| known(y) && d.p[x][y] > 0.5)) {
            f.role.insert(x, Pick { id: None, sure: Sure::High, why: format!("lies inside {}, which has the same layer number: a pin, label or marker of it", key_name(d.look[y].key)) });
        } else if let Some(y) = (0..n).find(|&y| known(y) && d.p[x][y] < 0.02 && d.look[x].count >= 50.0 && metals.contains(&y)) {
            let id = f.role[&y].id.clone();
            f.role.insert(x, Pick { id, sure: Sure::Low, why: format!("same layer number as {} and never on top of it: possibly fill", key_name(d.look[y].key)) });
        }
    }

    if !act.is_empty() {
        silicon(d, &mut f, &act, poly, &blanket, false);
    }

    f
}

/// Implants and wells, from how they divide the active silicon.
fn silicon(d: &Data, f: &mut Found, act: &[Bits], poly: Option<usize>, blanket: &[bool], clear: bool) {
    let n = d.n();
    let actives: Bits = (0..n).filter(|x| f.role.get(x).is_some_and(|r| r.id.as_deref() == Some("active"))).fold(0, |m, x| m | 1 << x);
    let share = |x: usize| Data::share(act, 1 << x);
    let known = f.role.iter().find(|r| r.1.id.as_deref() == Some("nwell")).map(|r| *r.0);
    let cand: Vec<usize> = (0..n).filter(|&x| known.is_none() && f.free(x) && !d.cut[x] && !blanket[x] && share(x) > 0.02 && d.any(x, actives) < 0.95).collect();
    let gates: Vec<Bits> = poly.map_or(vec![], |p| act.iter().copied().filter(|h| h >> p & 1 == 1).collect());
    // How often two layers agree on a set of points, one inverted if `not`.
    let agree = |v: &[Bits], x: usize, y: usize, not: bool| v.iter().filter(|h| (*h >> x & 1 == *h >> y & 1) != not).count() as f64 / v.len().max(1) as f64;

    let mut pairs: Vec<(f64, usize, usize)> = vec![];
    for (i, &x) in cand.iter().enumerate() {
        for &y in cand[i + 1..].iter().filter(|&&y| share(x) > 0.05 && share(y) > 0.05) {
            pairs.push((agree(act, x, y, true), x, y));
        }
    }
    let name = |x: usize| key_name(d.look[x].key);
    let size = |x: usize| d.look[x].width[1] * (0.05 + d.cov[x]);
    pairs.retain(|p| p.0 > 0.93);
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut implants = pairs.first().map(|p| (p.1, p.2, p.0));
    let mut wells: Option<(usize, usize)> = None;
    // Twin wells divide the silicon, too. They follow the gates but not the taps.
    if let Some((a, b, _)) = implants {
        if let Some(q) = pairs.iter().skip(1).find(|q| ![a, b].contains(&q.1) && ![a, b].contains(&q.2) && q.0 > 0.97) {
            let (x, y) = (q.1, q.2);
            if size(x) + size(y) > size(a) + size(b) {
                wells = Some((x, y));
            } else {
                (implants, wells) = (Some((x, y, q.0)), Some((a, b)));
            }
        }
    }
    let mut well = None;
    // Where no taps are drawn, the well divides the silicon as well as the implant it goes
    // with. The larger one is the well.
    if let (Some((a, b, s)), None) = (implants, wells) {
        for (x, other) in [(a, b), (b, a)] {
            let twin = cand.iter().copied().filter(|&z| z != a && z != b && agree(act, z, x, false) > 0.97 && size(z) < 0.95 * size(x));
            if let Some(z) = twin.max_by(|&p, &q| size(p).total_cmp(&size(q))) {
                implants = Some((z, other, s.min(agree(act, z, other, true))));
                break;
            }
        }
    }
    if clear && (implants.is_none() || gates.is_empty()) {
        return;
    }
    let used = |x: usize| implants.is_some_and(|i| i.0 == x || i.1 == x);
    match (implants, wells) {
        (_, Some((x, y))) => {
            // PMOS transistors are drawn wider, so there is more gate over the n-well.
            let g = |x: usize| Data::share(&gates, 1 << x);
            let (nw, pw) = if g(x) >= g(y) { (x, y) } else { (y, x) };
            f.set(nw, "nwell", Sure::Low, format!("shares the silicon with {}; it has the larger gates, as PMOS transistors usually do", name(pw)));
            f.set(pw, "pwell", Sure::Low, format!("shares the silicon with {}; it has the smaller gates, as NMOS transistors usually do", name(nw)));
            well = Some(nw);
        }
        (Some((a, _, _)), None) => {
            let pure = |x: usize| agree(&gates, x, a, false).max(agree(&gates, x, a, true));
            let fit: Vec<usize> = cand.iter().copied().filter(|&x| !used(x) && !gates.is_empty() && pure(x) > 0.9).collect();
            // Threshold implants follow the same gates, but only near them.
            well = fit.into_iter().max_by(|&x, &y| size(x).total_cmp(&size(y)));
            if let Some(w) = well {
                let sure = if pure(w) > 0.97 { Sure::High } else { Sure::Medium };
                f.set(w, "nwell", sure, format!("large areas that hold all gates of one type ({} of them agree with the implants)", pct(pure(w))));
            }
        }
        (None, None) => {
            // Only one implant is drawn: it follows the well at the gates and differs at the taps.
            let taps: Vec<Bits> = act.iter().copied().filter(|h| poly.is_none_or(|p| h >> p & 1 == 0)).collect();
            let mut best: Option<(f64, usize, usize)> = None;
            for &w in &cand {
                for &i in cand.iter().filter(|&&i| i != w && size(i) < size(w)) {
                    let g = agree(&gates, w, i, false);
                    let mixed = |x: usize| (0.03..0.97).contains(&share(x));
                    if !gates.is_empty() && g > 0.95 && mixed(w) && mixed(i) {
                        let s = g + size(w) / (size(w) + 1.0) * 0.2 + (1.0 - agree(&taps, w, i, false)).min(0.3);
                        if best.is_none_or(|b| s > b.0) {
                            best = Some((s, w, i));
                        }
                    }
                }
            }
            if let Some((_, w, i)) = best {
                f.set(w, "nwell", Sure::Medium, format!("large areas that hold the same gates as {}", name(i)));
                f.set(i, "pimplant", Sure::Medium, format!("covers the gates inside {} and the taps outside; the other implant is not drawn", name(w)));
                well = Some(w);
            } else if let Some(w) = cand.iter().copied().filter(|&x| (0.05..0.95).contains(&share(x))).max_by(|&x, &y| size(x).total_cmp(&size(y))) {
                f.set(w, "nwell", Sure::Low, "the largest areas around part of the active silicon".into());
                well = Some(w);
            }
        }
    }
    if let Some((a, b, s)) = implants {
        let inside = |x: usize| {
            let g: Vec<Bits> = gates.iter().copied().filter(|h| well.is_none_or(|w| h >> w & 1 == 1)).collect();
            Data::share(&g, 1 << x)
        };
        let (p, m) = if inside(a) >= inside(b) { (a, b) } else { (b, a) };
        let sure = match well {
            None => Sure::Low,
            Some(_) if s > 0.98 => Sure::High,
            Some(_) => Sure::Medium,
        };
        let sure = if wells.is_some() { Sure::Low } else { sure };
        let at = well.map_or("on the side with the larger gates".to_string(), |w| format!("on the gates inside {}", name(w)));
        f.set(p, "pimplant", sure, format!("shares the active silicon with {} ({}), and is the one {at}", name(m), pct(s)));
        f.set(m, "nimplant", sure, format!("shares the active silicon with {} ({}), and is the other one", name(p), pct(s)));
    }
    let well = known.or(well);
    if clear {
        return;
    }
    // A buried well lies under both kinds of silicon and is outlined by the n-well.
    if let Some(w) = well {
        let near = |x: usize| size(x) / (1.0 + (d.look[x].key.0 as f64 - d.look[w].key.0 as f64).abs() / 3.0);
        let deep = |x: &usize| f.free(*x) && d.look[*x].aspect < 8.0 && (0..n).all(|m| m == *x || d.p[*x][m] < 0.9 || f.role.get(&m).is_none_or(|r| !r.id.as_ref().is_some_and(|i| i.starts_with("met")))) && d.look[*x].width[0] > 2.0 && d.look[*x].width[1] > d.look[w].width[0] && d.p[*x][w] > 0.05 && d.p[*x][w] < 0.97 && d.p[w][*x] > 0.05 && {
            let g: Vec<Bits> = gates.iter().copied().filter(|h| h >> x & 1 == 1).collect();
            let s = Data::share(&g, 1 << w);
            g.is_empty() || (0.0..0.97).contains(&s)
        };
        if let Some(x) = (0..n).filter(|x| !d.cut[*x] && !blanket[*x]).filter(deep).max_by(|&a, &b| near(a).total_cmp(&near(b))) {
            f.set(x, "dnwell", Sure::Low, format!("large areas that overlap both the inside and the outside of {}", name(w)));
        }
    }
}

/// Words, alternatives and places to look at for one layer.
fn describe(d: &Data, f: &Found, x: usize, points: &[(f64, f64)]) -> Guess {
    let l = &d.look[x];
    let big = l.width[1] > 5.0;
    let look = if d.cut[x] {
        format!("Small squares, {} ({} of the shapes)", um(l.square.0), pct(l.square.1))
    } else if l.count < 2.5 && d.cov[x] > 0.5 {
        "One shape over most of the layout".into()
    } else if l.aspect > 6.0 && !big {
        format!("Long strips, usually {} wide", um(l.width[1]))
    } else if big {
        format!("Large areas, usually {} wide", um(l.width[1]))
    } else {
        format!("Compact shapes, usually {} wide", um(l.width[1]))
    };
    let mut picks: Vec<Pick> = vec![];
    let mut add = |id: Option<&str>, why: String| {
        if !picks.iter().any(|p: &Pick| p.id.as_deref() == id) {
            picks.push(Pick { id: id.map(String::from), sure: Sure::Low, why });
        }
    };
    if let Some(r) = f.role.get(&x) {
        add(r.id.as_deref(), r.why.clone());
        picks[0].sure = r.sure;
    } else if d.cov[x] > 0.9 {
        add(None, "it covers the whole layout, like a boundary or a marker".into());
        picks[0].sure = Sure::Medium;
    } else {
        add(None, "its shapes do not fit the pattern of any layer in the stack".into());
    }
    let mut add = |id: &str, why: &str| {
        if !picks.iter().any(|p: &Pick| p.id.as_deref() == Some(id)) {
            picks.push(Pick { id: Some(id.into()), sure: Sure::Low, why: why.into() });
        }
    };
    let id = f.role.get(&x).and_then(|r| r.id.clone()).unwrap_or_default();
    let top = f.role.values().filter_map(|r| r.id.as_ref()?.strip_prefix("met")?.parse::<usize>().ok()).max().unwrap_or(0);
    let number = |p: &str| id.strip_prefix(p).and_then(|v| v.parse::<usize>().ok());
    if let Some(k) = number("met") {
        if k == 1 {
            add("li", "if the first conductor is a local interconnect");
        }
        add(&format!("met{}", k + 1), "one level up");
        if k > 1 {
            add(&format!("met{}", k - 1), "one level down");
        }
    } else if let Some(k) = number("via") {
        if k == 1 {
            add("mcon", "if the first conductor is a local interconnect");
        }
        add(&format!("via{}", k + 1), "one level up");
        if k > 1 {
            add(&format!("via{}", k - 1), "one level down");
        } else {
            add("contact", "if it lands on silicon");
        }
    } else {
        let list: &[&str] = match id.as_str() {
            "contact" => &["via1"],
            "poly" => &["active", "met1"],
            "active" => &["poly", "met1"],
            "nimplant" => &["pimplant", "nwell"],
            "pimplant" => &["nimplant", "nwell"],
            "nwell" => &["pwell", "dnwell", "nimplant"],
            "pwell" => &["nwell", "dnwell"],
            "dnwell" => &["pwell", "nwell"],
            "pad" => &["dnwell"],
            _ => &[],
        };
        list.iter().for_each(|i| add(i, "similar shapes"));
        if id.starts_with("mim") {
            add(&format!("met{}", top.max(1)), "if it is a wiring layer");
        }
        if id.is_empty() {
            if d.cut[x] {
                add(&format!("via{}", top.max(1)), "small identical squares");
                add("contact", "small identical squares");
            } else if l.aspect > 6.0 && !big {
                add(&format!("met{}", top + 1), "long strips, as wires are");
                add("poly", "long strips, as gates are");
            } else if big {
                add("dnwell", "large areas, as wells are");
                add("pwell", "large areas, as wells are");
                add("pad", "large areas, as bond pads are");
            } else {
                add("nimplant", "compact shapes, as implants are");
                add("pimplant", "compact shapes, as implants are");
                add(&format!("met{}", top + 1), "if it is a wiring layer");
            }
        }
    }
    if picks.iter().all(|p| p.id.is_some()) {
        picks.push(Pick { id: None, sure: Sure::Low, why: "leave it out of the stack".into() });
    }
    let mut at: Vec<(u32, usize)> = d.hits[x].iter().enumerate().map(|(i, h)| (h.count_ones(), i)).collect();
    at.sort_by_key(|a| std::cmp::Reverse(a.0));
    let places = at.iter().take(40).step_by(4).chain(at.iter().skip(40).step_by(60)).map(|a| points[a.1]).collect();
    Guess { key: l.key, look, width: l.width[1], picks, places }
}

/// A stack made from the best guesses, or `None` when they give no layer to build on.
pub fn stack(guesses: &[Guess]) -> Option<Tech> {
    let rows: Vec<_> = guesses.iter().map(|g| (g.key, g.best().id.clone())).collect();
    let mut t = Tech::generic(1, false, false).assigned(&rows).ok()?;
    if rows.iter().all(|r| r.1.is_none()) {
        return None;
    }
    t.name = "identified".into();
    t.description = "Layers identified from their shapes, typical thicknesses".into();
    Some(t)
}

/// Layers that look alike count as one kind when a name is held against the shapes.
fn class(k: Kind) -> u8 {
    match k {
        Kind::Contact | Kind::Via => 0,
        Kind::Metal | Kind::Mim => 1,
        Kind::Poly => 2,
        Kind::Active => 3,
        _ => 4,
    }
}
fn class_of(id: &str) -> Option<u8> {
    Some(match id.trim_end_matches(|c: char| c.is_ascii_digit()) {
        "contact" | "mcon" | "via" => 0,
        "li" | "met" | "mim" => 1,
        "poly" => 2,
        "active" => 3,
        "nwell" | "pwell" | "dnwell" | "nimplant" | "pimplant" | "pad" => 4,
        _ => return None,
    })
}

/// Are the shapes of a layer clearly those of another kind of layer?
pub fn disagrees(g: &Guess, k: Kind) -> bool {
    let b = g.best();
    b.sure == Sure::High && b.id.as_deref().and_then(class_of).is_some_and(|c| c != class(k))
}

/// Do the shapes contradict what a stack says about these layers? Layer numbers alone can
/// match a process by accident.
pub fn contradicts(guesses: &[Guess], t: &Tech) -> bool {
    let sure = guesses.iter().filter(|g| g.best().sure == Sure::High && g.best().id.is_some());
    let known: Vec<bool> = sure.filter_map(|g| Some(disagrees(g, t.layers[t.lookup(g.key)?].kind))).collect();
    let other = known.iter().filter(|d| **d).count();
    other >= 3 && 2 * other > known.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{demo, OpenOpts, Session};

    /// Gives every layer of a library a number that says nothing.
    fn scramble(lib: &mut Library, f: impl Fn(LayerKey) -> LayerKey) {
        for c in &mut lib.cells {
            c.sets.iter_mut().for_each(|s| {
                let k = f(s.key);
                std::sync::Arc::get_mut(s).unwrap().key = k;
            });
        }
    }
    fn best(g: &[Guess], k: LayerKey) -> String {
        g.iter().find(|g| g.key == k).and_then(|g| g.best().id.clone()).unwrap_or("-".into())
    }
    fn example(name: &str) -> Library {
        Library::open(format!("{}/../../assets/examples/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
    }

    /// The local interconnect is the first metal as far as shapes can tell.
    const SKY: [(LayerKey, &str); 12] = [
        ((64, 20), "nwell"), ((65, 20), "active"), ((66, 20), "poly"), ((93, 44), "nimplant"), ((94, 20), "pimplant"), ((66, 44), "contact"),
        ((67, 20), "met1"), ((67, 44), "via1"), ((68, 20), "met2"), ((68, 44), "via2"), ((69, 20), "met3"), ((69, 44), "via3"),
    ];

    #[test]
    fn layers_are_found_from_shapes() {
        for (name, lib) in [("uart", example("uart_top.gds")), ("ota", example("tele_ota.gds")), ("array", demo::array(32, 32))] {
            let g = identify(&lib, lib.top(None).unwrap());
            for (k, id) in SKY {
                if g.iter().any(|g| g.key == k) {
                    assert_eq!(best(&g, k), id, "{name} {}", key_name(k));
                }
            }
            assert!(g.iter().all(|g| g.picks.iter().all(|p| !p.why.is_empty())));
        }
        // All five wiring levels above the first one.
        let g = identify(&demo::array(32, 32), 2);
        assert_eq!((best(&g, (71, 20)), best(&g, (72, 20))), ("met5".into(), "met6".into()));
    }

    #[test]
    fn numbers_do_not_matter() {
        let mut lib = example("uart_top.gds");
        // Different numbers, one datatype, and in an order that is not the stack's.
        let f = |k: LayerKey| ((k.0 as u32 * 7919 % 251) as u16 * 2 + (k.1 == 44) as u16, if [20, 44].contains(&k.1) { 0 } else { k.1 });
        scramble(&mut lib, f);
        assert!(Tech::detect(&lib).is_none());
        let s = Session::from_library("x.gds".into(), lib, &OpenOpts::default()).unwrap();
        for (k, id) in SKY {
            assert_eq!(s.scene.tech.layers[s.scene.tech.lookup(f(k)).unwrap()].id, id, "{}", key_name(k));
        }
        assert_eq!(s.origin, crate::session::Origin::Shapes);
        assert!(s.recognised > 0.5);
    }

    /// Fewer metals than any process has: the chain simply ends.
    #[test]
    fn metal_count_follows_the_layout() {
        let mut lib = demo::array(32, 32);
        for c in &mut lib.cells {
            c.sets.retain(|s| s.key.0 < 69 && s.key != (68, 44) || s.key.0 > 90);
        }
        scramble(&mut lib, |k| (k.0 - 60, k.1 / 10));
        let g = identify(&lib, 2);
        assert_eq!(best(&g, (8, 2)), "met2");
        let t = stack(&g).unwrap();
        assert!(t.index("met2").is_some() && t.index("met3").is_none());
        t.validate().unwrap();
    }

    #[test]
    fn accidental_numbers_are_noticed() {
        let mut lib = demo::array(32, 32);
        let g = identify(&lib, 2);
        assert!(!contradicts(&g, &Tech::load("sky130").unwrap()));
        // The numbers of SKY130, each given to the layer before it.
        let mut sorted: Vec<LayerKey> = lib.layer_counts().into_keys().collect();
        sorted.sort();
        let f = |k: LayerKey| sorted[(sorted.iter().position(|x| *x == k).unwrap() + 1) % sorted.len()];
        scramble(&mut lib, f);
        assert_eq!(Tech::detect(&lib).unwrap().0.name, "sky130");
        let s = Session::from_library("x.gds".into(), lib, &OpenOpts::default()).unwrap();
        assert_eq!(s.scene.tech.layers[s.scene.tech.lookup(f((66, 20))).unwrap()].id, "poly");
    }
}
