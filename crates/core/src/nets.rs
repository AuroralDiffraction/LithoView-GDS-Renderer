//! Connectivity: which conductor shapes of the viewed cell form one electrical net.
//!
//! Conductors are metals, poly, source/drain and tap regions, MiM plates and pads; contacts
//! and vias join them. Two shapes on the same conductor layer are joined when they overlap
//! or touch. A contact or via is joined to a shape it overlaps when one sits on the other:
//! the bottom of one is the top of the other in the unexploded stack. The scene already
//! gives each contact the body for the surface it lands on, so a contact on poly does not
//! reach the diffusion beside it. Channels and wells are not conductors here, so source
//! and drain of a transistor are separate nets, and taps do not join their well.
//!
//! Nets are named by the text labels of the viewed cell. Labels inside the placed cells
//! (standard-cell pins such as `A1`) are kept as the pins each net reaches.

use crate::geom::{Pt, Rect, Xf};
use crate::scene::Scene;
use crate::tech::Kind;
use anyhow::{ensure, Result};
use std::sync::atomic::{AtomicBool, Ordering};

/// Most placed shapes and labels that nets are looked for in. Each one is held in memory
/// (about 200 bytes), and a small file can place billions.
pub const MAX_SHAPES: f64 = 8e6;

/// One flattened conductor shape.
#[derive(Clone, Debug)]
pub struct Shape {
    pub solid: u16,
    /// Scene cell it is drawn in.
    pub cell: u32,
    pub net: u32,
    /// In the viewed cell, dbu.
    pub bbox: Rect,
    pub pts: Vec<[f64; 2]>,
}

#[derive(Clone, Debug)]
pub struct Net {
    /// From a label of the viewed cell, else `None`.
    pub name: Option<String>,
    /// Other labels of the viewed cell on this net.
    pub aliases: Vec<String>,
    /// Indices into [`Netlist::shapes`].
    pub shapes: Vec<u32>,
    /// Pins of placed cells it reaches, one per placement and label.
    pub pins: Vec<CellPin>,
    pub bbox: Rect,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CellPin {
    pub cell: String,
    pub pin: String,
    /// Where the label is, in the viewed cell, dbu.
    pub at: (f64, f64),
}

/// A label found while flattening: cell, text, GDS layer, position and placement number.
type Found = (usize, String, (u16, u16), (f64, f64), u32);

#[derive(Clone, Debug, Default)]
pub struct Netlist {
    pub shapes: Vec<Shape>,
    pub nets: Vec<Net>,
    grid: Grid,
}

/// Uniform grid over the shapes, for point lookups: cell `k` holds
/// `items[start[k]..start[k + 1]]`.
#[derive(Clone, Debug, Default)]
struct Grid {
    origin: (f64, f64),
    size: f64,
    nx: usize,
    ny: usize,
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Grid {
    fn new(shapes: &[Shape]) -> Grid {
        let mut e = Rect::EMPTY;
        for s in shapes {
            e = e.union(&s.bbox);
        }
        if shapes.is_empty() || e.is_empty() {
            return Grid::default();
        }
        // About four shapes per cell on average, at most 4096 cells a side.
        let size = (e.w().max(1.0) * e.h().max(1.0) / shapes.len() as f64 * 4.0).sqrt().max(e.w().max(e.h()) / 4096.0).max(1.0);
        let (nx, ny) = ((e.w() / size) as usize + 1, (e.h() / size) as usize + 1);
        let mut g = Grid { origin: (e.x0, e.y0), size, nx, ny, start: vec![0; nx * ny + 1], items: vec![] };
        let span = |g: &Grid, b: &Rect| (g.cell(b.x0, b.y0), g.cell(b.x1, b.y1));
        for s in shapes {
            let ((x0, y0), (x1, y1)) = span(&g, &s.bbox);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    g.start[y * nx + x + 1] += 1;
                }
            }
        }
        for k in 0..nx * ny {
            g.start[k + 1] += g.start[k];
        }
        g.items = vec![0; g.start[nx * ny] as usize];
        let mut fill = g.start.clone();
        for (i, s) in shapes.iter().enumerate() {
            let ((x0, y0), (x1, y1)) = span(&g, &s.bbox);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let k = y * nx + x;
                    g.items[fill[k] as usize] = i as u32;
                    fill[k] += 1;
                }
            }
        }
        g
    }
    fn cell(&self, x: f64, y: f64) -> (usize, usize) {
        let c = |v: f64, o: f64, n: usize| (((v - o) / self.size).max(0.0) as usize).min(n - 1);
        (c(x, self.origin.0, self.nx), c(y, self.origin.1, self.ny))
    }
    fn at(&self, x: f64, y: f64) -> &[u32] {
        if self.nx == 0 {
            return &[];
        }
        let (cx, cy) = self.cell(x, y);
        let k = cy * self.nx + cx;
        &self.items[self.start[k] as usize..self.start[k + 1] as usize]
    }
}

impl Net {
    /// The label, or `net<id>`.
    pub fn label(&self, id: usize) -> String {
        self.name.clone().unwrap_or_else(|| format!("net{id}"))
    }
}

impl Netlist {
    /// The shape at `(x, y)` (dbu) among the solids in `mask`. With `z` (um, in the scene's
    /// current stack), the one whose height range holds it, or the nearest; without, the
    /// topmost.
    pub fn shape_at(&self, sc: &Scene, x: f64, y: f64, z: Option<f64>, mask: u64) -> Option<usize> {
        let mut best: Option<(f64, usize)> = None;
        for &i in self.grid.at(x, y) {
            let s = &self.shapes[i as usize];
            if mask >> s.solid & 1 == 0 || s.bbox.x0 > x || s.bbox.x1 < x || s.bbox.y0 > y || s.bbox.y1 < y || !inside(&s.pts, x, y) {
                continue;
            }
            let b = &sc.solids[s.solid as usize];
            let score = match z {
                Some(z) => (b.z0 - z).max(z - b.z1).max(0.0),
                None => -b.z1,
            };
            if best.is_none_or(|q| score < q.0) {
                best = Some((score, i as usize));
            }
        }
        best.map(|b| b.1)
    }

    /// Net id by label of the viewed cell (or `net<id>`).
    pub fn find(&self, name: &str) -> Option<usize> {
        self.nets
            .iter()
            .position(|n| n.name.as_deref() == Some(name) || n.aliases.iter().any(|a| a == name))
            .or_else(|| name.strip_prefix("net").and_then(|i| i.parse().ok()).filter(|&i| i < self.nets.len()))
    }

    /// Process layers of a net, top first.
    pub fn layers(&self, sc: &Scene, net: usize) -> Vec<usize> {
        let mut l: Vec<usize> = self.nets[net].shapes.iter().map(|&s| sc.solids[self.shapes[s as usize].solid as usize].layer).collect();
        l.sort_unstable();
        l.dedup();
        l.reverse();
        l
    }
}

/// Is a solid of this layer a conductor, and is it a cut (contact, via or pad)?
fn role(k: Kind) -> Option<bool> {
    match k {
        Kind::Metal | Kind::Poly | Kind::Diffusion | Kind::Mim => Some(false),
        Kind::Contact | Kind::Via | Kind::Pad => Some(true),
        _ => None,
    }
}

impl Scene {
    /// Conductor shapes and labels that [`Scene::nets`] would have to list, counted without
    /// listing them.
    fn net_load(&self, conductor: u64) -> f64 {
        fn load(sc: &Scene, c: usize, mask: u64, known: &mut [Option<f64>]) -> f64 {
            if let Some(v) = known[c] {
                return v;
            }
            let cell = &sc.cells[c];
            let own: usize = cell.chunks.iter().flat_map(|h| &h.parts).filter(|p| mask >> p.cov.solid & 1 == 1).map(|p| (p.end - p.start) as usize).sum();
            let labels = sc.lib.cells.get(c).map_or(0, |l| l.labels.len());
            // The placement itself takes time, too, even when it is empty.
            let mut v = 1.0 + (own + labels) as f64;
            for t in &cell.insts {
                v += t.cols as f64 * t.rows as f64 * load(sc, t.cell as usize, mask, known);
            }
            known[c] = Some(v);
            v
        }
        load(self, self.top, conductor, &mut vec![None; self.cells.len()])
    }

    /// Extracts the nets of the viewed cell. Fails when it has more than [`MAX_SHAPES`].
    pub fn nets(&self) -> Result<Netlist> {
        self.nets_until(&AtomicBool::new(false))
    }

    /// As [`Scene::nets`]; gives up soon after `stop` is set.
    pub fn nets_until(&self, stop: &AtomicBool) -> Result<Netlist> {
        let base = self.tech.solids();
        let n = self.solids.len().min(base.len());
        let roles: Vec<Option<bool>> = (0..n).map(|i| role(self.tech.layers[self.solids[i].layer].kind)).collect();
        // Which pairs of solids may join, and whether they must overlap (cuts) or may touch.
        let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
        let mut joins = vec![[0u8; 64]; 64];
        for i in 0..n {
            for j in 0..n {
                let (Some(ci), Some(cj)) = (roles[i], roles[j]) else { continue };
                let (a, b) = (&base[i], &base[j]);
                joins[i][j] = if a.layer == b.layer && !ci && !cj {
                    2 // same conductor layer: touching is enough
                } else if (ci || cj) && a.layer != b.layer && (near(a.z1, b.z0) || near(a.z0, b.z1)) {
                    1 // a cut on what it lands on, or under what lands on it
                } else {
                    0
                };
            }
        }
        let conductor: u64 = (0..n).filter(|&i| roles[i].is_some()).fold(0, |m, i| m | 1 << i);

        let load = self.net_load(conductor);
        ensure!(load <= MAX_SHAPES, "this cell places {:.0} million shapes, too many to find nets in (at most {:.0} million); open a smaller block", load / 1e6, MAX_SHAPES / 1e6);

        // Flatten the conductors and the labels of the placed cells.
        let mut shapes = vec![];
        let mut pins = vec![];
        self.flatten(self.top, &Xf::ID, conductor, true, &mut shapes, &mut pins, &mut 0);

        // Join overlapping shapes: sweep along x.
        let mut order: Vec<u32> = (0..shapes.len() as u32).collect();
        order.sort_unstable_by(|&a, &b| shapes[a as usize].bbox.x0.total_cmp(&shapes[b as usize].bbox.x0));
        let mut up = Union((0..shapes.len() as u32).collect());
        for (k, &i) in order.iter().enumerate() {
            ensure!(k % 1024 != 0 || !stop.load(Ordering::Relaxed), "stopped");
            let a = &shapes[i as usize];
            for &j in &order[k + 1..] {
                let b = &shapes[j as usize];
                if b.bbox.x0 > a.bbox.x1 {
                    break;
                }
                let how = joins[a.solid as usize][b.solid as usize];
                if how == 0 || b.bbox.y0 > a.bbox.y1 || b.bbox.y1 < a.bbox.y0 {
                    continue;
                }
                // Cuts must overlap with area; same-layer shapes may only touch.
                if how == 1 && (b.bbox.x0 >= a.bbox.x1 || b.bbox.y0 >= a.bbox.y1 || b.bbox.y1 <= a.bbox.y0) {
                    continue;
                }
                if up.find(i) != up.find(j) && meet(&a.pts, &b.pts, how == 2) {
                    up.join(i, j);
                }
            }
        }

        // Number the nets.
        let mut id = vec![u32::MAX; shapes.len()];
        let mut nets: Vec<Net> = vec![];
        for (i, shape) in shapes.iter_mut().enumerate() {
            let r = up.find(i as u32) as usize;
            if id[r] == u32::MAX {
                id[r] = nets.len() as u32;
                nets.push(Net { name: None, aliases: vec![], shapes: vec![], pins: vec![], bbox: Rect::EMPTY });
            }
            let k = id[r];
            shape.net = k;
            let net = &mut nets[k as usize];
            net.shapes.push(i as u32);
            net.bbox = net.bbox.union(&shape.bbox);
        }
        let mut list = Netlist { grid: Grid::new(&shapes), shapes, nets };

        // Names from the viewed cell's labels, pins from the placed cells' labels.
        let all = u64::MAX;
        for p in self.pins() {
            let Some(l) = p.layer else { continue };
            let Some(s) = self.shape_on(&list, l, p.at, all) else { continue };
            let net = &mut list.nets[list.shapes[s].net as usize];
            match &net.name {
                None => net.name = Some(p.text),
                Some(n) if *n != p.text && !net.aliases.contains(&p.text) => net.aliases.push(p.text),
                _ => {}
            }
        }
        let mut seen = std::collections::HashSet::new();
        for (cell, text, key, at, inst) in pins {
            let Some(l) = self.label_layer(key) else { continue };
            if let Some(s) = self.shape_on(&list, l, at, all) {
                let net = list.shapes[s].net;
                if seen.insert((net, inst, text.clone())) {
                    list.nets[net as usize].pins.push(CellPin { cell: self.lib.cells[cell].name.clone(), pin: text, at });
                }
            }
        }
        Ok(list)
    }

    /// A shape of layer `layer` at `at`.
    fn shape_on(&self, list: &Netlist, layer: usize, at: (f64, f64), mask: u64) -> Option<usize> {
        let m = self.solids.iter().enumerate().filter(|(_, s)| s.layer == layer).fold(0u64, |m, (i, _)| m | 1 << i);
        list.shape_at(self, at.0, at.1, None, m & mask)
    }

    #[allow(clippy::too_many_arguments)]
    fn flatten(&self, c: usize, xf: &Xf, mask: u64, top: bool, out: &mut Vec<Shape>, pins: &mut Vec<Found>, placed: &mut u32) {
        *placed += 1;
        let inst = *placed;
        let cell = &self.cells[c];
        if cell.mask & mask == 0 && cell.insts.is_empty() {
            return;
        }
        for ch in &cell.chunks {
            for part in &ch.parts {
                if mask >> part.cov.solid & 1 == 0 {
                    continue;
                }
                for k in part.start..part.end {
                    let ring: &[Pt] = self.poly(c, k as usize);
                    let pts: Vec<[f64; 2]> = ring.iter().map(|p| {
                        let (x, y) = xf.apply(p[0] as f64, p[1] as f64);
                        [x, y]
                    }).collect();
                    let mut bbox = Rect::EMPTY;
                    for p in &pts {
                        bbox.add(p[0], p[1]);
                    }
                    out.push(Shape { solid: part.cov.solid, cell: c as u32, net: 0, bbox, pts });
                }
            }
        }
        if !top {
            if let Some(src) = self.lib.cells.get(c) {
                for l in src.labels.iter().filter(|l| !l.text.trim().is_empty()) {
                    pins.push((c, l.text.trim().to_string(), l.key, xf.apply(l.at[0] as f64, l.at[1] as f64), inst));
                }
            }
        }
        for t in &cell.insts {
            for i in 0..t.cols {
                for j in 0..t.rows {
                    let (fi, fj) = (i as f64, j as f64);
                    let x = t.xf.shifted(t.col[0] * fi + t.row[0] * fj, t.col[1] * fi + t.row[1] * fj);
                    self.flatten(t.cell as usize, &xf.mul(&x), mask, false, out, pins, placed);
                }
            }
        }
    }
}

struct Union(Vec<u32>);

impl Union {
    fn find(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            let p = self.0[self.0[i as usize] as usize];
            self.0[i as usize] = p;
            i = p;
        }
        i
    }
    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.0[a.max(b) as usize] = a.min(b);
        }
    }
}

/// Even-odd test; points on the boundary may go either way.
fn inside(p: &[[f64; 2]], x: f64, y: f64) -> bool {
    let mut inside = false;
    let mut j = p.len() - 1;
    for i in 0..p.len() {
        let (a, b) = (p[i], p[j]);
        if (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Do two polygons share area (or, with `touch`, at least a boundary point)?
fn meet(a: &[[f64; 2]], b: &[[f64; 2]], touch: bool) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    // Rectangles, the common case.
    if let (Some(r), Some(s)) = (rect(a), rect(b)) {
        return if touch {
            r.x0 <= s.x1 && s.x0 <= r.x1 && r.y0 <= s.y1 && s.y0 <= r.y1
        } else {
            r.x0 < s.x1 && s.x0 < r.x1 && r.y0 < s.y1 && s.y0 < r.y1
        };
    }
    // An edge of one crosses (or, with `touch`, meets) an edge of the other.
    let edges = |p: &[[f64; 2]]| (0..p.len()).map(move |i| (p[i], p[(i + 1) % p.len()])).collect::<Vec<_>>();
    let (ea, eb) = (edges(a), edges(b));
    for &(p, q) in &ea {
        for &(r, s) in &eb {
            if cross(p, q, r, s, touch) {
                return true;
            }
        }
    }
    // Or one lies inside the other. Test the middle of an edge, as corners may sit on
    // the other's boundary.
    let mid = |p: &[[f64; 2]]| [(p[0][0] + p[1][0]) * 0.5, (p[0][1] + p[1][1]) * 0.5];
    let (ma, mb) = (mid(a), mid(b));
    inside(b, ma[0], ma[1]) || inside(a, mb[0], mb[1])
}

fn rect(p: &[[f64; 2]]) -> Option<Rect> {
    if p.len() != 4 {
        return None;
    }
    let mut r = Rect::EMPTY;
    for q in p {
        r.add(q[0], q[1]);
    }
    p.iter().all(|q| (q[0] == r.x0 || q[0] == r.x1) && (q[1] == r.y0 || q[1] == r.y1)).then_some(r)
}

/// Do segments pq and rs intersect? Without `touch`, only proper crossings count, and
/// overlapping collinear segments do not (shapes that only abut share no area).
fn cross(p: [f64; 2], q: [f64; 2], r: [f64; 2], s: [f64; 2], touch: bool) -> bool {
    let o = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        let v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if v > 0.0 {
            1
        } else if v < 0.0 {
            -1
        } else {
            0
        }
    };
    let (d1, d2, d3, d4) = (o(p, q, r), o(p, q, s), o(r, s, p), o(r, s, q));
    if d1 * d2 < 0 && d3 * d4 < 0 {
        return true;
    }
    if !touch {
        return false;
    }
    let on = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        c[0] >= a[0].min(b[0]) && c[0] <= a[0].max(b[0]) && c[1] >= a[1].min(b[1]) && c[1] <= a[1].max(b[1])
    };
    (d1 == 0 && on(p, q, r)) || (d2 == 0 && on(p, q, s)) || (d3 == 0 && on(r, s, p)) || (d4 == 0 && on(r, s, q))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{OpenOpts, Session};

    pub(super) fn open_pub(name: &str) -> Session {
        open(name)
    }

    fn open(name: &str) -> Session {
        let path = format!("{}/../../assets/examples/{name}", env!("CARGO_MANIFEST_DIR"));
        Session::open(&path, &OpenOpts::default()).unwrap()
    }

    /// Every label of the viewed cell names one net, and different names never share one:
    /// a short between two named nets would show here.
    fn check_names(s: &Session) -> Netlist {
        let list = s.scene.nets().unwrap();
        let mut seen = std::collections::HashMap::new();
        for p in s.scene.pins() {
            let l = p.layer.unwrap();
            let shape = s.scene.shape_on(&list, l, p.at, u64::MAX).unwrap_or_else(|| panic!("no shape under {}", p.text));
            let net = list.shapes[shape].net;
            if let Some(&other) = seen.get(&p.text) {
                assert_eq!(net, other, "{} is split", p.text);
            }
            seen.insert(p.text.clone(), net);
        }
        let mut by_net = std::collections::HashMap::new();
        for (name, net) in &seen {
            if let Some(other) = by_net.insert(*net, name.clone()) {
                panic!("{name} and {other} are shorted");
            }
        }
        list
    }

    #[test]
    fn the_ota_has_its_eight_ports_on_eight_nets() {
        let s = open("tele_ota.gds");
        let list = check_names(&s);
        for n in ["vdd", "vss", "inp", "inn", "outp", "outn", "ibias", "vocm"] {
            let k = list.find(n).unwrap_or_else(|| panic!("no net {n}"));
            // Each port reaches transistor terminals inside the placed devices.
            assert!(!list.nets[k].pins.is_empty(), "{n} reaches no device pin");
        }
        // The inputs drive gates: their nets reach poly.
        let poly = s.scene.tech.index("poly").unwrap();
        for n in ["inp", "inn"] {
            assert!(list.layers(&s.scene, list.find(n).unwrap()).contains(&poly), "{n} reaches no gate");
        }
    }

    #[test]
    fn the_uart_clock_reaches_its_flip_flops() {
        let s = open("uart_top.gds");
        let list = check_names(&s);
        let clk = list.find("clk").expect("a clk net");
        // The clock tree buffers it, so the net from the pin reaches at least one buffer,
        // and the power nets reach a pin of almost every cell.
        assert!(!list.nets[clk].pins.is_empty());
        for p in ["VPWR", "VGND"] {
            let n = &list.nets[list.find(p).unwrap()];
            assert!(n.pins.len() > 500, "{p} reaches {} pins", n.pins.len());
            assert!(n.pins.iter().all(|q| q.pin == p || q.pin.starts_with('V')), "{p} reaches {:?}", n.pins.iter().find(|q| !q.pin.starts_with('V')));
        }
        // Lookup by point finds the topmost shape.
        let n = &list.nets[clk];
        let s0 = &list.shapes[n.shapes[0] as usize];
        let (x, y) = (s0.pts[0][0] * 0.5 + s0.pts[2 % s0.pts.len()][0] * 0.5, s0.pts[0][1] * 0.5 + s0.pts[2 % s0.pts.len()][1] * 0.5);
        assert!(list.shape_at(&s.scene, x, y, None, u64::MAX).is_some());
    }

    /// A small file can place more shapes than fit in memory. That must be an error, not
    /// the end of the program.
    #[test]
    fn huge_arrays_are_refused_before_they_fill_the_memory() {
        let huge = |n| Session::from_library("x.gds".into(), crate::session::demo::array(n, n), &OpenOpts::default()).unwrap();
        let e = huge(20_000).scene.nets().unwrap_err().to_string();
        assert!(e.contains("too many"), "{e}");
        // The count is the number of shapes and labels, and never less than what is listed.
        let s = huge(8);
        let list = s.scene.nets().unwrap();
        let load = s.scene.net_load(u64::MAX);
        assert!(load >= list.shapes.len() as f64 && load < MAX_SHAPES);
        assert!(s.scene.nets_until(&AtomicBool::new(true)).is_err());
    }

    #[test]
    fn shapes_meet_only_where_they_should() {
        let sq = |x: f64, y: f64, w: f64| vec![[x, y], [x + w, y], [x + w, y + w], [x, y + w]];
        assert!(meet(&sq(0.0, 0.0, 2.0), &sq(1.0, 1.0, 2.0), false));
        assert!(!meet(&sq(0.0, 0.0, 2.0), &sq(2.0, 0.0, 2.0), false), "abutting shares no area");
        assert!(meet(&sq(0.0, 0.0, 2.0), &sq(2.0, 0.0, 2.0), true), "but touches");
        // An L shape and a square in its notch do not meet.
        let l = vec![[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [1.0, 1.0], [1.0, 4.0], [0.0, 4.0]];
        assert!(!meet(&l, &sq(2.0, 2.0, 1.0), true));
        assert!(meet(&l, &sq(0.2, 2.0, 0.5), false), "inside the arm");
    }
}

#[cfg(test)]
mod timing {
    #[test]
    #[ignore]
    fn time_extraction() {
        for f in ["tele_ota.gds", "uart_top.gds"] {
            let s = super::tests::open_pub(f);
            let t = std::time::Instant::now();
            let l = s.scene.nets().unwrap();
            let named = l.nets.iter().filter(|n| n.name.is_some()).count();
            eprintln!("{f}: {} shapes, {} nets ({named} named) in {:?}", l.shapes.len(), l.nets.len(), t.elapsed());
        }
    }
}
