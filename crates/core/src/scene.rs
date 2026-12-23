//! Render hierarchy. Each library cell becomes one [`SCell`], however often it is
//! placed. A cell holds its own polygons, grouped into small spatial *chunks*, and a
//! bounding volume tree over its placements. Chunks, tree nodes and cells all store
//! per-layer *coverage* (bounding box and drawn area), so a subtree that is only a few
//! pixels wide can be drawn as shaded boxes without visiting its contents.

use crate::gds::Library;
use crate::geom::{point_in_poly, Pt, Rect, Xf};
use crate::devices::{derive, Doping, CODES, DERIVED, Effort, FULL};
use crate::tech::{Kind, Part as Role, Solid, Tech, MAX_SOLIDS};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;

/// Polygons per chunk: the unit of culling, meshing and GPU upload.
pub const CHUNK_POLYS: usize = 512;
const LEAF_INSTS: usize = 8;

/// Drawn area and extent of one solid inside some subtree.
#[derive(Clone, Copy, Debug)]
pub struct Cov {
    pub solid: u16,
    pub bbox: Rect,
    /// Sum of polygon areas; overlaps count twice.
    pub area: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct PolyRef {
    pub set: u16,
    pub idx: u32,
}

/// The polygons of one solid inside a chunk.
#[derive(Clone, Debug)]
pub struct Part {
    pub cov: Cov,
    /// Range in [`SCell::polys`].
    pub start: u32,
    pub end: u32,
}

#[derive(Clone, Debug)]
pub struct Chunk {
    pub bbox: Rect,
    pub mask: u64,
    /// Conductors first, then contacts and vias, so a coarse level can drop the cuts.
    pub parts: Vec<Part>,
}

impl Chunk {
    pub fn polys(&self) -> u32 {
        self.parts.last().map_or(0, |p| p.end) - self.parts.first().map_or(0, |p| p.start)
    }
}

#[derive(Clone, Debug)]
pub struct Inst {
    pub cell: u32,
    pub xf: Xf,
    pub cols: u32,
    pub rows: u32,
    pub col: [f64; 2],
    pub row: [f64; 2],
    /// Extent of the whole array in the parent.
    pub bbox: Rect,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub bbox: Rect,
    pub mask: u64,
    /// Range in [`SCell::insts`].
    pub start: u32,
    pub end: u32,
    /// Index of the left child; the right child follows it. Zero marks a leaf.
    pub child: u32,
    pub cov: Vec<Cov>,
}

#[derive(Clone, Debug)]
pub struct SCell {
    pub bbox: Rect,
    pub mask: u64,
    /// Polygon count if the cell were flattened.
    pub flat: f64,
    pub polys: Vec<PolyRef>,
    pub chunks: Vec<Chunk>,
    pub insts: Vec<Inst>,
    /// Root first; empty when there are no placements.
    pub nodes: Vec<Node>,
    pub cov: Vec<Cov>,
}

/// Depth of the silicon below the surface when the die is not drawn to scale, as a share
/// of the layout size.
pub const THIN_DIE: f64 = 0.04;

/// Exploded view: colour and opacity of contacts and vias, which become thin connectors
/// between the layers they join. Faint, so that the metals lead.
pub const CONNECTOR: [u8; 3] = [154, 163, 173];
pub const CONNECTOR_ALPHA: f32 = 0.35;

/// Exploded view: the plane under one rising group of layers.
#[derive(Clone, Debug)]
pub struct Plane {
    pub lift: crate::tech::Lift,
    pub name: String,
    /// Layer id or a short word, for narrow spaces.
    pub short: String,
    /// Height of its bottom, um.
    pub z: f64,
}

#[derive(Clone)]
pub struct Scene {
    pub lib: Arc<Library>,
    pub tech: Tech,
    pub solids: Vec<Solid>,
    /// Exploded view: spread of the layers above the silicon as a share of the layout's
    /// larger side; 1 spreads them over that height. 0 is the real stack. Takes effect on
    /// [`restack`](Scene::restack).
    pub explode: f64,
    /// Shared, so that copies for background work cost no memory.
    pub cells: Arc<Vec<SCell>>,
    pub top: usize,
    /// Bodies that are cuts (contacts and vias).
    pub cuts: u64,
    /// Type of active silicon without implant shapes.
    pub doping: Doping,
    pub notes: Vec<String>,
}

impl Scene {
    /// Derives the device regions below `top` and prepares the result for rendering.
    /// `lib` is the file as drawn; the scene holds its own version of the hierarchy.
    pub fn build(lib: &Library, tech: Tech, top: usize) -> Scene {
        Scene::build_until(lib, tech, top, &AtomicBool::new(false), FULL, None).expect("not stopped")
    }

    /// [`Scene::build`] that gives up soon after `stop` is set, and that leaves out device
    /// regions if they take more than `max`. `frame`: see [`derive`].
    pub fn build_until(lib: &Library, tech: Tech, top: usize, stop: &AtomicBool, max: Effort, frame: Option<Rect>) -> Option<Scene> {
        let (mut lib, mut notes) = derive(lib, &tech, top, stop, max, frame);
        if stop.load(Relaxed) {
            return None;
        }
        let top = lib.tops[0];
        notes.extend(crate::custom::evaluate(&mut lib, &tech, top));
        let lib = Arc::new(lib);
        let has = |id: &str| lib.layer_counts().keys().any(|k| tech.lookup(*k).is_some_and(|l| tech.layers[l].id == id));
        let doping = Doping::of(&tech, has("nimplant"), has("pimplant"));
        let solids = tech.solids();
        assert!(solids.len() <= MAX_SOLIDS);
        // Default body of each layer, and the alternatives that land on another layer.
        let mut default = vec![0u16; tech.layers.len()];
        let mut alts: Vec<Vec<(u16, usize)>> = vec![vec![]; tech.layers.len()];
        for (i, s) in solids.iter().enumerate().filter(|(_, s)| s.part == Role::Body) {
            match s.lands_on {
                None => default[s.layer] = i as u16,
                // The device pass has already sorted the contacts.
                Some(_) if tech.layers[s.layer].kind == Kind::Contact => {}
                Some(on) => alts[s.layer].push((i as u16, on)),
            }
        }
        let cuts = solids
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(tech.layers[s.layer].kind, Kind::Contact | Kind::Via))
            .fold(0u64, |m, (i, _)| m | 1 << i);
        let map: HashMap<_, _> =
            lib.layer_counts().keys().filter_map(|k| tech.lookup(*k).map(|l| (*k, l))).collect();

        let regions: Vec<Vec<u16>> = CODES.iter().map(|c| Tech::region_solids(&solids, &tech, *c)).collect();

        let mut cells: Vec<SCell> =
            (0..lib.cells.len()).into_par_iter().map(|c| own_geometry(&lib, c, &map, &default, &alts, &regions, cuts)).collect();
        for &c in &lib.order {
            let insts: Vec<Inst> = lib.cells[c]
                .refs
                .iter()
                .filter_map(|r| {
                    let child = &cells[r.cell as usize];
                    (child.mask != 0).then(|| Inst {
                        cell: r.cell,
                        xf: r.xf,
                        cols: r.cols,
                        rows: r.rows,
                        col: r.col,
                        row: r.row,
                        bbox: array_rect(&r.xf.rect(&child.bbox), r.col, r.row, (0, r.cols), (0, r.rows)),
                    })
                })
                .collect();
            let (insts, nodes) = build_tree(insts, &cells);
            let flat: f64 =
                insts.iter().map(|t| cells[t.cell as usize].flat * t.cols as f64 * t.rows as f64).sum();
            let sc = &mut cells[c];
            sc.flat += flat;
            if let Some(root) = nodes.first() {
                sc.bbox = sc.bbox.union(&root.bbox);
                sc.mask |= root.mask;
                for k in &root.cov {
                    merge(&mut sc.cov, k);
                }
            }
            sc.insts = insts;
            sc.nodes = nodes;
        }
        Some(Scene { lib, tech, solids, explode: 0.0, cells: Arc::new(cells), top, cuts, doping, notes })
    }

    /// Applies new thicknesses. Geometry is stored without heights, so this is instant.
    pub fn restack(&mut self) {
        let e = self.extent();
        let spread = self.explode * e.w().max(e.h()) * self.dbu();
        self.solids = self.tech.explode(self.tech.solids(), spread);
    }

    /// Bit mask of the solids whose layers are visible. `flat` includes 2D-only markers.
    pub fn visible_mask(&self, flat: bool) -> u64 {
        self.solids.iter().enumerate().fold(0, |m, (i, s)| {
            let l = &self.tech.layers[s.layer];
            if l.visible && l.kind.shown(flat) && (!flat || s.part == Role::Body) {
                m | 1 << i
            } else {
                m
            }
        })
    }

    pub fn top_cell(&self) -> &SCell {
        &self.cells[self.top]
    }
    /// Extent of the top cell in dbu. Never empty.
    pub fn extent(&self) -> Rect {
        let b = self.top_cell().bbox;
        if b.is_empty() {
            Rect::new(0.0, 0.0, 1000.0, 1000.0)
        } else {
            b
        }
    }
    /// Height range of the given solids where the top cell uses them, plus substrate.
    pub fn z_range(&self, mask: u64) -> (f64, f64) {
        let (mut lo, mut hi) = (-self.tech.sti(), 0.1f64);
        for (i, s) in self.solids.iter().enumerate().filter(|(_, s)| s.z1 > s.z0) {
            if (mask & self.top_cell().mask) >> i & 1 == 1 {
                lo = lo.min(s.z0);
                hi = hi.max(s.z1);
            }
        }
        (lo - self.tech.substrate, hi)
    }
    /// Exploded view: is this layer drawn as faint connectors (contacts and vias)?
    pub fn connector(&self, layer: usize) -> bool {
        self.explode.is_finite() && self.explode > 0.0 && matches!(self.tech.layers[layer].kind, crate::tech::Kind::Contact | crate::tech::Kind::Via)
    }
    /// Colour of a layer in 3D views and sections: connectors are grey when exploded.
    pub fn rgb3(&self, layer: usize) -> [u8; 3] {
        if self.connector(layer) {
            CONNECTOR
        } else {
            self.tech.rgb(layer)
        }
    }
    /// Opacity of a layer in 3D views: connectors are faint when exploded.
    pub fn alpha3(&self, layer: usize, translucent: bool) -> f32 {
        if self.connector(layer) {
            CONNECTOR_ALPHA
        } else {
            self.tech.alpha_in(layer, translucent)
        }
    }

    /// Exploded view: one plane per rising group, at the bottom of its bodies, in um and
    /// from the bottom up, for groups with solids in `mask`. Empty when not exploded.
    pub fn layer_planes(&self, mask: u64) -> Vec<Plane> {
        use crate::tech::Lift;
        if !self.explode.is_finite() || self.explode <= 0.0 {
            return vec![];
        }
        // Only layers that the open cell uses.
        let mask = mask & self.top_cell().mask;
        let mut out: Vec<Plane> = vec![];
        for (i, s) in self.solids.iter().enumerate() {
            let Some(g) = self.tech.lift(s.layer) else { continue };
            if mask >> i & 1 == 0 || s.z1 <= s.z0 {
                continue;
            }
            match out.iter_mut().find(|p| p.lift == g) {
                Some(p) => p.z = p.z.min(s.z0),
                None => {
                    let (name, short) = match g {
                        Lift::Wells => ("Wells".to_string(), "wells".to_string()),
                        Lift::Devices => ("Transistors (poly, diffusion, taps)".to_string(), "devices".to_string()),
                        Lift::Layer(l) => (self.tech.layers[l].name.clone(), self.tech.layers[l].id.clone()),
                    };
                    out.push(Plane { lift: g, name, short, z: s.z0 });
                }
            }
        }
        out.sort_by(|a, b| a.z.total_cmp(&b.z));
        out
    }
    /// Height of the back of the die in view units. Silicon down to the bottom of
    /// `z_range` follows the vertical exaggeration; the bulk below it is drawn true to size,
    /// so a thick die does not dwarf an exaggerated stack. Never above `z_range`.
    pub fn die_bottom(&self, mask: u64, z_scale: f64) -> f64 {
        let lo = self.z_range(mask).0;
        lo * z_scale - (self.die_depth() + lo).max(0.0)
    }
    /// Silicon drawn from the surface down, um: the die thickness when it is to scale,
    /// otherwise a slab of [`THIN_DIE`] of the layout size, never more than the die.
    pub fn die_depth(&self) -> f64 {
        if self.tech.die_to_scale {
            return self.tech.die_thickness;
        }
        let e = self.extent();
        let size = e.w().max(e.h()) * self.dbu();
        (THIN_DIE * size).max(1.0).min(self.tech.die_thickness)
    }
    pub fn dbu(&self) -> f64 {
        self.lib.dbu_um
    }
    #[inline]
    pub fn poly(&self, cell: usize, i: usize) -> &[Pt] {
        let r = self.cells[cell].polys[i];
        self.lib.cells[cell].sets[r.set as usize].poly(r.idx as usize)
    }
}

pub fn array_rect(b: &Rect, col: [f64; 2], row: [f64; 2], c: (u32, u32), r: (u32, u32)) -> Rect {
    let mut out = Rect::EMPTY;
    for i in [c.0, c.1 - 1] {
        for j in [r.0, r.1 - 1] {
            let (dx, dy) =
                (col[0] * i as f64 + row[0] * j as f64, col[1] * i as f64 + row[1] * j as f64);
            out = out.union(&Rect { x0: b.x0 + dx, y0: b.y0 + dy, x1: b.x1 + dx, y1: b.y1 + dy });
        }
    }
    out
}

fn merge(into: &mut Vec<Cov>, k: &Cov) {
    match into.iter_mut().find(|c| c.solid == k.solid) {
        Some(c) => {
            c.bbox = c.bbox.union(&k.bbox);
            c.area += k.area;
        }
        None => into.push(*k),
    }
}

fn own_geometry(
    lib: &Library,
    c: usize,
    map: &HashMap<(u16, u16), usize>,
    default: &[u16],
    alts: &[Vec<(u16, usize)>],
    regions: &[Vec<u16>],
    cuts: u64,
) -> SCell {
    struct Item {
        solid: u16,
        r: PolyRef,
        bbox: Rect,
        area: f64,
    }
    let cell = &lib.cells[c];
    let mut items = Vec::new();
    let mut grids: HashMap<usize, Grid> = HashMap::new();
    for (si, set) in cell.sets.iter().enumerate() {
        if set.key.0 == DERIVED {
            for i in 0..set.len() {
                let p = set.poly(i);
                let (bbox, area) = (Rect::of_points(p), crate::geom::signed_area2(p).abs() * 0.5);
                let r = PolyRef { set: si as u16, idx: i as u32 };
                items.extend(regions[set.key.1 as usize].iter().map(|&solid| Item { solid, r, bbox, area }));
            }
            continue;
        }
        let Some(&layer) = map.get(&set.key) else { continue };
        for (_, on) in &alts[layer] {
            grids.entry(*on).or_insert_with(|| Grid::new(lib, c, map, *on));
        }
        for i in 0..set.len() {
            let p = set.poly(i);
            let bbox = Rect::of_points(p);
            let (x, y) = bbox.center();
            let solid = alts[layer]
                .iter()
                .find(|(_, on)| grids[on].hit(lib, c, x, y))
                .map_or(default[layer], |a| a.0);
            items.push(Item {
                solid,
                r: PolyRef { set: si as u16, idx: i as u32 },
                bbox,
                area: crate::geom::signed_area2(p).abs() * 0.5,
            });
        }
    }
    // Median splits give compact chunks even for flat layouts.
    let mut ranges = vec![(0, items.len())];
    let mut done = Vec::new();
    while let Some((a, b)) = ranges.pop() {
        if b - a <= CHUNK_POLYS {
            if b > a {
                done.push((a, b));
            }
            continue;
        }
        let m = (a + b) / 2;
        split(&mut items[a..b], m - a, |t| t.bbox);
        ranges.push((m, b));
        ranges.push((a, m));
    }
    let mut out =
        SCell { bbox: Rect::EMPTY, mask: 0, flat: items.len() as f64, polys: vec![], chunks: vec![], insts: vec![], nodes: vec![], cov: vec![] };
    out.polys.reserve_exact(items.len());
    for (a, b) in done {
        let it = &mut items[a..b];
        it.sort_by_key(|t| (cuts >> t.solid & 1, t.solid));
        let mut ch = Chunk { bbox: Rect::EMPTY, mask: 0, parts: vec![] };
        for t in it.iter() {
            let i = out.polys.len() as u32;
            out.polys.push(t.r);
            ch.bbox = ch.bbox.union(&t.bbox);
            ch.mask |= 1 << t.solid;
            match ch.parts.last_mut() {
                Some(p) if p.cov.solid == t.solid => {
                    p.end = i + 1;
                    p.cov.bbox = p.cov.bbox.union(&t.bbox);
                    p.cov.area += t.area;
                }
                _ => ch.parts.push(Part {
                    cov: Cov { solid: t.solid, bbox: t.bbox, area: t.area },
                    start: i,
                    end: i + 1,
                }),
            }
        }
        out.bbox = out.bbox.union(&ch.bbox);
        out.mask |= ch.mask;
        for p in &ch.parts {
            merge(&mut out.cov, &p.cov);
        }
        out.chunks.push(ch);
    }
    out
}

/// Partially sorts `v` around index `m` along the axis with the larger centre spread.
fn split<T>(v: &mut [T], m: usize, bbox: impl Fn(&T) -> Rect) {
    let mut r = Rect::EMPTY;
    for t in v.iter() {
        let (x, y) = bbox(t).center();
        r.add(x, y);
    }
    let wide = r.w() >= r.h();
    let key = |t: &T| {
        let c = bbox(t).center();
        if wide {
            c.0
        } else {
            c.1
        }
    };
    v.select_nth_unstable_by(m, |a, b| key(a).total_cmp(&key(b)));
}

fn build_tree(mut insts: Vec<Inst>, cells: &[SCell]) -> (Vec<Inst>, Vec<Node>) {
    if insts.is_empty() {
        return (insts, vec![]);
    }
    let mut nodes = vec![Node { bbox: Rect::EMPTY, mask: 0, start: 0, end: insts.len() as u32, child: 0, cov: vec![] }];
    let mut i = 0;
    while i < nodes.len() {
        let (a, b) = (nodes[i].start as usize, nodes[i].end as usize);
        if b - a > LEAF_INSTS {
            let m = (a + b) / 2;
            split(&mut insts[a..b], m - a, |t| t.bbox);
            nodes[i].child = nodes.len() as u32;
            for (s, e) in [(a, m), (m, b)] {
                nodes.push(Node { bbox: Rect::EMPTY, mask: 0, start: s as u32, end: e as u32, child: 0, cov: vec![] });
            }
        }
        i += 1;
    }
    // Children have larger indices than their parents, so a reverse pass is bottom-up.
    for i in (0..nodes.len()).rev() {
        let (mut bbox, mut mask, mut cov) = (Rect::EMPTY, 0, Vec::new());
        if nodes[i].child != 0 {
            let c = nodes[i].child as usize;
            for n in &nodes[c..c + 2] {
                bbox = bbox.union(&n.bbox);
                mask |= n.mask;
                n.cov.iter().for_each(|k| merge(&mut cov, k));
            }
        } else {
            for t in &insts[nodes[i].start as usize..nodes[i].end as usize] {
                let child = &cells[t.cell as usize];
                bbox = bbox.union(&t.bbox);
                mask |= child.mask;
                let k = t.xf.det().abs() * t.cols as f64 * t.rows as f64;
                for c in &child.cov {
                    let b = array_rect(&t.xf.rect(&c.bbox), t.col, t.row, (0, t.cols), (0, t.rows));
                    merge(&mut cov, &Cov { solid: c.solid, bbox: b, area: c.area * k });
                }
            }
        }
        cov.shrink_to_fit();
        (nodes[i].bbox, nodes[i].mask, nodes[i].cov) = (bbox, mask, cov);
    }
    (insts, nodes)
}

/// Uniform grid over one layer of one cell, used to see what a contact lands on.
struct Grid {
    cells: HashMap<(i64, i64), Vec<(u16, u32)>>,
    pitch: f64,
}

impl Grid {
    fn new(lib: &Library, c: usize, map: &HashMap<(u16, u16), usize>, layer: usize) -> Grid {
        let sets: Vec<_> =
            lib.cells[c].sets.iter().enumerate().filter(|(_, s)| map.get(&s.key) == Some(&layer)).collect();
        let n: usize = sets.iter().map(|s| s.1.len()).sum();
        let ext = sets.iter().fold(Rect::EMPTY, |r, s| r.union(&Rect::of_points(&s.1.pts)));
        let pitch = if n == 0 { 1.0 } else { (ext.w().max(ext.h()) / (n as f64).sqrt().clamp(1.0, 512.0)).max(1.0) };
        let mut g = Grid { cells: HashMap::new(), pitch };
        for (si, s) in sets {
            for i in 0..s.len() {
                let b = Rect::of_points(s.poly(i));
                for x in g.at(b.x0)..=g.at(b.x1) {
                    for y in g.at(b.y0)..=g.at(b.y1) {
                        g.cells.entry((x, y)).or_default().push((si as u16, i as u32));
                    }
                }
            }
        }
        g
    }
    fn at(&self, v: f64) -> i64 {
        (v / self.pitch).floor() as i64
    }
    fn hit(&self, lib: &Library, c: usize, x: f64, y: f64) -> bool {
        self.cells
            .get(&(self.at(x), self.at(y)))
            .is_some_and(|v| v.iter().any(|(s, i)| point_in_poly(lib.cells[c].sets[*s as usize].poly(*i as usize), x, y)))
    }
}
