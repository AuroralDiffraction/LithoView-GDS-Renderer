//! Layers that the user adds: a boolean formula over other layers, and a place in the stack.
//!
//! A formula reads from left to right, without brackets: `poly and active not nwell` is
//! `(poly AND active) NOT nwell`. Operands are layer ids, or GDS numbers such as `66/20`.
//! Another added layer can be an operand too, which replaces brackets.

use crate::devices::{elements, moved, whole, element, Code, DERIVED};
use crate::gds::{LayerKey, Library, PolySet};
use crate::geom::{Pt, Rect, Xf};
use crate::region::{Bvh, Region};
use crate::tech::{parse_key, Kind, Layer, Tech};
use anyhow::{bail, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;

/// GDS layer number that carries computed shapes of added layers; the datatype is the
/// index of the layer in the stack.
pub const CUSTOM: u16 = 65534;

/// Anchor that stands for the silicon surface instead of a layer.
pub const SILICON: &str = "silicon";

/// Formulas other than plain unions are computed on flattened shapes, up to this many.
const MAX_SHAPES: f64 = 3e6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Or,
    And,
    Not,
    Xor,
}
pub const OPS: [(Op, &str, &str); 4] = [
    (Op::Or, "or", "OR: either one"),
    (Op::And, "and", "AND: only where both are"),
    (Op::Not, "not", "NOT: cut this one out"),
    (Op::Xor, "xor", "XOR: where exactly one is"),
];
impl Op {
    pub fn word(self) -> &'static str {
        OPS.iter().find(|o| o.0 == self).unwrap().1
    }
}

/// `first`, then each step applied to the result so far.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Formula {
    pub first: String,
    pub steps: Vec<(Op, String)>,
}

impl Formula {
    pub fn of(first: &str) -> Formula {
        Formula { first: first.into(), steps: vec![] }
    }
    pub fn parse(s: &str) -> Result<Formula> {
        let spaced = s.replace('&', " and ").replace('|', " or ").replace('^', " xor ");
        let mut w = spaced.split_whitespace().peekable();
        let op = |t: &str| match t.to_lowercase().as_str() {
            "or" | "+" => Some(Op::Or),
            "and" | "*" => Some(Op::And),
            "not" | "-" | "minus" => Some(Op::Not),
            "xor" => Some(Op::Xor),
            _ => None,
        };
        let Some(first) = w.next().filter(|t| op(t).is_none()) else { bail!("the formula `{s}` must start with a layer, as in `poly and active not nwell`") };
        let mut f = Formula::of(first);
        while let Some(t) = w.next() {
            let Some(mut o) = op(t) else { bail!("expected and, or, not or xor before {t} in `{s}`") };
            if o == Op::And && w.peek().is_some_and(|t| t.eq_ignore_ascii_case("not")) {
                w.next();
                o = Op::Not;
            }
            let Some(l) = w.next().filter(|t| op(t).is_none()) else { bail!("`{s}` needs a layer after {t}") };
            f.steps.push((o, l.into()));
        }
        Ok(f)
    }
    pub fn operands(&self) -> impl Iterator<Item = &String> {
        std::iter::once(&self.first).chain(self.steps.iter().map(|s| &s.1))
    }
    fn union(&self) -> bool {
        self.steps.iter().all(|s| s.0 == Op::Or)
    }
}
impl fmt::Display for Formula {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.first)?;
        self.steps.iter().try_for_each(|(o, l)| write!(f, " {} {l}", o.word()))
    }
}
impl TryFrom<String> for Formula {
    type Error = anyhow::Error;
    fn try_from(s: String) -> Result<Formula> {
        Formula::parse(&s)
    }
}
impl From<Formula> for String {
    fn from(f: Formula) -> String {
        f.to_string()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    /// Its bottom is on top of the anchor.
    Above,
    /// Its bottom is at the height of the anchor's bottom.
    Level,
    /// Its top touches the anchor's bottom.
    Below,
}

/// Where an added layer sits, relative to another one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Place {
    pub side: Side,
    /// Layer id, or [`SILICON`].
    pub of: String,
}

impl Tech {
    /// A new added layer with default settings: a copy of the topmost used metal (or the first
    /// layer with shapes), on top of it, in a colour that is still free.
    pub fn new_custom(&self) -> Layer {
        let n = (1..).find(|n| self.index(&format!("custom{n}")).is_none()).unwrap();
        let used = |l: &&Layer| !l.gds.is_empty() && !l.kind.flat();
        let base = self.layers.iter().rev().filter(used).find(|l| l.kind == Kind::Metal).or_else(|| self.layers.iter().find(used));
        let of = base.map_or(SILICON.to_string(), |l| l.id.clone());
        let first = base.map(|l| l.id.clone()).or_else(|| self.layers.first().map(|l| l.id.clone())).unwrap_or_default();
        let taken: Vec<[u8; 3]> = (0..self.layers.len()).map(|i| self.rgb(i)).collect();
        let c = crate::palette::distinct(&taken);
        Layer {
            id: format!("custom{n}"),
            name: format!("Added layer {n}"),
            kind: Kind::Custom,
            thickness: 0.1,
            color: crate::palette::hex(c),
            gds: vec![],
            visible: true,
            opacity: 1.0,
            glass: Some(Kind::Custom.glass()),
            sidewall_deg: 0.0,
            etch_depth_um: None,
            formula: Some(Formula::of(&first)),
            place: Some(Place { side: Side::Above, of }),
        }
    }

    /// Moves added layers next to their anchors in the list, which is also the painting order.
    pub fn sort_customs(&mut self) {
        let (mut custom, mut rest): (Vec<Layer>, Vec<Layer>) = std::mem::take(&mut self.layers).into_iter().partition(|l| l.formula.is_some());
        while !custom.is_empty() {
            let at = |l: &Layer| {
                let p = l.place.as_ref()?;
                if p.of == SILICON {
                    let gate = rest.iter().position(|r| r.kind >= Kind::Poly && r.kind != Kind::Marker).unwrap_or(rest.len());
                    return Some(if p.side == Side::Below { 0 } else { gate });
                }
                let i = rest.iter().position(|r| r.id == p.of)?;
                Some(if p.side == Side::Below { i } else { i + 1 })
            };
            // One without an anchor in the list goes last; `validate` explains what is wrong.
            let (k, i) = custom.iter().enumerate().rev().find_map(|(k, l)| Some((k, at(l)?))).unwrap_or((0, rest.len()));
            let l = custom.remove(k);
            rest.insert(i, l);
        }
        self.layers = rest;
    }

    /// Checks formulas and anchors of the added layers.
    pub(crate) fn check_customs(&self) -> Result<()> {
        for l in &self.layers {
            let (f, p) = match (&l.formula, &l.place) {
                (None, None) if l.kind != Kind::Custom => continue,
                (Some(f), p) => (f, p),
                _ => bail!("added layer {} needs a formula, such as `poly and active`", l.name),
            };
            if !matches!(l.kind, Kind::Custom | Kind::Marker) {
                bail!("layer {} has a formula, so its kind must be custom, or marker for the top view only", l.name);
            }
            if l.id.is_empty() || l.id.contains(|c: char| c.is_whitespace() || c == '/') || l.id == SILICON {
                bail!("added layer {}: the id `{}` must be one word", l.name, l.id);
            }
            for o in f.operands() {
                if self.index(o).is_none() && parse_key(o).is_none_or(|_| !o.contains('/')) {
                    bail!("added layer {}: there is no layer {o} for its formula", l.name);
                }
            }
            match p {
                None if l.kind == Kind::Custom => bail!("added layer {} needs a place, such as above met1", l.name),
                Some(p) if p.of != SILICON && self.index(&p.of).is_none() => bail!("added layer {}: there is no layer {} to place it at", l.name, p.of),
                _ => {}
            }
        }
        let n = self.layers.len();
        for (what, next) in [
            ("formulas", &(|i: usize| self.layers[i].formula.iter().flat_map(|f| f.operands()).filter_map(|o| self.index(o)).collect()) as &dyn Fn(usize) -> Vec<usize>),
            ("places", &|i: usize| self.layers[i].place.iter().filter_map(|p| self.index(&p.of)).collect()),
        ] {
            // Remove layers that depend on nothing left; whatever remains is a circle.
            let mut left: Vec<usize> = (0..n).collect();
            loop {
                let before = left.len();
                let now = left.clone();
                left.retain(|&i| next(i).iter().any(|j| now.contains(j)));
                if left.is_empty() {
                    break;
                }
                if left.len() == before {
                    bail!("the {what} of these added layers refer to each other in a circle: {}", left.iter().map(|&i| self.layers[i].name.as_str()).collect::<Vec<_>>().join(", "));
                }
            }
        }
        Ok(())
    }

    /// Room that added layers need above and below a layer, or the silicon (`None`).
    pub(crate) fn room(&self, of: Option<usize>, depth: usize) -> (f64, f64) {
        let (mut up, mut down) = (0.0f64, 0.0f64);
        if depth > 32 {
            return (up, down);
        }
        let (id, t) = of.map_or((SILICON, 0.0), |i| (self.layers[i].id.as_str(), self.layers[i].thickness));
        for (i, l) in self.layers.iter().enumerate().filter(|(_, l)| l.kind == Kind::Custom) {
            let Some(p) = l.place.as_ref().filter(|p| p.of == id) else { continue };
            let (a, b) = self.room(Some(i), depth + 1);
            match p.side {
                Side::Above => up = up.max(l.thickness + a),
                Side::Level => (up, down) = (up.max(l.thickness + a - t), down.max(b)),
                Side::Below => down = down.max(l.thickness + b),
            }
        }
        (up, down)
    }

    /// GDS keys of an operand in a library that already has its device regions.
    fn keys_of(&self, operand: &str) -> Vec<LayerKey> {
        use Code::*;
        let Some(i) = self.index(operand) else { return parse_key(operand).into_iter().collect() };
        let codes: &[Code] = match operand {
            "n_sd" => &[NSd],
            "p_sd" => &[PSd],
            "n_tap" => &[NTap],
            "p_tap" => &[PTap],
            "undoped" => &[BareInP, BareInN],
            "n_channel" => &[NChannel],
            "p_channel" => &[PChannel],
            "mos_cap" => &[CapInP, CapInN],
            "gate_oxide" => &[NChannel, PChannel, CapInP, CapInN],
            "contact" => &[PolyContact],
            "pwell" => &[PWell],
            _ => &[],
        };
        let l = &self.layers[i];
        // The p-well is computed; its drawn mask, where there is one, lies inside it.
        let drawn = l.gds.iter().filter_map(|g| parse_key(g));
        let own = l.formula.as_ref().map(|_| (CUSTOM, i as u16));
        drawn.chain(codes.iter().map(|c| c.key())).chain(own).collect()
    }
}

/// Computes the shapes of the added layers and stores them in the library, under
/// [`CUSTOM`]. Unions keep the hierarchy; other formulas are computed for the whole of `top`
/// and stored there.
pub fn evaluate(lib: &mut Library, tech: &Tech, top: usize) -> Vec<String> {
    let mut notes = vec![];
    let mut todo: Vec<usize> = (0..tech.layers.len()).filter(|&i| tech.layers[i].formula.is_some()).collect();
    while !todo.is_empty() {
        // Operands first. `validate` has ruled out circles.
        let k = todo.iter().position(|&i| tech.layers[i].formula.as_ref().unwrap().operands().all(|o| !todo.iter().any(|&j| tech.layers[j].id == *o))).unwrap_or(0);
        let i = todo.remove(k);
        let l = &tech.layers[i];
        let f = l.formula.as_ref().unwrap();
        let key = (CUSTOM, i as u16);
        if f.union() {
            let keys: Vec<LayerKey> = f.operands().flat_map(|o| tech.keys_of(o)).collect();
            for c in &mut lib.cells {
                let mut s = PolySet { key, ..Default::default() };
                for t in c.sets.iter().filter(|t| keys.contains(&t.key)) {
                    (0..t.len()).for_each(|i| s.push(t.poly(i)));
                }
                if !s.is_empty() {
                    c.sets.push(Arc::new(s));
                }
            }
            continue;
        }
        let keys: Vec<Vec<LayerKey>> = f.operands().map(|o| tech.keys_of(o)).collect();
        let n: f64 = keys.iter().map(|k| flat_count(lib, top, k)).sum();
        if n > MAX_SHAPES {
            notes.push(format!("{} is not shown: its formula covers {:.1} million shapes here, the limit is {:.0} million. Open a smaller cell to see it.", l.name, n / 1e6, MAX_SHAPES / 1e6));
            continue;
        }
        let mut shapes = keys.par_iter().map(|k| flatten(lib, top, k)).collect::<Vec<_>>().into_iter();
        let mut r = shapes.next().unwrap();
        for ((op, _), b) in f.steps.iter().zip(shapes) {
            r = match op {
                Op::Or => {
                    r.extend(b);
                    r
                }
                Op::And => split(&r, &b).0,
                Op::Not => split(&r, &b).1,
                Op::Xor => {
                    let mut v = split(&r, &b).1;
                    v.extend(split(&b, &r).1);
                    v
                }
            };
        }
        let mut s = PolySet { key, ..Default::default() };
        r.iter().for_each(|p| s.push(p));
        if !s.is_empty() {
            lib.cells[top].sets.push(Arc::new(s));
        }
    }
    notes
}

fn flat_count(lib: &Library, top: usize, keys: &[LayerKey]) -> f64 {
    let mut n = vec![0.0; lib.cells.len()];
    for &c in &lib.order {
        let own: usize = lib.cells[c].sets.iter().filter(|s| keys.contains(&s.key)).map(|s| s.len()).sum();
        n[c] = own as f64 + lib.cells[c].refs.iter().map(|r| n[r.cell as usize] * r.cols as f64 * r.rows as f64).sum::<f64>();
    }
    n[top]
}

fn flatten(lib: &Library, top: usize, keys: &[LayerKey]) -> Vec<Vec<Pt>> {
    let mut has = vec![false; lib.cells.len()];
    for &c in &lib.order {
        has[c] = lib.cells[c].sets.iter().any(|s| keys.contains(&s.key)) || lib.cells[c].refs.iter().any(|r| has[r.cell as usize]);
    }
    fn go(lib: &Library, c: usize, xf: &Xf, keys: &[LayerKey], has: &[bool], out: &mut Vec<Vec<Pt>>) {
        for s in lib.cells[c].sets.iter().filter(|s| keys.contains(&s.key)) {
            out.extend((0..s.len()).map(|i| moved(s.poly(i), xf)));
        }
        for r in lib.cells[c].refs.iter().filter(|r| has[r.cell as usize]) {
            for (i, j) in (0..r.cols).flat_map(|i| (0..r.rows).map(move |j| (i, j))) {
                go(lib, r.cell as usize, &xf.mul(&element(r, i as i64, j as i64)), keys, has, out);
            }
        }
    }
    let mut out = vec![];
    go(lib, top, &Xf::ID, keys, &has, &mut out);
    out
}

/// The parts of `a` inside and outside `b`. Touching shapes of `a` are handled together, so
/// that no seams appear.
fn split(a: &[Vec<Pt>], b: &[Vec<Pt>]) -> (Vec<Vec<Pt>>, Vec<Vec<Pt>>) {
    let boxes = |v: &[Vec<Pt>]| -> Vec<Rect> { v.iter().map(|p| Rect::of_points(p)).collect() };
    let tree = |v: &[Rect]| Bvh::new(v.iter().enumerate().map(|(i, b)| (*b, i as u32)));
    let (ba, bb) = (boxes(a), boxes(b));
    let (ta, tb) = (tree(&ba), tree(&bb));
    let mut seen = vec![false; a.len()];
    let mut groups: Vec<Vec<u32>> = vec![];
    for i in 0..a.len() {
        if std::mem::replace(&mut seen[i], true) {
            continue;
        }
        let mut g = vec![i as u32];
        let mut k = 0;
        while k < g.len() {
            ta.query(&ba[g[k] as usize], |j, _| {
                if !std::mem::replace(&mut seen[j as usize], true) {
                    g.push(j);
                }
            });
            k += 1;
        }
        groups.push(g);
    }
    let parts: Vec<_> = groups
        .par_iter()
        .with_min_len(16)
        .map(|g| {
            let mut near: Vec<u32> = vec![];
            g.iter().for_each(|&i| tb.query(&ba[i as usize], |j, _| near.push(j)));
            near.sort_unstable();
            near.dedup();
            let by: Vec<Vec<Pt>> = near.iter().map(|&j| b[j as usize].clone()).collect();
            let (x, y) = Region::union(g.iter().map(|&i| &a[i as usize][..])).split(&by);
            (x.simple(), y.simple())
        })
        .collect();
    let mut out = (vec![], vec![]);
    for (x, y) in parts {
        out.0.extend(x);
        out.1.extend(y);
    }
    out
}

/// Layers below which a point query descends, used by [`crate::identify`].
pub(crate) fn array_hits(r: &crate::gds::Ref, child: &Rect, x: f64, y: f64, f: &mut dyn FnMut(Xf)) {
    let q = Rect { x0: x - 0.01, y0: y - 0.01, x1: x + 0.01, y1: y + 0.01 };
    elements(r, child, &q, whole(r), &mut |i, j| f(element(r, i as i64, j as i64)));
}

/// Is this a number that LithoView uses for computed shapes?
pub fn computed(k: LayerKey) -> bool {
    k.0 == DERIVED || k.0 == CUSTOM
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gds::{Cell, Ref};
    use crate::section::cut;
    use crate::session::{demo, OpenOpts, Session};

    fn add(s: &mut Session, id: &str, f: &str, side: Side, of: &str) -> Result<()> {
        let mut t = s.scene.tech.clone();
        let mut l = t.new_custom();
        (l.id, l.name) = (id.into(), id.into());
        l.formula = Some(Formula::parse(f)?);
        l.place = Some(Place { side, of: of.into() });
        t.layers.push(l);
        t.sort_customs();
        s.set_tech(t)
    }
    fn area(s: &Session, id: &str) -> f64 {
        let i = s.scene.tech.index(id).unwrap();
        s.scene.top_cell().cov.iter().filter(|c| s.scene.solids[c.solid as usize].layer == i).map(|c| c.area).sum()
    }

    #[test]
    fn formulas_read_left_to_right() {
        for (a, b) in [("poly and active", "poly and active"), ("poly & 65/20 - nwell", "poly and 65/20 not nwell"), ("a and not b | c ^ d", "a not b or c xor d"), ("a", "a")] {
            assert_eq!(Formula::parse(a).unwrap().to_string(), b);
        }
        for bad in ["", "not poly", "poly active", "poly and", "poly and or b"] {
            assert!(Formula::parse(bad).is_err(), "{bad}");
        }
    }

    /// All four operations, with operands in different cells and an array.
    #[test]
    fn booleans_cross_the_hierarchy() {
        let mut leaf = Cell { name: "LEAF".into(), ..Default::default() };
        leaf.add_rect((68, 20), 0, 0, 100, 100);
        let mut top = Cell { name: "TOP".into(), ..Default::default() };
        top.refs.push(Ref { cols: 10, rows: 1, col: [200.0, 0.0], row: [0.0; 2], ..Ref::single(0, Xf::ID) });
        top.add_rect((69, 20), 0, 50, 2000, 150);
        let lib = Library::from_cells("T", vec![leaf, top]).unwrap();
        let mut s = Session::from_library("t.gds".into(), lib, &OpenOpts { tech: Some("sky130".into()), ..Default::default() }).unwrap();
        let (a, b, both) = (10.0 * 1e4, 2000.0 * 100.0, 10.0 * 5e3);
        for (id, f, want) in [
            ("x_and", "met1 and met2", both),
            ("x_not", "met1 not met2", a - both),
            ("x_xor", "met1 xor 69/20", a + b - 2.0 * both),
            // An added layer as an operand; its name sorts first, its value is needed first.
            ("a_nested", "met2 not x_and", b - both),
        ] {
            add(&mut s, id, f, Side::Above, "met2").unwrap();
            assert_eq!(area(&s, id), want, "{f}");
        }
        add(&mut s, "x_or", "met1 or met2", Side::Above, "met2").unwrap();
        assert_eq!(area(&s, "x_or"), a + b, "a union keeps the drawn shapes");
    }

    #[test]
    fn places_and_heights() {
        let mut s = Session::from_library("d.gds".into(), demo::array(16, 16), &OpenOpts::default()).unwrap();
        add(&mut s, "gate", "poly and active", Side::Above, "poly").unwrap();
        add(&mut s, "cap", "met1", Side::Above, "met1").unwrap();
        add(&mut s, "cap2", "cap", Side::Above, "cap").unwrap();
        add(&mut s, "under", "met2", Side::Below, "met2").unwrap();
        add(&mut s, "twin", "met1", Side::Level, "met1").unwrap();
        // Thick added layers push the metals above them up instead of running into them.
        for id in ["cap", "cap2", "under"] {
            s.set_thickness(id, 0.9).unwrap();
        }
        let z = |id: &str| {
            let i = s.scene.tech.index(id).unwrap();
            let q = s.scene.solids.iter().find(|q| q.layer == i).unwrap();
            (q.z0, q.z1)
        };
        assert_eq!(z("gate").0, z("poly").1);
        assert_eq!((z("cap").0, z("cap2").0), (z("met1").1, z("cap").1));
        assert_eq!((z("under").1, z("twin").0), (z("met2").0, z("met1").0));
        assert!(z("under").0 > z("cap2").1, "{:?} {:?}", z("under"), z("cap2"));
        // The section shows it over the channel only.
        let c = cut(&s.scene, (0.0, 700.0), (1380.0, 700.0), u64::MAX, None);
        let g: Vec<_> = c.slabs.iter().filter(|b| b.layer == "gate").collect();
        assert!(g.len() == 1 && (g[0].t0 - 0.615).abs() < 1e-6 && (g[0].t1 - 0.765).abs() < 1e-6, "{g:?}");
        // It survives saving, loading and a change of the layer assignment.
        let t: Tech = serde_json::from_str(&serde_json::to_string(&s.scene.tech.portable()).unwrap()).unwrap();
        t.validate().unwrap();
        assert_eq!(t.layers[t.index("gate").unwrap()].formula.as_ref().unwrap().to_string(), "poly and active");
        let some = |v: &str| Some(v.to_string());
        s.remap(&[((65, 20), some("active")), ((66, 20), some("poly")), ((68, 20), some("met1")), ((69, 20), some("met2")), ((72, 20), some("met8"))]).unwrap();
        assert!(s.scene.tech.index("gate").is_some() && s.scene.tech.index("met8").is_some());
    }

    #[test]
    fn mistakes_are_explained() {
        let mut s = Session::from_library("d.gds".into(), demo::array(4, 4), &OpenOpts::default()).unwrap();
        let e = |r: Result<()>| r.unwrap_err().to_string();
        assert!(e(add(&mut s, "x", "poly and nothing", Side::Above, "poly")).contains("no layer nothing"));
        assert!(e(add(&mut s, "x", "poly", Side::Above, "nothing")).contains("no layer nothing"));
        assert!(e(add(&mut s, "x", "poly and x", Side::Above, "poly")).contains("circle"));
        assert!(e(add(&mut s, "x", "poly", Side::Above, "x")).contains("circle"));
    }
}
