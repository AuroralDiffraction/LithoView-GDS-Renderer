//! A window of a layout as a small library of its own, for previews: the cost depends on what
//! is in the window, not on the size of the layout.

use crate::devices::{Effort, elements_while, extents, whole, element};
use crate::gds::{Cell, LayerKey, Library, PolySet};
use crate::geom::{Rect, Xf};
use crate::tech::{Kind, Tech};
use crate::scene::Scene;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Finds shapes by place without expanding the hierarchy.
pub struct Cropper {
    pub lib: Arc<Library>,
    /// Extent of each cell with everything in it.
    ext: Vec<Rect>,
    /// Extent of each layer in the whole cell.
    layers: Vec<(LayerKey, Rect)>,
    pub top: usize,
}

struct Walk<'a> {
    c: &'a Cropper,
    win: Rect,
    want: &'a dyn Fn(LayerKey) -> bool,
    out: HashMap<LayerKey, PolySet>,
    /// Steps left before the window counts as too full.
    left: usize,
}

impl Walk<'_> {
    fn go(&mut self, c: usize, xf: &Xf) -> bool {
        let q = xf.inv().rect(&self.win);
        let cell = &self.c.lib.cells[c];
        for s in cell.sets.iter().filter(|s| (self.want)(s.key)) {
            for p in (0..s.len()).map(|i| s.poly(i)).filter(|p| Rect::of_points(p).overlaps(&q)) {
                if self.left < p.len() + 4 {
                    return false;
                }
                self.left -= p.len() + 4;
                let moved = crate::devices::moved(p, xf);
                self.out.entry(s.key).or_insert_with(|| PolySet { key: s.key, ..Default::default() }).push(&moved);
            }
        }
        cell.refs.iter().all(|r| {
            let ch = r.cell as usize;
            let b = self.c.ext[ch];
            b.is_empty()
                || elements_while(r, &b, &q, whole(r), &mut |i, j| {
                    self.left = self.left.saturating_sub(1);
                    self.left > 0 && self.go(ch, &xf.mul(&element(r, i as i64, j as i64)))
                })
        })
    }
}

impl Cropper {
    pub fn new(lib: Arc<Library>, top: usize) -> Cropper {
        let keys: Vec<LayerKey> = lib.layer_counts().into_keys().collect();
        let layers = keys.into_par_iter().map(|k| (k, extents(&lib, |l| l == k)[top])).collect();
        Cropper { ext: extents(&lib, |_| true), layers, lib, top }
    }
    /// Extent of the whole cell. Never empty.
    pub fn extent(&self) -> Rect {
        let b = self.ext[self.top];
        if b.is_empty() { Rect::new(0.0, 0.0, 1000.0, 1000.0) } else { b }
    }

    /// The shapes that reach into `win` as a library with one flat cell, or `None` if there
    /// are more than about `max` points.
    pub fn cut(&self, win: &Rect, want: &dyn Fn(LayerKey) -> bool, max: usize) -> Option<Library> {
        let mut w = Walk { c: self, win: *win, want, out: HashMap::new(), left: max };
        if !w.go(self.top, &Xf::ID) {
            return None;
        }
        let mut sets: Vec<PolySet> = w.out.into_values().collect();
        sets.sort_by_key(|s| s.key);
        let name = self.lib.cells[self.top].name.clone();
        let cell = Cell { name: name.clone(), sets: sets.into_iter().map(Arc::new).collect(), refs: vec![], labels: vec![] };
        Some(Library { name: self.lib.name.clone(), dbu_um: self.lib.dbu_um, cells: vec![cell], by_name: HashMap::from([(name, 0)]), order: vec![0], tops: vec![0], warnings: vec![] })
    }

    /// Builds the window `win` as [`Cropper::cut`] returned it.
    pub fn build(&self, lib: &Library, tech: &Tech, win: &Rect, stop: &AtomicBool, max: Effort) -> Option<Scene> {
        let of = |k: &LayerKey| tech.lookup(*k).map(|l| tech.layers[l].kind);
        // The silicon below goes on where the window has no shapes.
        let silicon = self.layers.iter().any(|(k, _)| matches!(of(k), Some(Kind::Poly | Kind::Active | Kind::Well | Kind::Implant | Kind::Contact)));
        let e = self.layers.iter().filter(|(k, _)| of(k).is_some_and(|k| k != Kind::Marker)).fold(Rect::EMPTY, |a, (_, b)| a.union(b));
        let f = Rect { x0: e.x0.max(win.x0), y0: e.y0.max(win.y0), x1: e.x1.min(win.x1), y1: e.y1.min(win.y1) };
        Scene::build_until(lib, self.stack_for(tech), 0, stop, max, Some(f).filter(|f| silicon && f.x1 > f.x0 && f.y1 > f.y0))
    }

    /// Up to `max` points on shapes of these layers, from different placements.
    pub fn places(&self, keys: &[LayerKey], max: usize) -> Vec<(f64, f64)> {
        let mut has = HashSet::new();
        for &c in &self.lib.order {
            let cell = &self.lib.cells[c];
            if cell.sets.iter().any(|s| keys.contains(&s.key) && !s.is_empty()) || cell.refs.iter().any(|r| has.contains(&(r.cell as usize))) {
                has.insert(c);
            }
        }
        let mut out = vec![];
        if has.contains(&self.top) {
            self.find(self.top, &Xf::ID, keys, &has, max, &mut out);
        }
        out
    }
    fn find(&self, c: usize, xf: &Xf, keys: &[LayerKey], has: &HashSet<usize>, max: usize, out: &mut Vec<(f64, f64)>) {
        let cell = &self.lib.cells[c];
        let end = out.len() + max;
        let refs: Vec<_> = cell.refs.iter().filter(|r| has.contains(&(r.cell as usize))).collect();
        let own: Vec<_> = cell.sets.iter().filter(|s| keys.contains(&s.key)).collect();
        let n: usize = own.iter().map(|s| s.len()).sum();
        let mine = if refs.is_empty() { max } else { max.div_ceil(2) };
        let step = (n / mine).max(1);
        for p in own.iter().flat_map(|s| (0..s.len()).map(|i| s.poly(i))).step_by(step).take(mine) {
            // A point inside, also for bent shapes: the middle of the widest strip.
            let b = crate::region::Region::union([&crate::devices::moved(p, &Xf::ID)[..]]).cover().into_iter().max_by(|a, b| a.area().total_cmp(&b.area()));
            let (x, y) = b.unwrap_or(Rect::of_points(p)).center();
            out.push(xf.apply(x, y));
        }
        let step = (refs.len() / max).max(1);
        for r in refs.iter().step_by(step) {
            if out.len() >= end {
                break;
            }
            self.find(r.cell as usize, &xf.mul(&element(r, r.cols as i64 / 2, r.rows as i64 / 2)), keys, has, 1, out);
        }
    }

    /// A stack for a cropped layout: how silicon without an implant is doped depends on which
    /// masks the whole layout has, not on those in the window.
    fn stack_for(&self, tech: &Tech) -> Tech {
        let has = |id: &str| self.lib.layer_counts().keys().any(|k| tech.lookup(*k).is_some_and(|l| tech.layers[l].id == id && tech.layers[l].kind == Kind::Implant));
        use crate::devices::Doping;
        let mut t = tech.clone();
        t.bare_active = match Doping::of(tech, has("nimplant"), has("pimplant")) {
            Doping::N => Some("n".into()),
            Doping::P => Some("p".into()),
            Doping::None => Some("none".into()),
            Doping::Well => t.bare_active,
        };
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices::QUICK;
    use crate::section::cut;
    use crate::session::{OpenOpts, Session};

    /// A wrong choice, here a sheet over a million gates as active silicon, ends quickly and
    /// says what is missing. A window of it is still exact.
    #[test]
    fn wrong_layers_do_not_fill_the_memory() {
        let set = |key, p: &[[i32; 2]]| {
            let mut s = PolySet { key, ..Default::default() };
            s.push(p);
            Arc::new(s)
        };
        let gate = Cell { name: "g".into(), sets: vec![set((2, 0), &[[0, 0], [100, 0], [100, 500], [0, 500]])], refs: vec![], labels: vec![] };
        let n = 1000;
        let array = crate::gds::Ref { cell: 0, xf: Xf::ID, cols: n, rows: n, col: [1000.0, 0.0], row: [0.0, 1000.0] };
        let e = n as i32 * 1000;
        let top = Cell { name: "t".into(), sets: vec![set((1, 0), &[[0, 0], [e, 0], [e, e], [0, e]])], refs: vec![array], labels: vec![] };
        let lib = Library { name: "x".into(), dbu_um: 0.001, cells: vec![gate, top], by_name: HashMap::from([("g".into(), 0), ("t".into(), 1)]), order: vec![0, 1], tops: vec![1], warnings: vec![] };
        let t = Tech::generic(1, false, false).assigned(&[((1, 0), Some("active".into())), ((2, 0), Some("poly".into()))]).unwrap();
        let start = std::time::Instant::now();
        let sc = Scene::build(&lib, t.clone(), 1);
        assert!(start.elapsed().as_secs_f64() < 20.0);
        assert!(sc.notes.iter().any(|n| n.contains("Transistors are not shown")), "{:?}", sc.notes);
        assert!(sc.top_cell().flat > 1e6, "the shapes themselves stay");
        let c = Cropper::new(Arc::new(lib), 1);
        let w = Rect::new(5000.0, 5000.0, 9000.0, 9000.0);
        let small = c.build(&c.cut(&w, &|_| true, 100_000).unwrap(), &t, &w, &AtomicBool::new(false), QUICK).unwrap();
        assert!(small.notes.is_empty(), "{:?}", small.notes);
        let channels: usize = small.lib.cells[0].sets.iter().filter(|s| s.key.0 == crate::devices::DERIVED && s.key != crate::devices::Code::PWell.key()).map(|s| s.len()).sum();
        assert!(channels >= 17, "16 gates and what is between them: {channels}");
        // Stopped work returns nothing.
        assert!(c.build(&c.cut(&w, &|_| true, 100_000).unwrap(), &t, &w, &AtomicBool::new(true), QUICK).is_none());
    }

    /// A window looks the same as that part of the whole layout.
    #[test]
    fn a_window_equals_the_whole() {
        for f in ["uart_top.gds", "tele_ota.gds"] {
            let file = format!("{}/../../assets/examples/{f}", env!("CARGO_MANIFEST_DIR"));
            let s = Session::open(file, &OpenOpts::default()).unwrap();
            let c = Cropper::new(s.lib.clone(), s.top);
            let t = &s.scene.tech;
            let poly: Vec<LayerKey> = s.lib.layer_counts().into_keys().filter(|k| t.lookup(*k).is_some_and(|l| t.layers[l].id == "poly")).collect();
            let at = c.places(&poly, 12);
            assert_eq!(at.len(), 12);
            for &(x, y) in &at {
                let win = Rect::new(x - 5000.0, y - 3000.0, x + 5000.0, y + 3000.0);
                let small = c.build(&c.cut(&win, &|_| true, 1_000_000).unwrap(), t, &win, &AtomicBool::new(false), QUICK).unwrap();
                assert_eq!(small.doping, s.scene.doping);
                let area = |sc: &Scene| {
                    let k = cut(sc, (x - 3000.0, y), (x + 3000.0, y), sc.visible_mask(false), None);
                    // What is where, on a grid.
                    (0..200).flat_map(|i| (0..60).map(move |j| (i, j))).map(|(i, j)| k.name_at(&sc.tech, k.length * (i as f64 + 0.37) / 200.0, -1.5 + j as f64 * 0.13).to_string()).collect::<Vec<_>>()
                };
                assert_eq!(area(&small), area(&s.scene), "{f} at {x}, {y}");
                assert!(small.lib.cells[0].sets.len() > 3);
            }
            assert!(c.cut(&c.extent(), &|_| true, 100).is_none(), "too many shapes");
        }
    }
}
