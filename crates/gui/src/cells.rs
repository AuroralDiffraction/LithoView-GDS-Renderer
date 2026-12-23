//! The cell menu: the hierarchy of the file as a tree that unfolds.

use eframe::egui::{self, Color32, Pos2, Sense, Vec2};
use litho_core::gds::Library;
use std::collections::{HashMap, HashSet};

/// Rows shown at most; a search or a folded branch brings the rest into reach.
const MAX_ROWS: usize = 20_000;

pub struct CellTree {
    /// Per cell, the cells placed in it and how often, by name.
    kids: Vec<Vec<(u32, u64)>>,
    roots: Vec<u32>,
    /// Unfolded branches, as paths from a top cell.
    open: HashSet<Vec<u32>>,
    filter: String,
    /// The menu was open in the last frame.
    was_open: bool,
}

struct Row {
    path: Vec<u32>,
    count: u64,
    kids: bool,
    open: bool,
}

impl CellTree {
    pub fn new(lib: &Library) -> CellTree {
        let name = |c: u32| &lib.cells[c as usize].name;
        let kids = lib
            .cells
            .iter()
            .map(|c| {
                let mut n: HashMap<u32, u64> = HashMap::new();
                for r in &c.refs {
                    *n.entry(r.cell).or_default() += r.cols as u64 * r.rows as u64;
                }
                let mut v: Vec<(u32, u64)> = n.into_iter().collect();
                v.sort_by(|a, b| name(a.0).cmp(name(b.0)));
                v
            })
            .collect();
        let mut roots: Vec<u32> = lib.tops.iter().map(|t| *t as u32).collect();
        roots.sort_by(|a, b| name(*a).cmp(name(*b)));
        let mut open = HashSet::new();
        if let [one] = roots[..] {
            open.insert(vec![one]);
        }
        CellTree { kids, roots, open, filter: String::new(), was_open: false }
    }

    /// The way to a cell: through the cells it was opened from if they lead there, else the
    /// shortest one.
    fn path(&self, lib: &Library, trail: &[String], cell: usize) -> Vec<u32> {
        let mut p: Vec<u32> = trail.iter().filter_map(|n| lib.by_name.get(n)).map(|c| *c as u32).collect();
        p.push(cell as u32);
        if self.roots.contains(&p[0]) && p.windows(2).all(|w| self.kids[w[0] as usize].iter().any(|k| k.0 == w[1])) {
            return p;
        }
        let mut from: HashMap<u32, u32> = HashMap::new();
        let mut line: std::collections::VecDeque<u32> = self.roots.iter().copied().collect();
        while let Some(c) = line.pop_front() {
            if c as usize == cell {
                let mut p = vec![c];
                while let Some(up) = from.get(p.last().unwrap()) {
                    p.push(*up);
                }
                p.reverse();
                return p;
            }
            for (k, _) in &self.kids[c as usize] {
                if !from.contains_key(k) && !self.roots.contains(k) {
                    from.insert(*k, c);
                    line.push_back(*k);
                }
            }
        }
        vec![cell as u32]
    }

    /// The rows to show. While searching: the cells found and those they lie in, where each
    /// cell unfolds once.
    fn rows(&self, lib: &Library) -> Vec<Row> {
        let f = self.filter.trim().to_lowercase();
        let hit: Vec<bool> = lib.cells.iter().map(|c| f.is_empty() || c.name.to_lowercase().contains(&f)).collect();
        // Is something found below a cell? Children come first in `order`.
        let mut below = vec![false; hit.len()];
        for &c in &lib.order {
            below[c] = self.kids[c].iter().any(|k| hit[k.0 as usize] || below[k.0 as usize]);
        }
        let mut out = vec![];
        let mut seen = HashSet::new();
        let mut stack: Vec<(Vec<u32>, u64)> = self.roots.iter().rev().map(|r| (vec![*r], 1)).collect();
        while let Some((path, count)) = stack.pop() {
            let c = *path.last().unwrap() as usize;
            if !hit[c] && !below[c] {
                continue;
            }
            let open = if f.is_empty() { self.open.contains(&path) } else { below[c] && seen.insert(c) };
            if open {
                stack.extend(self.kids[c].iter().rev().map(|k| {
                    let mut p = path.clone();
                    p.push(k.0);
                    (p, k.1)
                }));
            }
            out.push(Row { path, count, kids: !self.kids[c].is_empty(), open });
            if out.len() >= MAX_ROWS {
                break;
            }
        }
        out
    }

    /// Shows the menu. Returns the cell to open and the cells above it.
    pub fn menu(&mut self, ui: &mut egui::Ui, lib: &Library, top: usize, trail: &[String]) -> Option<(String, Vec<String>)> {
        let name = |c: u32| lib.cells[c as usize].name.clone();
        let mut pick = None;
        let r = egui::ComboBox::from_id_salt("cell")
            .selected_text(name(top as u32))
            .width(240.0)
            .height(520.0)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show_ui(ui, |ui| {
                ui.set_min_width(440.0);
                let here = self.path(lib, trail, top);
                let first = !self.was_open;
                if first {
                    for i in 1..here.len() {
                        self.open.insert(here[..i].to_vec());
                    }
                }
                ui.horizontal(|ui| {
                    let e = ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("Find a cell").desired_width(250.0));
                    if first {
                        e.request_focus();
                    }
                    if ui.add_enabled(self.filter.is_empty(), egui::Button::new("Fold all").small()).clicked() {
                        self.open.clear();
                    }
                    ui.weak(format!("{} cells", lib.cells.len()));
                });
                ui.separator();
                let rows = self.rows(lib);
                if rows.is_empty() {
                    ui.weak("No cell has this in its name");
                }
                let high = 20.0;
                let step = high + ui.spacing().item_spacing.y;
                let mut area = egui::ScrollArea::both().auto_shrink([false, true]).max_height(430.0);
                if first {
                    let at = rows.iter().position(|r| r.path == here).unwrap_or(0);
                    area = area.vertical_scroll_offset((at as f32 * step - 160.0).max(0.0));
                }
                let mut flip = None;
                area.show_rows(ui, high, rows.len(), |ui, range| {
                    for r in &rows[range] {
                        ui.horizontal(|ui| {
                            ui.set_min_height(high);
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.add_space(16.0 * (r.path.len() - 1) as f32);
                            let (q, resp) = ui.allocate_exact_size(Vec2::new(16.0, high), if r.kids { Sense::click() } else { Sense::hover() });
                            if r.kids {
                                arrow(ui.painter(), q.center(), r.open, if resp.hovered() { Color32::WHITE } else { Color32::from_gray(160) });
                                if resp.on_hover_text(if r.open { "Fold" } else { "Show the cells in it" }).clicked() {
                                    flip = Some(r.path.clone());
                                }
                            }
                            let c = *r.path.last().unwrap();
                            let l = ui.selectable_label(r.path == here, name(c));
                            if l.clicked() {
                                pick = Some((name(c), r.path[..r.path.len() - 1].iter().map(|p| name(*p)).collect()));
                            }
                            if r.count > 1 {
                                ui.weak(format!("×{}", r.count)).on_hover_text("How often it is placed in the cell above");
                            }
                        });
                    }
                });
                if rows.len() >= MAX_ROWS {
                    ui.weak("Not all rows are shown; type to narrow the list");
                }
                if let Some(p) = flip {
                    if !self.open.remove(&p) {
                        self.open.insert(p);
                    }
                }
            });
        self.was_open = r.inner.is_some();
        pick
    }
}

fn arrow(p: &egui::Painter, c: Pos2, open: bool, color: Color32) {
    let at = |x: f32, y: f32| if open { c + Vec2::new(-y, x) } else { c + Vec2::new(x, y) };
    p.add(egui::Shape::convex_polygon(vec![at(-2.5, -4.5), at(3.5, 0.0), at(-2.5, 4.5)], color, egui::Stroke::NONE));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(t: &CellTree, lib: &Library) -> Vec<(usize, String)> {
        t.rows(lib).iter().map(|r| (r.path.len() - 1, lib.cells[*r.path.last().unwrap() as usize].name.clone())).collect()
    }

    #[test]
    fn the_tree_unfolds_and_finds_cells() {
        let lib = Library::parse(include_bytes!("../../../assets/examples/uart_top.gds")).unwrap();
        let mut t = CellTree::new(&lib);
        // One top cell, already unfolded one level.
        let all = names(&t, &lib);
        assert_eq!(all[0], (0, "uart_top".into()));
        assert!(all.len() > 20 && all[1..].iter().all(|r| r.0 == 1));
        assert!(all[1..].windows(2).all(|w| w[0].1 < w[1].1), "sorted, each cell once");
        let placed: u64 = t.rows(&lib)[1..].iter().map(|r| r.count).sum();
        assert_eq!(placed, lib.cells[lib.tops[0]].refs.iter().map(|r| r.cols as u64 * r.rows as u64).sum::<u64>());
        // The current cell's path is a real chain of placements.
        let child = lib.by_name[&all[5].1];
        assert_eq!(t.path(&lib, &[], child), [lib.tops[0] as u32, child as u32]);
        assert_eq!(t.path(&lib, &["uart_top".into()], child).len(), 2);
        // A search keeps the cells that lead to what it finds.
        t.open.clear();
        t.filter = all[5].1.to_uppercase();
        let found = names(&t, &lib);
        assert_eq!(found[0].1, "uart_top");
        assert!(found.iter().any(|r| r.1 == all[5].1) && found.len() < all.len());
        t.filter = "no such cell".into();
        assert!(t.rows(&lib).is_empty());
    }
}
