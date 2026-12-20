//! Which placed blocks (cell instances) lie under a point.
//!
//! GDSII placements carry no instance names, so a block is known by its cell name and,
//! inside an array, its column and row.

use crate::geom::{Rect, Xf};
use crate::scene::{Inst, Scene};

#[derive(Clone, Debug)]
pub struct Block {
    /// Scene cell placed here.
    pub cell: usize,
    pub name: String,
    /// From the block's cell to the viewed cell.
    pub xf: Xf,
    /// Column and row inside an array placement.
    pub index: Option<(u32, u32)>,
    /// Outline in the viewed cell, dbu.
    pub rect: Rect,
}

/// A placement, the column and row of one of its elements, and that element's outline.
type Element<'a> = (&'a Inst, Option<(u32, u32)>, Rect);

impl Scene {
    /// The blocks under `(x, y)` (dbu, in the viewed cell), outermost first: a block
    /// placed in the viewed cell, then the block inside it, and so on. Where placements
    /// overlap, the smallest wins.
    pub fn blocks_at(&self, x: f64, y: f64) -> Vec<Block> {
        let mut out = vec![];
        let (mut c, mut xf) = (self.top, Xf::ID);
        // Point in the current cell's own coordinates.
        let mut p = (x, y);
        loop {
            let cell = &self.cells[c];
            let hit = cell
                .insts
                .iter()
                .filter(|t| t.bbox.touches(&Rect::new(p.0, p.1, p.0, p.1)))
                .filter_map(|t| self.element_at(t, p))
                .min_by(|a, b| a.2.area().total_cmp(&b.2.area()));
            let Some((t, index, _)) = hit else { break };
            let (fi, fj) = index.map_or((0.0, 0.0), |(i, j)| (i as f64, j as f64));
            let local = t.xf.shifted(t.col[0] * fi + t.row[0] * fj, t.col[1] * fi + t.row[1] * fj);
            xf = xf.mul(&local);
            c = t.cell as usize;
            p = local.inv().apply(p.0, p.1);
            out.push(Block {
                cell: c,
                name: self.lib.cells[c].name.clone(),
                xf,
                index,
                rect: xf.rect(&self.cells[c].bbox),
            });
        }
        out
    }

    /// The element of placement `t` whose outline holds `p` (in the parent), with its
    /// column and row for arrays, and that outline.
    fn element_at<'a>(&self, t: &'a Inst, p: (f64, f64)) -> Option<Element<'a>> {
        let b = t.xf.rect(&self.cells[t.cell as usize].bbox);
        let at = |i: u32, j: u32| {
            let (fi, fj) = (i as f64, j as f64);
            let (dx, dy) = (t.col[0] * fi + t.row[0] * fj, t.col[1] * fi + t.row[1] * fj);
            Rect::new(b.x0 + dx, b.y0 + dy, b.x1 + dx, b.y1 + dy)
        };
        let inside = |r: &Rect| r.x0 <= p.0 && p.0 <= r.x1 && r.y0 <= p.1 && p.1 <= r.y1;
        if t.cols == 1 && t.rows == 1 {
            return inside(&b).then_some((t, None, b));
        }
        // Nearest element by solving p = first + i*col + j*row, then its neighbours, as
        // outlines may overlap or leave gaps.
        let (cx, cy) = b.center();
        let (qx, qy) = (p.0 - cx, p.1 - cy);
        let (c, r) = (t.col, t.row);
        let det = c[0] * r[1] - c[1] * r[0];
        let (u, v) = if det.abs() > 1e-9 {
            ((qx * r[1] - qy * r[0]) / det, (c[0] * qy - c[1] * qx) / det)
        } else {
            // One-dimensional array: project onto the step that is not zero.
            let proj = |s: [f64; 2]| {
                let l = s[0] * s[0] + s[1] * s[1];
                if l > 0.0 { (qx * s[0] + qy * s[1]) / l } else { 0.0 }
            };
            (proj(c), proj(r))
        };
        let (i0, j0) = (u.round() as i64, v.round() as i64);
        let mut best: Option<(u32, u32, Rect)> = None;
        for i in i0 - 1..=i0 + 1 {
            for j in j0 - 1..=j0 + 1 {
                if i < 0 || j < 0 || i >= t.cols as i64 || j >= t.rows as i64 {
                    continue;
                }
                let e = at(i as u32, j as u32);
                if inside(&e) && best.as_ref().is_none_or(|q| e.area() < q.2.area()) {
                    best = Some((i as u32, j as u32, e));
                }
            }
        }
        best.map(|(i, j, e)| (t, Some((i, j)), e))
    }
}

#[cfg(test)]
mod tests {
    use crate::session::{OpenOpts, Session};

    fn uart() -> Session {
        Session::open(concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/examples/uart_top.gds"), &OpenOpts::default()).unwrap()
    }

    #[test]
    fn the_block_under_a_point_is_the_standard_cell_placed_there() {
        let s = uart();
        let sc = &s.scene;
        // The centre of every placement in the top cell finds that placement.
        let top = &sc.cells[sc.top];
        assert!(top.insts.len() > 100);
        for t in top.insts.iter().filter(|t| t.cols == 1 && t.rows == 1).step_by(37) {
            let r = t.xf.rect(&sc.cells[t.cell as usize].bbox);
            let (x, y) = r.center();
            let hit = sc.blocks_at(x, y);
            let b = hit.first().unwrap_or_else(|| panic!("nothing at {x},{y}"));
            assert!(b.rect.area() <= r.area() + 1e-6, "{} over {}", b.name, sc.lib.cells[t.cell as usize].name);
            assert!(b.rect.touches(&crate::Rect::new(x, y, x, y)));
        }
        // Outside the layout there is nothing.
        let e = sc.extent();
        assert!(sc.blocks_at(e.x1 + 1e5, e.y1 + 1e5).is_empty());
    }

    #[test]
    fn arrays_report_the_element_under_the_point() {
        use crate::session::demo;
        let s = Session::from_library("demo.gds".into(), demo::array(128, 128), &OpenOpts::default()).unwrap();
        let sc = &s.scene;
        let t = sc.cells[sc.top].insts.iter().find(|t| t.cols * t.rows > 1).expect("the demo has an array");
        let b = t.xf.rect(&sc.cells[t.cell as usize].bbox);
        let (i, j) = (t.cols - 1, t.rows / 2);
        let (x, y) = b.center();
        let (x, y) = (x + t.col[0] * i as f64 + t.row[0] * j as f64, y + t.col[1] * i as f64 + t.row[1] * j as f64);
        let hit = sc.blocks_at(x, y);
        assert_eq!(hit[0].index, Some((i, j)), "{hit:?}");
    }
}
