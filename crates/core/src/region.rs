//! Exact polygon booleans on database units, plus the small spatial index they need.

use crate::geom::{point_in_poly, Pt, Rect};
use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay::{Overlay, ShapeType};
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::i_float::int::point::IntPoint;

type Contour = Vec<IntPoint<i32>>;

/// A merged set of polygons. Holes are kept as clockwise contours.
#[derive(Clone, Debug, Default)]
pub struct Region(Vec<Vec<Contour>>);

fn points(p: &[Pt]) -> Contour {
    p.iter().map(|q| IntPoint::new(q[0], q[1])).collect()
}
fn bounds(c: &Contour) -> Rect {
    let mut r = Rect::EMPTY;
    c.iter().for_each(|q| r.add(q.x as f64, q.y as f64));
    r
}

impl Region {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Union of polygons that all run counter-clockwise.
    pub fn union<'a>(polys: impl IntoIterator<Item = &'a [Pt]>) -> Region {
        let mut o = Overlay::new(64);
        let mut n = 0;
        let mut last = None;
        for p in polys {
            o.add_contour(&points(p), ShapeType::Subject);
            last = Some(p);
            n += 1;
        }
        match last {
            None => Region::default(),
            Some(p) if n == 1 && p.len() == 4 && is_rect(p) => Region(vec![vec![points(p)]]),
            _ => Region(o.overlay(OverlayRule::Subject, FillRule::NonZero)),
        }
    }
    pub fn bbox(&self) -> Rect {
        self.0.iter().fold(Rect::EMPTY, |r, s| r.union(&bounds(&s[0])))
    }
    /// Corners of all contours.
    pub fn corners(&self) -> usize {
        self.0.iter().flatten().map(|c| c.len()).sum()
    }
    /// Bounding box of each connected shape.
    pub fn boxes(&self) -> Vec<Rect> {
        self.0.iter().map(|s| bounds(&s[0])).collect()
    }
    pub fn area(&self) -> f64 {
        self.rings().iter().map(|r| crate::geom::signed_area2(r) * 0.5).sum()
    }

    /// Splits into the parts inside and outside a set of counter-clockwise polygons.
    pub fn split(&self, by: &[Vec<Pt>]) -> (Region, Region) {
        if self.is_empty() {
            return Default::default();
        }
        let b = self.bbox();
        let by: Vec<&Vec<Pt>> = by.iter().filter(|p| Rect::of_points(p).overlaps(&b)).collect();
        if by.is_empty() {
            return (Region::default(), self.clone());
        }
        if by.iter().any(|p| relate(p, &b) == Relation::Covers) {
            return (self.clone(), Region::default());
        }
        let run = |rule| {
            let mut o = Overlay::new(64);
            o.add_source(&self.0, ShapeType::Subject);
            by.iter().for_each(|p| o.add_contour(&points(p), ShapeType::Clip));
            Region(o.overlay(rule, FillRule::NonZero))
        };
        let inside = run(OverlayRule::Intersect);
        if inside.is_empty() {
            return (inside, self.clone());
        }
        (inside, run(OverlayRule::Difference))
    }

    /// All contours, outer ones counter-clockwise and holes clockwise.
    pub fn rings(&self) -> Vec<Vec<Pt>> {
        self.0.iter().flatten().map(|c| c.iter().map(|q| [q.x, q.y]).collect()).collect()
    }

    /// The region as polygons without holes. Shapes with holes are cut apart through them.
    pub fn simple(&self) -> Vec<Vec<Pt>> {
        let mut out = Vec::new();
        let mut todo: Vec<Vec<Contour>> = self.0.clone();
        while let Some(s) = todo.pop() {
            if s.len() == 1 {
                out.push(s[0].iter().map(|q| [q.x, q.y]).collect());
                continue;
            }
            // The hole nearest to the middle keeps the recursion shallow.
            let o = bounds(&s[0]);
            let mid = o.center().0;
            let x = s[1..].iter().map(|h| bounds(h).center().0.floor()).min_by(|a, b| (a - mid).abs().total_cmp(&(b - mid).abs())).unwrap();
            for (a, b) in [(o.x0, x), (x, o.x1)] {
                if b > a {
                    let (a, b, c, d) = (a as i32, b as i32, o.y0 as i32, o.y1 as i32);
                    let mut v = Overlay::new(64);
                    v.add_source(&s, ShapeType::Subject);
                    v.add_contour(&points(&[[a, c], [b, c], [b, d], [a, d]]), ShapeType::Clip);
                    todo.extend(v.overlay(OverlayRule::Intersect, FillRule::NonZero));
                }
            }
        }
        out
    }

    /// Rectangles that together cover the region, following its outline closely.
    pub fn cover(&self) -> Vec<Rect> {
        let mut out = Vec::new();
        for s in &self.0 {
            let n: usize = s.iter().map(|c| c.len()).sum();
            if n <= 4 || n > 400 {
                out.push(bounds(&s[0]));
                continue;
            }
            let mut ys: Vec<i32> = s.iter().flatten().map(|q| q.y).collect();
            ys.sort_unstable();
            ys.dedup();
            for w in ys.windows(2) {
                let (y0, y1) = (w[0] as f64, w[1] as f64);
                let mut xs: Vec<(f64, f64)> = Vec::new();
                for c in s {
                    for i in 0..c.len() {
                        let (p, q) = (c[i], c[(i + 1) % c.len()]);
                        let (p, q) = if p.y < q.y { (p, q) } else { (q, p) };
                        if p.y as f64 <= y0 && q.y as f64 >= y1 && q.y > p.y {
                            let k = (q.x as f64 - p.x as f64) / (q.y as f64 - p.y as f64);
                            let at = |y: f64| p.x as f64 + k * (y - p.y as f64);
                            let (a, b) = (at(y0), at(y1));
                            xs.push((a.min(b), a.max(b)));
                        }
                    }
                }
                xs.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
                out.extend(xs.chunks_exact(2).map(|p| Rect { x0: p[0].0, y0, x1: p[1].1, y1 }));
            }
        }
        out
    }
}

/// Is this four-point ring an axis-parallel rectangle?
fn is_rect(p: &[Pt]) -> bool {
    crate::geom::signed_area2(p).abs() * 0.5 == Rect::of_points(p).area()
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Relation {
    Outside,
    Covers,
    Crosses,
}

/// How a polygon relates to the interior of a rectangle.
pub fn relate(p: &[Pt], r: &Rect) -> Relation {
    let b = Rect::of_points(p);
    if !b.overlaps(r) {
        return Relation::Outside;
    }
    if p.len() == 4 && is_rect(p) {
        let covers = b.x0 <= r.x0 && b.x1 >= r.x1 && b.y0 <= r.y0 && b.y1 >= r.y1;
        return if covers { Relation::Covers } else { Relation::Crosses };
    }
    // An edge that enters the interior makes the relation a crossing one.
    let n = p.len();
    for i in 0..n {
        let (a, b) = (p[i].map(|v| v as f64), p[(i + 1) % n].map(|v| v as f64));
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        for (o, d, lo, hi) in [(a[0], b[0] - a[0], r.x0, r.x1), (a[1], b[1] - a[1], r.y0, r.y1)] {
            if d == 0.0 {
                if o <= lo || o >= hi {
                    t1 = -1.0;
                }
            } else {
                let (u, v) = ((lo - o) / d, (hi - o) / d);
                t0 = t0.max(u.min(v));
                t1 = t1.min(u.max(v));
            }
        }
        if t0 < t1 {
            return Relation::Crosses;
        }
    }
    let (x, y) = r.center();
    if point_in_poly(p, x, y) {
        Relation::Covers
    } else {
        Relation::Outside
    }
}

struct BNode {
    bbox: Rect,
    start: u32,
    len: u32,
    /// Left child; the right one follows. Zero marks a leaf.
    child: u32,
}

/// Static bounding volume tree over rectangles.
#[derive(Default)]
pub struct Bvh {
    nodes: Vec<BNode>,
    items: Vec<(Rect, u32)>,
}

impl Bvh {
    pub fn new(rects: impl IntoIterator<Item = (Rect, u32)>) -> Bvh {
        let mut items: Vec<_> = rects.into_iter().filter(|r| !r.0.is_empty()).collect();
        let mut nodes = Vec::new();
        if items.is_empty() {
            return Bvh { nodes, items };
        }
        nodes.push(BNode { bbox: Rect::EMPTY, start: 0, len: items.len() as u32, child: 0 });
        let mut i = 0;
        while i < nodes.len() {
            let (a, n) = (nodes[i].start as usize, nodes[i].len as usize);
            let part = &mut items[a..a + n];
            let (mut b, mut c) = (Rect::EMPTY, Rect::EMPTY);
            for (r, _) in part.iter() {
                b = b.union(r);
                let (x, y) = r.center();
                c.add(x, y);
            }
            nodes[i].bbox = b;
            if n > 8 {
                let wide = c.w() >= c.h();
                let key = |r: &Rect| if wide { r.center().0 } else { r.center().1 };
                part.select_nth_unstable_by(n / 2, |p, q| key(&p.0).total_cmp(&key(&q.0)));
                nodes[i].child = nodes.len() as u32;
                for (s, l) in [(a, n / 2), (a + n / 2, n - n / 2)] {
                    nodes.push(BNode { bbox: Rect::EMPTY, start: s as u32, len: l as u32, child: 0 });
                }
            }
            i += 1;
        }
        Bvh { nodes, items }
    }
    /// Calls `f` for every rectangle that overlaps or touches `r`.
    pub fn query(&self, r: &Rect, mut f: impl FnMut(u32, &Rect)) {
        if !self.nodes.is_empty() {
            self.visit(0, r, &mut f);
        }
    }
    fn visit(&self, i: usize, r: &Rect, f: &mut impl FnMut(u32, &Rect)) {
        let n = &self.nodes[i];
        if !n.bbox.touches(r) {
            return;
        }
        if n.child != 0 {
            self.visit(n.child as usize, r, f);
            self.visit(n.child as usize + 1, r, f);
            return;
        }
        for (q, k) in &self.items[n.start as usize..(n.start + n.len) as usize] {
            if q.touches(r) {
                f(*k, q);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const SQ: [Pt; 4] = [[0, 0], [100, 0], [100, 100], [0, 100]];

    #[test]
    fn split_preserves_area() {
        let a = Region::union([&SQ[..]]);
        let hole = vec![[30, 30], [70, 30], [70, 70], [30, 70]];
        let (i, o) = a.split(&[hole]);
        assert_eq!((i.area(), o.area()), (1600.0, 8400.0));
        // Holes disappear without changing the area.
        let s = o.simple();
        assert!(s.len() >= 2);
        assert_eq!(s.iter().map(|p| crate::geom::signed_area2(p) / 2.0).sum::<f64>(), 8400.0);
        assert_eq!(o.cover().iter().map(|r| r.area()).sum::<f64>(), 8400.0);
        // Operations on regions with holes stay correct.
        let (i, o) = o.split(&[vec![[0, 0], [50, 0], [50, 100], [0, 100]]]);
        assert_eq!((i.area(), o.area()), (4200.0, 4200.0));
    }
    #[test]
    fn relations() {
        let l = [[0, 0], [100, 0], [100, 10], [10, 10], [10, 100], [0, 100]];
        assert_eq!(relate(&l, &Rect::new(20.0, 20.0, 50.0, 50.0)), Relation::Outside);
        assert_eq!(relate(&l, &Rect::new(1.0, 1.0, 9.0, 50.0)), Relation::Covers);
        assert_eq!(relate(&l, &Rect::new(5.0, 5.0, 50.0, 50.0)), Relation::Crosses);
        assert_eq!(relate(&SQ, &Rect::new(100.0, 0.0, 120.0, 50.0)), Relation::Outside);
    }
}
