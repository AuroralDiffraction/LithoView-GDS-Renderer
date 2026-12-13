//! Extrusion of chunks into triangle meshes with normalised height.
//!
//! Vertices store x, y and a top/bottom flag. The renderer supplies each solid's z
//! range, so changing a thickness never touches a mesh.

use crate::geom::{signed_area2, Pt};
use crate::scene::Scene;

#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    /// Cell coordinates in dbu.
    pub x: f32,
    pub y: f32,
    /// Unit normal in the plane for walls; zero for caps.
    pub nx: f32,
    pub ny: f32,
    pub top: bool,
}

#[derive(Clone, Debug)]
pub struct MeshPart {
    pub solid: u16,
    /// Index ranges: the top caps alone, and the complete closed body.
    pub caps: std::ops::Range<u32>,
    pub all: std::ops::Range<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub verts: Vec<Vertex>,
    pub idx: Vec<u32>,
    pub parts: Vec<MeshPart>,
}

pub fn chunk_mesh(sc: &Scene, cell: usize, chunk: usize) -> Mesh {
    let mut m = Mesh::default();
    let mut tri = Triangulator::default();
    let (mut walls, mut ring) = (Vec::new(), Vec::new());
    for p in &sc.cells[cell].chunks[chunk].parts {
        let start = m.idx.len() as u32;
        walls.clear();
        for i in p.start..p.end {
            ring.clear();
            ring.extend_from_slice(sc.poly(cell, i as usize));
            if signed_area2(&ring) < 0.0 {
                ring.reverse();
            }
            extrude(&ring, tri.run(&ring), &mut m, &mut walls);
        }
        let caps = start..m.idx.len() as u32;
        m.idx.extend_from_slice(&walls);
        m.parts.push(MeshPart { solid: p.cov.solid, caps, all: start..m.idx.len() as u32 });
    }
    m
}

/// `ring` must be counter-clockwise. Top caps go to `m.idx`, the rest to `rest`.
fn extrude(ring: &[Pt], (pts, tris): (&[Pt], &[u32]), m: &mut Mesh, rest: &mut Vec<u32>) {
    let mut v = |p: Pt, n: [f32; 2], top| {
        m.verts.push(Vertex { x: p[0] as f32, y: p[1] as f32, nx: n[0], ny: n[1], top });
        m.verts.len() as u32 - 1
    };
    let top = pts.iter().map(|&p| v(p, [0.0; 2], true)).min().unwrap_or(0);
    let bot = pts.iter().map(|&p| v(p, [0.0; 2], false)).min().unwrap_or(0);
    for t in tris.chunks_exact(3) {
        rest.extend([bot + t[0], bot + t[2], bot + t[1]]);
    }
    let n = ring.len();
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        let (dx, dy) = (b[0] as f32 - a[0] as f32, b[1] as f32 - a[1] as f32);
        let l = dx.hypot(dy).max(1e-9);
        let nm = [dy / l, -dx / l];
        let q = [v(a, nm, false), v(b, nm, false), v(b, nm, true), v(a, nm, true)];
        rest.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
    }
    m.idx.extend(tris.iter().map(|t| top + t));
}

/// Ear clipping with a scanline fallback for self-touching Manhattan outlines.
#[derive(Default)]
pub struct Triangulator {
    ear: earcut::Earcut<f64>,
    pts: Vec<Pt>,
    idx: Vec<u32>,
}

impl Triangulator {
    /// Triangulates a counter-clockwise ring. The returned points are the ring itself
    /// unless the fallback had to add corners. Triangles are counter-clockwise.
    pub fn run(&mut self, ring: &[Pt]) -> (&[Pt], &[u32]) {
        self.pts.clear();
        self.idx.clear();
        self.pts.extend_from_slice(ring);
        if ring.len() == 3 {
            self.idx.extend([0, 1, 2]);
            return (&self.pts, &self.idx);
        }
        if ring.len() == 4 && convex(ring) {
            self.idx.extend([0, 1, 2, 0, 2, 3]);
            return (&self.pts, &self.idx);
        }
        let none: &[u32] = &[];
        self.ear.earcut(ring.iter().map(|p| [p[0] as f64, p[1] as f64]), none, &mut self.idx);
        let mut sum = 0.0;
        for t in self.idx.chunks_exact_mut(3) {
            let a = signed_area2(&[ring[t[0] as usize], ring[t[1] as usize], ring[t[2] as usize]]);
            if a < 0.0 {
                t.swap(1, 2);
            }
            sum += a.abs();
        }
        let want = signed_area2(ring).abs();
        if (sum - want).abs() > want * 1e-6 && manhattan(ring) {
            self.slabs(ring);
        }
        (&self.pts, &self.idx)
    }

    /// Horizontal slab decomposition with the non-zero winding rule.
    fn slabs(&mut self, ring: &[Pt]) {
        self.pts.clear();
        self.idx.clear();
        let mut ys: Vec<i32> = ring.iter().map(|p| p[1]).collect();
        ys.sort_unstable();
        ys.dedup();
        let n = ring.len();
        for w in ys.windows(2) {
            let mut xs: Vec<(i32, i32)> = (0..n)
                .filter_map(|i| {
                    let (a, b) = (ring[i], ring[(i + 1) % n]);
                    let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
                    (a[0] == b[0] && lo <= w[0] && hi >= w[1]).then_some((a[0], (b[1] - a[1]).signum()))
                })
                .collect();
            xs.sort_unstable();
            let (mut wind, mut from) = (0, 0);
            for (x, d) in xs {
                if wind == 0 {
                    from = x;
                }
                wind += d;
                if wind == 0 && x > from {
                    let b = self.pts.len() as u32;
                    self.pts.extend([[from, w[0]], [x, w[0]], [x, w[1]], [from, w[1]]]);
                    self.idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
                }
            }
        }
    }
}

fn convex(p: &[Pt]) -> bool {
    let n = p.len();
    (0..n).all(|i| signed_area2(&[p[i], p[(i + 1) % n], p[(i + 2) % n]]) > 0.0)
}
fn manhattan(p: &[Pt]) -> bool {
    let n = p.len();
    (0..n).all(|i| p[i][0] == p[(i + 1) % n][0] || p[i][1] == p[(i + 1) % n][1])
}

#[cfg(test)]
mod tests {
    use super::*;
    fn area(ring: &[Pt]) -> f64 {
        let mut t = Triangulator::default();
        let (p, i) = t.run(ring);
        i.chunks_exact(3)
            .map(|t| {
                let a = signed_area2(&[p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]]);
                assert!(a >= 0.0);
                a / 2.0
            })
            .sum()
    }
    #[test]
    fn triangulation_preserves_area() {
        assert_eq!(area(&[[0, 0], [10, 0], [10, 10], [0, 10]]), 100.0);
        assert_eq!(area(&[[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]]), 64.0);
        // Frame with a keyhole cut: 100x100 minus a 60x60 hole.
        let k = [
            [0, 0], [100, 0], [100, 100], [0, 100], [0, 20], [20, 20], [20, 80], [80, 80], [80, 20], [0, 20],
        ];
        assert_eq!(signed_area2(&k) / 2.0, 6400.0);
        assert_eq!(area(&k), 6400.0);
    }
}
