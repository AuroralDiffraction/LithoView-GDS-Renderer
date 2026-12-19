//! Extrusion of chunks into triangle meshes with normalised height.
//!
//! Vertices store x, y, an inset direction and a bottom/knee/top role. The renderer
//! supplies each solid's z range and sidewall run, so changing a thickness or an angle
//! never touches a mesh.

use crate::geom::{signed_area2, Pt};
use crate::scene::Scene;

/// Bottom of the body, at the drawn polygon.
pub const ROLE_BOTTOM: u8 = 0;
/// Where the wall starts to lean. Same xy as the bottom.
pub const ROLE_KNEE: u8 = 1;
/// Top face. Drawn xy plus `inset * run`.
pub const ROLE_TOP: u8 = 2;

#[derive(Clone, Copy, Debug)]
pub struct Vertex {
    /// Cell coordinates in dbu. The top face is this point plus the inset.
    pub x: f32,
    pub y: f32,
    /// Inset direction, in dbu per dbu of run. Zero except on the top.
    pub ix: f32,
    pub iy: f32,
    /// Unit outward normal in the plane for walls; zero for caps.
    pub nx: f32,
    pub ny: f32,
    /// [`ROLE_BOTTOM`], [`ROLE_KNEE`] or [`ROLE_TOP`].
    pub role: u8,
    /// 1 when this wall vertex belongs to the sloped step, so its normal tilts.
    pub slope_wall: u8,
    /// Largest positive run, in dbu, before the top face collapses. Zero on the foot.
    pub limit: f32,
}

#[derive(Clone, Debug)]
pub struct MeshPart {
    pub solid: u16,
    /// Top caps alone, for the top view.
    pub caps: std::ops::Range<u32>,
    /// First index of the vertical foot. Drawers skip `foot..all.end` when the foot has no height.
    pub foot: u32,
    /// Complete closed body, including the foot.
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
    let (mut walls, mut foots, mut ring) = (Vec::new(), Vec::new(), Vec::new());
    for p in &sc.cells[cell].chunks[chunk].parts {
        let start = m.idx.len() as u32;
        walls.clear();
        foots.clear();
        for i in p.start..p.end {
            ring.clear();
            ring.extend_from_slice(sc.poly(cell, i as usize));
            if signed_area2(&ring) < 0.0 {
                ring.reverse();
            }
            extrude(&ring, tri.run(&ring), &mut m, &mut walls, &mut foots);
        }
        let caps = start..m.idx.len() as u32;
        m.idx.extend_from_slice(&walls);
        let foot = m.idx.len() as u32;
        m.idx.extend_from_slice(&foots);
        m.parts.push(MeshPart {
            solid: p.cov.solid,
            caps,
            foot,
            all: start..m.idx.len() as u32,
        });
    }
    m
}

/// `ring` must be counter-clockwise. Top caps go to `m.idx`, slope walls and the bottom
/// cap to `walls`, and the vertical foot to `foot`.
fn extrude(ring: &[Pt], (pts, tris): (&[Pt], &[u32]), m: &mut Mesh, walls: &mut Vec<u32>, foot: &mut Vec<u32>) {
    let insets = corner_insets(ring);
    let limit = collapse_limit(ring, &insets);
    let at = |p: Pt| point_inset(ring, &insets, p);
    let mut v = |p: Pt, n: [f32; 2], inset: [f32; 2], role: u8, slope: u8, lim: f32| {
        m.verts.push(Vertex {
            x: p[0] as f32,
            y: p[1] as f32,
            ix: inset[0],
            iy: inset[1],
            nx: n[0],
            ny: n[1],
            role,
            slope_wall: slope,
            limit: lim,
        });
        m.verts.len() as u32 - 1
    };
    let top = pts.iter().map(|&p| v(p, [0.0; 2], at(p), ROLE_TOP, 0, limit)).min().unwrap_or(0);
    let bot = pts.iter().map(|&p| v(p, [0.0; 2], [0.0; 2], ROLE_BOTTOM, 0, 0.0)).min().unwrap_or(0);
    for t in tris.chunks_exact(3) {
        walls.extend([bot + t[0], bot + t[2], bot + t[1]]);
    }
    let n = ring.len();
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        let (dx, dy) = (b[0] as f32 - a[0] as f32, b[1] as f32 - a[1] as f32);
        let l = dx.hypot(dy).max(1e-9);
        let outward = [dy / l, -dx / l];
        let (ia, ib) = (insets[i], insets[(i + 1) % n]);
        let q = [
            v(a, outward, [0.0; 2], ROLE_KNEE, 1, 0.0),
            v(b, outward, [0.0; 2], ROLE_KNEE, 1, 0.0),
            v(b, outward, ib, ROLE_TOP, 1, limit),
            v(a, outward, ia, ROLE_TOP, 1, limit),
        ];
        walls.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
        let f = [
            v(a, outward, [0.0; 2], ROLE_BOTTOM, 0, 0.0),
            v(b, outward, [0.0; 2], ROLE_BOTTOM, 0, 0.0),
            v(b, outward, [0.0; 2], ROLE_KNEE, 0, 0.0),
            v(a, outward, [0.0; 2], ROLE_KNEE, 0, 0.0),
        ];
        foot.extend([f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    m.idx.extend(tris.iter().map(|t| top + t));
}

/// Inward unit normal of a counter-clockwise edge.
pub fn inward_normal(a: Pt, b: Pt) -> [f32; 2] {
    let (dx, dy) = (b[0] as f32 - a[0] as f32, b[1] as f32 - a[1] as f32);
    let l = dx.hypot(dy).max(1e-9);
    [-dy / l, dx / l]
}

/// Bisector inset for each vertex of a counter-clockwise ring. Length is the factor that
/// moves each adjacent edge by one unit of run, clamped to twice that edge inset.
pub fn corner_insets(ring: &[Pt]) -> Vec<[f32; 2]> {
    let n = ring.len();
    (0..n)
        .map(|i| {
            let prev = inward_normal(ring[(i + n - 1) % n], ring[i]);
            let next = inward_normal(ring[i], ring[(i + 1) % n]);
            let (sx, sy) = (prev[0] + next[0], prev[1] + next[1]);
            let dot = prev[0] * next[0] + prev[1] * next[1];
            let denom = (1.0 + dot).max(1e-3);
            let (mut ox, mut oy) = (sx / denom, sy / denom);
            let m = ox.hypot(oy);
            if m > 2.0 {
                ox *= 2.0 / m;
                oy *= 2.0 / m;
            }
            [ox, oy]
        })
        .collect()
}

pub fn point_inset(ring: &[Pt], insets: &[[f32; 2]], p: Pt) -> [f32; 2] {
    if let Some(i) = ring.iter().position(|q| *q == p) {
        return insets[i];
    }
    let n = ring.len();
    for i in 0..n {
        let b = ring[(i + 1) % n];
        if on_segment(ring[i], b, p) {
            return inward_normal(ring[i], b);
        }
    }
    [0.0, 0.0]
}

fn on_segment(a: Pt, b: Pt, p: Pt) -> bool {
    let cross = (b[0] - a[0]) as i64 * (p[1] - a[1]) as i64 - (b[1] - a[1]) as i64 * (p[0] - a[0]) as i64;
    if cross != 0 {
        return false;
    }
    p[0] >= a[0].min(b[0]) && p[0] <= a[0].max(b[0]) && p[1] >= a[1].min(b[1]) && p[1] <= a[1].max(b[1])
}

/// Largest positive run, in the ring's units, before the offset polygon reverses.
pub fn collapse_limit(ring: &[Pt], insets: &[[f32; 2]]) -> f32 {
    let area0 = signed_area2(ring);
    if area0 <= 1e-6 || insets.len() != ring.len() {
        return 0.0;
    }
    let area_at = |s: f64| -> f64 {
        let pts: Vec<[f64; 2]> = ring.iter().zip(insets).map(|(p, i)| [p[0] as f64 + i[0] as f64 * s, p[1] as f64 + i[1] as f64 * s]).collect();
        let n = pts.len();
        let mut a = 0.0;
        for i in 0..n {
            let (p, q) = (pts[i], pts[(i + 1) % n]);
            a += p[0] * q[1] - q[0] * p[1];
        }
        a
    };
    let mut hi = 1.0_f64;
    while hi < 1.0e7 && area_at(hi) > area0 * 1.0e-4 {
        hi *= 2.0;
    }
    if area_at(hi) > area0 * 1.0e-4 {
        return hi as f32;
    }
    let mut lo = 0.0;
    for _ in 0..28 {
        let mid = (lo + hi) * 0.5;
        if area_at(mid) > area0 * 1.0e-4 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo as f32
}

/// Moves a counter-clockwise ring by `run` along its insets. `run` should already be clamped.
pub fn offset_ring(ring: &[Pt], insets: &[[f32; 2]], run: f64) -> Vec<[f64; 2]> {
    ring.iter().zip(insets).map(|(p, i)| [p[0] as f64 + i[0] as f64 * run, p[1] as f64 + i[1] as f64 * run]).collect()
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
        let k = [[0, 0], [100, 0], [100, 100], [0, 100], [0, 20], [20, 20], [20, 80], [80, 80], [80, 20], [0, 20]];
        assert_eq!(signed_area2(&k) / 2.0, 6400.0);
        assert_eq!(area(&k), 6400.0);
    }
}
