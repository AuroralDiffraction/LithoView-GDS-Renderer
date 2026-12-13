//! View-dependent traversal shared by every renderer.
//!
//! [`walk`] skips subtrees that are outside the view or contain only hidden layers,
//! and replaces subtrees smaller than `min_px` pixels with coverage boxes. Its cost
//! follows the number of visible pixels, not the flattened size of the layout.

use crate::geom::{Rect, Xf};
use crate::scene::{array_rect, Cov, Inst, Scene};
use glam::{DVec3, DVec4};

pub trait View {
    /// May the top-level rectangle (dbu) be visible?
    fn visible(&self, r: &Rect) -> bool;
    /// Projected size of its longer side in pixels.
    fn px(&self, r: &Rect) -> f64;
}

pub trait Sink {
    /// Draw chunk `chunk` of cell `cell` in full. `px` is its projected size.
    fn chunk(&mut self, cell: usize, chunk: usize, xf: &Xf, px: f64);
    /// Draw a box for `solid` that stands for detail covering `cov` (0 to 1) of it.
    fn proxy(&mut self, solid: u16, r: &Rect, cov: f32);
}

pub fn walk(sc: &Scene, view: &impl View, mask: u64, min_px: f64, sink: &mut impl Sink) {
    Walk { sc, view, mask, min_px, sink }.cell(sc.top, &Xf::ID);
}

struct Walk<'a, V, S> {
    sc: &'a Scene,
    view: &'a V,
    mask: u64,
    min_px: f64,
    sink: &'a mut S,
}

impl<V: View, S: Sink> Walk<'_, V, S> {
    fn cell(&mut self, c: usize, xf: &Xf) {
        let cell = &self.sc.cells[c];
        if cell.mask & self.mask == 0 {
            return;
        }
        let r = xf.rect(&cell.bbox);
        if !self.view.visible(&r) {
            return;
        }
        if self.coarse(&r, cell.flat, 2.0) {
            return self.boxes(&cell.cov, xf);
        }
        for (i, ch) in cell.chunks.iter().enumerate() {
            if ch.mask & self.mask == 0 {
                continue;
            }
            let r = xf.rect(&ch.bbox);
            if !self.view.visible(&r) {
                continue;
            }
            if self.coarse(&r, ch.polys() as f64, 4.0) {
                for p in &ch.parts {
                    self.boxes(std::slice::from_ref(&p.cov), xf);
                }
            } else {
                self.sink.chunk(c, i, xf, self.view.px(&r));
            }
        }
        if !cell.nodes.is_empty() {
            self.node(c, 0, xf);
        }
    }

    fn node(&mut self, c: usize, n: usize, xf: &Xf) {
        let cell = &self.sc.cells[c];
        let node = &cell.nodes[n];
        if node.mask & self.mask == 0 {
            return;
        }
        let r = xf.rect(&node.bbox);
        if !self.view.visible(&r) {
            return;
        }
        if self.view.px(&r) < self.min_px {
            return self.boxes(&node.cov, xf);
        }
        if node.child != 0 {
            self.node(c, node.child as usize, xf);
            self.node(c, node.child as usize + 1, xf);
            return;
        }
        for t in &cell.insts[node.start as usize..node.end as usize] {
            if t.cols == 1 && t.rows == 1 {
                self.cell(t.cell as usize, &xf.mul(&t.xf));
            } else {
                self.array(t, xf, (0, t.cols), (0, t.rows));
            }
        }
    }

    /// Halves the array until each part is off screen, tiny, or a single placement.
    fn array(&mut self, t: &Inst, xf: &Xf, c: (u32, u32), r: (u32, u32)) {
        let child = &self.sc.cells[t.cell as usize];
        if child.mask & self.mask == 0 {
            return;
        }
        let (nc, nr) = (c.1 - c.0, r.1 - r.0);
        if nc == 1 && nr == 1 {
            let (i, j) = (c.0 as f64, r.0 as f64);
            let x = t.xf.shifted(t.col[0] * i + t.row[0] * j, t.col[1] * i + t.row[1] * j);
            return self.cell(t.cell as usize, &xf.mul(&x));
        }
        let b = xf.rect(&array_rect(&t.xf.rect(&child.bbox), t.col, t.row, c, r));
        if !self.view.visible(&b) {
            return;
        }
        if self.coarse(&b, child.flat * nc as f64 * nr as f64, 2.0) {
            let k = t.xf.det().abs() * nc as f64 * nr as f64;
            for cov in &child.cov {
                let bbox = array_rect(&t.xf.rect(&cov.bbox), t.col, t.row, c, r);
                self.boxes(&[Cov { solid: cov.solid, bbox, area: cov.area * k }], xf);
            }
            return;
        }
        let (w, h) = (nc as f64 * t.col[0].hypot(t.col[1]), nr as f64 * t.row[0].hypot(t.row[1]));
        if nr == 1 || (nc > 1 && w >= h) {
            let m = c.0 + nc / 2;
            self.array(t, xf, (c.0, m), r);
            self.array(t, xf, (m, c.1), r);
        } else {
            let m = r.0 + nr / 2;
            self.array(t, xf, c, (r.0, m));
            self.array(t, xf, c, (m, r.1));
        }
    }

    /// Is the content too fine to show? True below `min_px`, and up to `slack` times that
    /// size when several polygons share each pixel. This bounds the number of polygons
    /// drawn by the number of pixels instead of the size of the layout.
    fn coarse(&self, r: &Rect, polys: f64, slack: f64) -> bool {
        let px = self.view.px(r);
        px < self.min_px
            || px < slack * self.min_px
                && polys > 2.0 * px * px * r.w().min(r.h()) / r.w().max(r.h()).max(1e-9)
    }

    fn boxes(&mut self, cov: &[Cov], xf: &Xf) {
        for c in cov {
            if self.mask >> c.solid & 1 == 1 && c.bbox.area() > 0.0 {
                let f = (c.area / c.bbox.area()).min(1.0) as f32;
                self.sink.proxy(c.solid, &xf.rect(&c.bbox), f);
            }
        }
    }
}

/// Orthographic view from the top.
#[derive(Clone, Copy, Debug)]
pub struct View2 {
    /// Visible window in dbu.
    pub rect: Rect,
    pub px_per_dbu: f64,
}

impl View for View2 {
    fn visible(&self, r: &Rect) -> bool {
        self.rect.touches(r)
    }
    fn px(&self, r: &Rect) -> f64 {
        r.w().max(r.h()) * self.px_per_dbu
    }
}

/// Orbit camera. World units are micrometres, z is up.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub target: DVec3,
    /// Degrees. 0 looks along +y, increasing turns the camera counter-clockwise.
    pub azimuth: f64,
    /// Degrees above the wafer plane.
    pub elevation: f64,
    pub distance: f64,
    pub fov_y: f64,
    /// Vertical exaggeration.
    pub z_scale: f64,
}

impl Camera {
    /// Frames `r` (um) from the given direction.
    pub fn fit(r: &Rect, z: (f64, f64), azimuth: f64, elevation: f64, z_scale: f64, aspect: f64) -> Camera {
        let (cx, cy) = r.center();
        let (z0, z1) = (z.0 * z_scale, z.1 * z_scale);
        let mut cam = Camera {
            target: DVec3::new(cx, cy, (z0 + z1) * 0.5),
            azimuth,
            elevation,
            distance: 1.0,
            fov_y: 35.0,
            z_scale,
        };
        // Smallest distance at which all eight corners are inside the view.
        let (right, up, fwd) = cam.basis();
        let t = (cam.fov_y.to_radians() * 0.5).tan();
        let mut d = 1e-3f64;
        for x in [r.x0, r.x1] {
            for y in [r.y0, r.y1] {
                for z in [z0, z1] {
                    let v = DVec3::new(x, y, z) - cam.target;
                    let need = (v.dot(right).abs() / (t * aspect)).max(v.dot(up).abs() / t);
                    d = d.max(need - v.dot(fwd));
                }
            }
        }
        cam.distance = d * 1.06;
        cam
    }

    /// Right, up and forward unit vectors.
    pub fn basis(&self) -> (DVec3, DVec3, DVec3) {
        let (sa, ca) = self.azimuth.to_radians().sin_cos();
        let (se, ce) = self.elevation.to_radians().sin_cos();
        let fwd = DVec3::new(-sa * ce, ca * ce, -se);
        let right = DVec3::new(ca, sa, 0.0);
        (right, right.cross(fwd), fwd)
    }
    pub fn eye(&self) -> DVec3 {
        self.target - self.basis().2 * self.distance
    }
}

/// Perspective view for culling and level of detail.
#[derive(Clone, Copy, Debug)]
pub struct View3 {
    eye: DVec3,
    planes: [DVec4; 5],
    focal: f64,
    z: (f64, f64),
    dbu: f64,
    /// Optional limits of the drawn region, in dbu.
    pub region: Option<Rect>,
}

impl View3 {
    /// `z` is the unscaled z range of the scene.
    pub fn new(cam: &Camera, width: f64, height: f64, z: (f64, f64), dbu: f64) -> View3 {
        let (r, u, f) = cam.basis();
        let eye = cam.eye();
        let t = (cam.fov_y.to_radians() * 0.5).tan();
        let a = t * width / height;
        let plane = |n: DVec3| n.extend(-n.dot(eye));
        View3 {
            eye,
            planes: [plane(f), plane(f * a + r), plane(f * a - r), plane(f * t + u), plane(f * t - u)],
            focal: height * 0.5 / t,
            z: (z.0 * cam.z_scale, z.1 * cam.z_scale),
            dbu,
            region: None,
        }
    }
}

impl View for View3 {
    fn visible(&self, r: &Rect) -> bool {
        if self.region.is_some_and(|q| !q.touches(r)) {
            return false;
        }
        let r = r.scale(self.dbu);
        self.planes.iter().all(|p| {
            // The corner farthest along the plane normal.
            let x = if p.x > 0.0 { r.x1 } else { r.x0 };
            let y = if p.y > 0.0 { r.y1 } else { r.y0 };
            let z = if p.z > 0.0 { self.z.1 } else { self.z.0 };
            p.x * x + p.y * y + p.z * z + p.w >= 0.0
        })
    }
    fn px(&self, r: &Rect) -> f64 {
        let r = r.scale(self.dbu);
        let d = DVec3::new(
            (r.x0 - self.eye.x).max(self.eye.x - r.x1).max(0.0),
            (r.y0 - self.eye.y).max(self.eye.y - r.y1).max(0.0),
            (self.z.0 - self.eye.z).max(self.eye.z - self.z.1).max(0.0),
        );
        r.w().max(r.h()) * self.focal / d.length().max(1e-6)
    }
}

/// Counts what a view would draw.
#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub chunks: usize,
    pub polys: usize,
    pub proxies: usize,
}

pub struct Counter<'a>(pub &'a Scene, pub Stats);

impl Sink for Counter<'_> {
    fn chunk(&mut self, c: usize, i: usize, _: &Xf, _: f64) {
        self.1.chunks += 1;
        self.1.polys += self.0.cells[c].chunks[i].parts.iter().map(|p| (p.end - p.start) as usize).sum::<usize>();
    }
    fn proxy(&mut self, _: u16, _: &Rect, _: f32) {
        self.1.proxies += 1;
    }
}
