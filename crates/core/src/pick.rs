//! Ray picking, and camera moves that keep the orbit centre on the visible surface.
//!
//! Every move starts from what is actually under the cursor. The camera therefore pans at
//! the speed of the pointer, never passes through the surface it zooms towards, and never
//! gets below the wafer.

use crate::geom::{signed_area2, Pt, Rect, Xf};
use crate::mesh::{collapse_limit, corner_insets, offset_ring};
use crate::scene::Scene;
use crate::section::Section;
use crate::tech::Solid;
use crate::walk::{walk, Camera, Sink, View};
use glam::DVec3;

/// Lowest camera angle above the wafer plane, in degrees. Below it, most of the picture
/// would show the undersides of the metals. Cut faces are best seen straight on.
pub const MIN_ELEVATION: f64 = 10.0;
pub const MIN_ELEVATION_CUT: f64 = 2.0;
/// Closest distance to a surface in micrometres.
const MIN_DISTANCE: f64 = 0.3;

/// A cut through the model: the line (dbu) with the kept side on its left, and its faces.
pub type Cut<'a> = ([(f64, f64); 2], &'a Section);

/// How the 3D view shows the scene, as far as it matters for picking.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Look {
    /// Bodies close to the camera are faded, so moves go through them.
    pub fade: bool,
    /// The isolation fills the trenches up to the silicon surface.
    pub trench: bool,
}
/// Opacity of a body right in front of the camera.
pub const FADED: f32 = 0.12;

struct Ray<'a> {
    sc: &'a Scene,
    /// Start and direction in micrometres, with z already divided by the exaggeration.
    o: DVec3,
    d: DVec3,
    from: f64,
    best: f64,
    look: Look,
    /// Lowest z of any body.
    floor: f64,
    mask: u64,
    k: f64,
}

/// Parameter range in which a ray lies inside a rectangle.
fn clip(o: DVec3, d: DVec3, r: &Rect, mut a: f64, mut b: f64) -> Option<(f64, f64)> {
    for (o, d, lo, hi) in [(o.x, d.x, r.x0, r.x1), (o.y, d.y, r.y0, r.y1)] {
        if d.abs() < 1e-12 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let (u, v) = ((lo - o) / d, (hi - o) / d);
            a = a.max(u.min(v));
            b = b.min(u.max(v));
        }
    }
    (a <= b).then_some((a, b))
}

impl Ray<'_> {
    /// Nearest distance at which a body counts as a surface. Faint ones never do.
    fn reach(&self, s: &Solid) -> f64 {
        if self.sc.alpha3(s.layer, self.sc.tech.translucent) < 0.5 {
            f64::INFINITY
        } else if self.look.fade {
            self.sc.tech.fade_radius(s) * 0.6
        } else {
            0.0
        }
    }
    /// Range in which the ray is between two heights. The ray points downwards.
    fn between(&self, z0: f64, z1: f64) -> (f64, f64) {
        ((z1 - self.o.z) / self.d.z, (z0 - self.o.z) / self.d.z)
    }
    fn consider(&mut self, t: f64, reach: f64) {
        if t > self.from + 1e-9 && t < self.best && t >= reach {
            self.best = t;
        }
    }
    /// Vertical prism: the drawn polygon from `a` (top) to `b` (bottom) along the ray.
    fn hit_prism(&mut self, ring: &[Pt], xf: &Xf, a: f64, b: f64, reach: f64) {
        let (mut inside, mut wall) = (false, f64::INFINITY);
        let at = |q: &[i32; 2]| {
            let (x, y) = xf.apply(q[0] as f64, q[1] as f64);
            let (x, y) = (x * self.k - self.o.x, y * self.k - self.o.y);
            let l = self.d.x * self.d.x + self.d.y * self.d.y;
            ((x * self.d.x + y * self.d.y) / l.max(1e-18), y * self.d.x - x * self.d.y)
        };
        let mut p0 = at(&ring[ring.len() - 1]);
        for q in ring {
            let p1 = at(q);
            if (p0.1 > 0.0) != (p1.1 > 0.0) {
                let t = p0.0 + (p1.0 - p0.0) * p0.1 / (p0.1 - p1.1);
                if t < a {
                    inside = !inside;
                } else {
                    wall = wall.min(t);
                }
            }
            p0 = p1;
        }
        // A body around the starting point does not count, or zooming would get stuck.
        let t = if inside && a > self.from + 1e-9 {
            a
        } else if inside {
            f64::INFINITY
        } else {
            wall
        };
        if t < b {
            self.consider(t, reach);
        }
    }
    /// Sloped body: inset top face, sloped walls, and a vertical foot when the etch is partial.
    fn hit_taper(&mut self, ring: &[Pt], xf: &Xf, s: &Solid, reach: f64) {
        let mut ring = ring.to_vec();
        if signed_area2(&ring) < 0.0 {
            ring.reverse();
        }
        let insets = corner_insets(&ring);
        let limit = collapse_limit(&ring, &insets) as f64;
        let run = s.run_dbu(self.k);
        let run = if run > 0.0 { run.min(limit) } else { run };
        let top = offset_ring(&ring, &insets, run);
        let k = self.k;
        let knee_z = s.slope_from;
        let n = ring.len();
        let mut tris = Vec::new();
        for i in 0..n {
            let (a, b) = (ring[i], ring[(i + 1) % n]);
            let (ta, tb) = (top[i], top[(i + 1) % n]);
            let w = |x: f64, y: f64, z: f64| {
                let (x, y) = xf.apply(x, y);
                DVec3::new(x * k, y * k, z)
            };
            let ka = w(a[0] as f64, a[1] as f64, knee_z);
            let kb = w(b[0] as f64, b[1] as f64, knee_z);
            let ua = w(ta[0], ta[1], s.z1);
            let ub = w(tb[0], tb[1], s.z1);
            tris.push((ka, kb, ub));
            tris.push((ka, ub, ua));
        }
        for (p, q, r) in tris {
            if let Some(t) = hit_tri(self.o, self.d, p, q, r) {
                self.consider(t, reach);
            }
        }
        let t_top = (s.z1 - self.o.z) / self.d.z;
        if t_top.is_finite() {
            let p = self.o + self.d * t_top;
            let poly: Vec<[f64; 2]> = top
                .iter()
                .map(|q| {
                    let (x, y) = xf.apply(q[0], q[1]);
                    [x * self.k, y * self.k]
                })
                .collect();
            if inside_poly(&poly, p.x, p.y) {
                self.consider(t_top, reach);
            }
        }
        if !s.foot_degenerate() {
            let (a, b) = self.between(s.z0, s.slope_from);
            let (a, b) = (a.max(self.from), b.min(self.best));
            if a < b {
                self.hit_prism(&ring, xf, a, b, reach);
            }
        }
    }
}

fn inside_poly(poly: &[[f64; 2]], x: f64, y: f64) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn hit_tri(o: DVec3, d: DVec3, a: DVec3, b: DVec3, c: DVec3) -> Option<f64> {
    let ab = b - a;
    let ac = c - a;
    let p = d.cross(ac);
    let det = ab.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let tvec = o - a;
    let u = tvec.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tvec.cross(ab);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = ac.dot(q) * inv;
    (t > 1e-9).then_some(t)
}

struct Corridor {
    o: DVec3,
    d: DVec3,
    from: f64,
    to: f64,
    dbu: f64,
    focal: f64,
}
impl View for Corridor {
    fn visible(&self, r: &Rect) -> bool {
        clip(self.o, self.d, &r.scale(self.dbu), self.from, self.to).is_some()
    }
    fn px(&self, r: &Rect) -> f64 {
        let r = r.scale(self.dbu);
        let t = clip(self.o, self.d, &r, self.from, self.to).map_or(self.to, |v| v.0);
        r.w().max(r.h()) * self.focal / t.max(1e-6)
    }
}

impl Sink for Ray<'_> {
    fn chunk(&mut self, c: usize, i: usize, xf: &Xf, _: f64) {
        let sc = self.sc;
        for part in &sc.cells[c].chunks[i].parts {
            if self.mask >> part.cov.solid & 1 == 0 {
                continue;
            }
            let s = &sc.solids[part.cov.solid as usize];
            let reach = self.reach(s);
            let (a, b) = self.between(s.z0, s.z1);
            let (a, b) = (a.max(self.from), b.min(self.best));
            if a >= b || clip(self.o, self.d, &xf.rect(&part.cov.bbox).scale(self.k), a, b).is_none() {
                continue;
            }
            for pi in part.start..part.end {
                let ring = sc.poly(c, pi as usize);
                if clip(self.o, self.d, &xf.rect(&Rect::of_points(ring)).scale(self.k), a, b).is_none() {
                    continue;
                }
                if s.run_um().abs() > 1e-9 {
                    self.hit_taper(ring, xf, s, reach);
                } else {
                    self.hit_prism(ring, xf, a, b, reach);
                }
            }
        }
    }
    fn proxy(&mut self, solid: u16, r: &Rect, cov: f32) {
        let s = &self.sc.solids[solid as usize];
        let (a, b) = self.between(s.z0, s.z1);
        if cov > 0.4 {
            if let Some((t, _)) = clip(self.o, self.d, &r.scale(self.k), a.max(self.from), b.min(self.best)) {
                if t > self.from + 1e-9 && t >= self.reach(s) {
                    self.best = self.best.min(t);
                }
            }
        }
    }
}

/// First surface along a ray from the camera. `dir` need not be normalised. The result is
/// in camera space: micrometres, with z exaggerated.
pub fn pick(sc: &Scene, cam: &Camera, dir: DVec3, mask: u64, height_px: f64, cut: Option<Cut>, look: Look) -> Option<DVec3> {
    let zs = cam.z_scale;
    let eye = cam.eye();
    let dir = dir.normalize();
    if dir.z > -1e-4 {
        return None;
    }
    let (o, d) = (DVec3::new(eye.x, eye.y, eye.z / zs), DVec3::new(dir.x, dir.y, dir.z / zs));
    let range = sc.z_range(mask);
    let k = sc.dbu();
    let floor = range.0 + sc.tech.substrate;
    let mut from = 0.0f64;
    if let Some(([a, b], s)) = cut {
        // Everything on the viewer's side of the plane is gone.
        let u = DVec3::new(b.0 - a.0, b.1 - a.1, 0.0).normalize_or_zero();
        let n = DVec3::new(-u.y, u.x, 0.0);
        let side = n.dot(DVec3::new(o.x - a.0 * k, o.y - a.1 * k, 0.0));
        let speed = n.dot(d);
        if side < 0.0 {
            if speed <= 1e-12 {
                return None;
            }
            from = -side / speed;
            let p = o + d * from;
            let t = (p.x - s.from[0]) * u.x + (p.y - s.from[1]) * u.y;
            let silicon = p.z < if look.trench { 0.0 } else { -sc.tech.sti() } && sc.extent().scale(k).inflate(1e-6).touches(&Rect { x0: p.x, y0: p.y, x1: p.x, y1: p.y });
            let body = s.slabs.iter().any(|b| b.contains(t, p.z));
            if (silicon && p.z > range.0) || body {
                return Some(eye + dir * from);
            }
        }
    }
    let to = (floor - o.z) / d.z;
    if to <= from {
        return None;
    }
    let focal = height_px * 0.5 / (cam.fov_y.to_radians() * 0.5).tan();
    let mut ray = Ray {
        sc,
        o,
        d,
        from,
        best: to,
        look,
        floor,
        mask,
        k,
    };
    walk(sc, &Corridor { o, d, from, to, dbu: k, focal }, mask, 1.0, &mut ray);
    // Horizontal surfaces across the whole layout: isolation, or silicon without wells.
    let plane = |z: f64| {
        let t = (z - o.z) / d.z;
        let p = o + d * t;
        let e = sc.extent().scale(k);
        (t > from && p.x >= e.x0 && p.x <= e.x1 && p.y >= e.y0 && p.y <= e.y1).then_some(t)
    };
    if let Some(t) = plane(0.0).filter(|_| look.trench) {
        ray.best = ray.best.min(t);
    }
    let t = if ray.best < to - 1e-12 { Some(ray.best) } else { plane(-sc.tech.sti().min(-ray.floor)) };
    t.map(|t| eye + dir * t)
}

/// Camera moves. Each needs the scene, the visible bodies and the view's size in points.
pub struct Mover<'a> {
    pub sc: &'a Scene,
    pub mask: u64,
    pub size: (f64, f64),
    pub cut: Option<Cut<'a>>,
    pub look: Look,
}

impl Mover<'_> {
    /// Direction through a point of the view, measured from its centre (y down). Its length
    /// along the viewing direction is 1.
    pub fn ray(&self, cam: &Camera, at: (f64, f64)) -> DVec3 {
        let (r, u, f) = cam.basis();
        let k = 2.0 * (cam.fov_y.to_radians() * 0.5).tan() / self.size.1;
        f + r * (at.0 * k) - u * (at.1 * k)
    }
    pub fn pick(&self, cam: &Camera, at: (f64, f64)) -> Option<DVec3> {
        pick(self.sc, cam, self.ray(cam, at), self.mask, self.size.1, self.cut, self.look)
    }
    /// Point under the cursor, or where its ray meets the silicon surface, or a point at
    /// the current distance.
    pub fn anchor(&self, cam: &Camera, at: (f64, f64)) -> DVec3 {
        let (eye, ray) = (cam.eye(), self.ray(cam, at));
        self.pick(cam, at).unwrap_or_else(|| {
            let t = -eye.z / ray.z;
            let t = if ray.z < -1e-6 && t > 0.0 { t.min(cam.distance * 3.0) } else { cam.distance };
            eye + ray * t
        })
    }
    /// Moves the orbit centre to the surface in the middle of the view without changing
    /// the picture.
    pub fn settle(&self, cam: &mut Camera) {
        let eye = cam.eye();
        let p = self.anchor(cam, (0.0, 0.0));
        cam.distance = (p - eye).dot(cam.basis().2).max(1e-3);
        cam.target = eye + cam.basis().2 * cam.distance;
    }
    /// Corners of the box that holds the layout.
    fn bounds(&self, cam: &Camera) -> (DVec3, DVec3) {
        let e = self.sc.extent().scale(self.sc.dbu());
        let z = self.sc.z_range(self.mask);
        let lo = DVec3::new(e.x0, e.y0, (z.0 + self.sc.tech.substrate) * cam.z_scale);
        (lo, DVec3::new(e.x1, e.y1, z.1.max(0.0) * cam.z_scale).max(lo))
    }
    /// Keeps the centre of the view over the layout and the camera above the wafer.
    pub fn limit(&self, cam: &mut Camera) {
        cam.elevation = cam.elevation.clamp(if self.cut.is_some() { MIN_ELEVATION_CUT } else { MIN_ELEVATION }, 89.9);
        let (lo, hi) = self.bounds(cam);
        if cam.target.clamp(lo, hi) == cam.target {
            return;
        }
        // Sliding the centre along the line of sight leaves the picture as it is. Only when
        // that line misses the layout does the camera have to move.
        let (eye, f) = (cam.eye(), cam.basis().2);
        let (mut from, mut to) = (1e-3, f64::INFINITY);
        for i in 0..3 {
            if f[i].abs() > 1e-12 {
                let (a, b) = ((lo[i] - eye[i]) / f[i], (hi[i] - eye[i]) / f[i]);
                (from, to) = (a.min(b).max(from), a.max(b).min(to));
            } else if eye[i] < lo[i] || eye[i] > hi[i] {
                to = f64::NEG_INFINITY;
            }
        }
        if from <= to {
            cam.distance = cam.distance.clamp(from, to);
            cam.target = eye + f * cam.distance;
        }
        cam.target = cam.target.clamp(lo, hi);
    }
    pub fn orbit(&self, cam: &mut Camera, dx: f64, dy: f64) {
        cam.azimuth -= dx * 0.35;
        cam.elevation += dy * 0.35;
        self.limit(cam);
    }
    /// Moves parallel to the wafer so that the grabbed point stays under the cursor.
    pub fn pan(&self, cam: &mut Camera, grabbed: DVec3, dx: f64, dy: f64) {
        let (r, _, f) = cam.basis();
        let depth = (grabbed - cam.eye()).dot(f).max(1e-3);
        let k = 2.0 * depth * (cam.fov_y.to_radians() * 0.5).tan() / self.size.1;
        let ahead = DVec3::new(-r.y, r.x, 0.0);
        // At grazing angles a true grab would race towards the horizon.
        let slope = cam.elevation.to_radians().sin().max(0.35);
        cam.target += ahead * (dy * k / slope) - r * (dx * k);
        self.limit(cam);
    }
    /// Scales the distance to the surface under the cursor by `k`.
    pub fn zoom(&self, cam: &mut Camera, at: (f64, f64), k: f64) {
        let p = self.grip(cam, at);
        self.zoom_to(cam, p, k);
    }
    /// The point a zoom at the cursor heads for. One turn of the wheel lasts many frames and
    /// must keep this point: what is under the cursor can change from a wire to a layer far
    /// below it with every frame, above all in the exploded view, and the speed with it.
    pub fn grip(&self, cam: &mut Camera, at: (f64, f64)) -> DVec3 {
        self.settle(cam);
        self.limit(cam);
        // Beside the layout, its nearest part: heading for empty space would lose sight of it.
        let (lo, hi) = self.bounds(cam);
        self.pick(cam, at).unwrap_or_else(|| (cam.eye() + self.ray(cam, at) * cam.distance).clamp(lo, hi))
    }
    /// Scales the distance to `p` by `k`, and with it the distance to the orbit centre, so
    /// the camera moves along one straight line.
    pub fn zoom_to(&self, cam: &mut Camera, p: DVec3, k: f64) {
        let eye = cam.eye();
        let e = self.sc.extent();
        let z = self.sc.z_range(self.mask);
        // Far enough to see the whole die, back side included.
        let most = (e.w().max(e.h()) * self.sc.dbu()).max(z.1 * cam.z_scale - self.sc.die_bottom(self.mask, cam.z_scale)) * 4.0 + 5.0;
        let d = (p - eye).length().max(1e-9);
        let k = (k * d).clamp(MIN_DISTANCE.min(d), most.max(d * 0.9)) / d;
        if k == 1.0 {
            return;
        }
        let fwd = cam.basis().2;
        cam.distance = (cam.distance * k).max(1e-3);
        cam.target = p + (eye - p) * k + fwd * cam.distance;
        self.limit(cam);
    }
    /// The camera for a stack that has grown or shrunk since `start`, when it spanned the
    /// heights `was` (um): what stood on the visible part of the wafer stays in view. The
    /// chip moves down (or up) as far as that takes, and away only when it no longer fits.
    pub fn follow_stack(&self, start: &Camera, was: (f64, f64)) -> Camera {
        let mut cam = *start;
        let (eye, (r, u, f)) = (start.eye(), start.basis());
        let e = self.sc.extent().scale(self.sc.dbu());
        // The part of the wafer in view, at the height of the orbit centre.
        let (w, h) = self.size;
        let mut seen = Rect::EMPTY;
        for (x, y) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            let ray = self.ray(start, (x * w, y * h));
            let t = (start.target.z - eye.z) / ray.z;
            let p = eye + ray * if ray.z < -1e-6 && t > 0.0 { t.min(start.distance * 1e3) } else { start.distance * 1e3 };
            seen.add(p.x, p.y);
        }
        let mut seen = seen.intersect(&e);
        if seen.is_empty() {
            seen = Rect::new(start.target.x, start.target.y, start.target.x, start.target.y);
        }
        // How far the corners reach beyond a side of the view with slope `t`: the camera has
        // to move that far sideways, less `t` for each step back.
        let beyond = |z: (f64, f64), side: DVec3, t: f64| {
            let mut most = f64::NEG_INFINITY;
            for x in [seen.x0, seen.x1] {
                for y in [seen.y0, seen.y1] {
                    for z in [z.0, z.1] {
                        let v = DVec3::new(x, y, z * start.z_scale) - eye;
                        most = most.max(v.dot(side) - t * v.dot(f));
                    }
                }
            }
            most
        };
        // Room for the controls above and the hint below. What was outside at first may stay so.
        let t = (start.fov_y.to_radians() * 0.5).tan();
        let inset = |px: f64| t * (1.0 - 2.0 * px / h).max(0.6);
        let now = self.sc.z_range(self.mask);
        let need = |side: DVec3, t: f64| beyond(now, side, t) - beyond(was, side, t).max(0.0);
        let (top, bottom, wide) = (inset(44.0), inset(30.0), t * w / h * 0.94);
        let (a, b, c, d) = (need(u, top), need(-u, bottom), need(r, wide), need(-r, wide));
        let back = ((a + b) / (top + bottom)).max((c + d) / (2.0 * wide)).max(0.0);
        // The smallest move that satisfies both sides.
        let slide = |a: f64, b: f64| if a > 0.0 { a } else if b > 0.0 { -b } else { 0.0 };
        cam.target += u * slide(a - top * back, b - bottom * back) + r * slide(c - wide * back, d - wide * back) - f * back;
        self.limit(&mut cam);
        cam
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{demo, OpenOpts, Session};
    use crate::walk::Camera;

    fn setup() -> (Session, Camera) {
        let s = Session::from_library("d".into(), demo::array(64, 64), &OpenOpts::default()).unwrap();
        let cam = Camera::fit(&s.scene.extent().scale(1e-3), (0.0, 3.0), 30.0, 35.0, 1.0, 1.5);
        (s, cam)
    }

    /// Thousands of random moves never bring the camera to or below a surface, and the
    /// grabbed point follows the cursor.
    #[test]
    fn camera_stays_above_the_wafer() {
        for look in [Look::default(), Look { fade: true, trench: true }] {
            let (s, mut cam) = setup();
            let sc = &s.scene;
            let m = Mover {
                sc,
                mask: sc.visible_mask(false),
                size: (900.0, 600.0),
                cut: None,
                look,
            };
            let mut seed = 5u64;
            let mut rnd = |a: f64, b: f64| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                a + (b - a) * (seed >> 33) as f64 / 2f64.powi(31)
            };
            let e = sc.extent().scale(1e-3);
            for _ in 0..4000 {
                let at = (rnd(-440.0, 440.0), rnd(-290.0, 290.0));
                match rnd(0.0, 3.0) as i32 {
                    0 => {
                        m.settle(&mut cam);
                        m.orbit(&mut cam, rnd(-200.0, 200.0), rnd(-200.0, 200.0));
                    }
                    1 => {
                        let p = m.anchor(&cam, at);
                        let before = cam.eye();
                        m.pan(&mut cam, p, rnd(-40.0, 40.0), rnd(-40.0, 40.0));
                        let depth = (p - before).length();
                        assert!((cam.eye() - before).length() < depth * 0.6 + e.w(), "jump");
                    }
                    _ => m.zoom(&mut cam, at, rnd(-1.0, 1.0).exp()),
                }
                assert!(cam.elevation >= MIN_ELEVATION);
                assert!(cam.eye().z > if look.trench { 0.0 } else { -sc.tech.sti() }, "{:?}", cam.eye());
                assert!(cam.target.x >= e.x0 && cam.target.x <= e.x1 && cam.target.y >= e.y0 && cam.target.y <= e.y1);
            }
        }
    }

    /// Turning the wheel moves the picture evenly: no frame moves the camera much further,
    /// or in another direction, than the frame before it.
    #[test]
    fn zoom_is_smooth_when_exploded() {
        let (mut s, _) = setup();
        for explode in [0.0, 0.6, 1.5] {
            s.scene.explode = explode;
            s.scene.restack();
            let sc = &s.scene;
            let mask = sc.visible_mask(false);
            let m = Mover { sc, mask, size: (900.0, 600.0), cut: None, look: Look { fade: false, trench: true } };
            let mut worst = 0.0f64;
            for (i, k) in [0.97, 1.03].into_iter().cycle().take(40).enumerate() {
                let start = Camera::fit(&sc.extent().scale(1e-3), sc.z_range(mask), 30.0, 10.0 + i as f64 * 2.0, 1.0, 1.5);
                let at = ((i * 97 % 800) as f64 - 400.0, (i * 61 % 560) as f64 - 280.0);
                let mut cam = start;
                if k > 1.0 {
                    m.zoom(&mut cam, at, 0.2);
                }
                let p = m.grip(&mut cam, at);
                let mut last: Option<DVec3> = None;
                for _ in 0..40 {
                    let eye = cam.eye();
                    m.zoom_to(&mut cam, p, k);
                    let step = cam.eye() - eye;
                    if let Some(l) = last.filter(|l| l.length() > 1e-3) {
                        worst = worst.max((step - l * k).length() / l.length());
                    }
                    last = Some(step);
                }
            }
            assert!(worst < 0.1, "exploded by {explode}: {worst}");
        }
    }

    /// Exploding keeps the whole stack in view, evenly, and going back restores the view.
    #[test]
    fn exploding_keeps_the_stack_in_view() {
        let (mut s, _) = setup();
        let size = (900.0, 600.0);
        for (elevation, closer) in [(10.0, 1.0), (35.0, 1.0), (89.9, 1.0), (35.0, 0.2)] {
            s.scene.explode = 0.0;
            s.scene.restack();
            let mask = s.scene.visible_mask(false);
            let was = s.scene.z_range(mask);
            let e = s.scene.extent().scale(1e-3);
            let mut start = Camera::fit(&e, was, 30.0, elevation, 1.0, 1.5);
            start.distance *= closer;
            let mut last = start;
            let mut step = 0.0;
            for i in 0..=75 {
                s.scene.explode = i as f64 * 0.02;
                s.scene.restack();
                let sc = &s.scene;
                let m = Mover { sc, mask, size, cut: None, look: Look::default() };
                let cam = m.follow_stack(&start, was);
                if i == 0 {
                    assert!((cam.eye() - start.eye()).length() < 1e-9);
                }
                let moved = (cam.eye() - last.eye()).length();
                assert!(moved < step * 2.0 + e.w() * 0.08, "{elevation} {closer} {i}: {step} {moved}");
                (step, last) = (moved, cam);
                // The column over the middle of the view, or the whole chip.
                let z = sc.z_range(mask);
                let (r, u, f) = cam.basis();
                let half = (cam.fov_y.to_radians() * 0.5).tan();
                let spots = if closer < 1.0 { vec![(start.target.x, start.target.y)] } else { vec![(e.x0, e.y0), (e.x1, e.y0), (e.x1, e.y1), (e.x0, e.y1)] };
                for (x, y) in spots {
                    for z in [z.0, z.1] {
                        let v = DVec3::new(x, y, z) - cam.eye();
                        let (px, py) = (v.dot(r) / v.dot(f) / half / 1.5, v.dot(u) / v.dot(f) / half);
                        assert!(v.dot(f) > 0.0 && px.abs() < 1.0 && py.abs() < 1.0, "{elevation} {closer} {i}: {px} {py}");
                    }
                }
            }
        }
    }

    /// Fading lets the camera zoom through the wires down to the devices.
    #[test]
    fn zooms_through_faded_layers() {
        let (s, start) = setup();
        let sc = &s.scene;
        let lowest = |look| {
            let m = Mover {
                sc,
                mask: sc.visible_mask(false),
                size: (900.0, 600.0),
                cut: None,
                look,
            };
            let mut cam = start;
            (0..200).for_each(|_| m.zoom(&mut cam, (0.0, 0.0), 0.9));
            cam.eye().z
        };
        let faded = lowest(Look { fade: true, trench: true });
        assert!(faded > 0.0 && faded < 0.6, "{faded}");
        assert!(lowest(Look::default()) >= faded);
    }

    #[test]
    fn pan_and_zoom_follow_the_cursor() {
        let (s, mut cam) = setup();
        let sc = &s.scene;
        let m = Mover {
            sc,
            mask: sc.visible_mask(false),
            size: (900.0, 600.0),
            cut: None,
            look: Look::default(),
        };
        // Screen position of a world point.
        let project = |c: &Camera, p: DVec3| {
            let (r, u, f) = c.basis();
            let v = p - c.eye();
            let k = 300.0 / (c.fov_y.to_radians() * 0.5).tan() / v.dot(f);
            (v.dot(r) * k, -v.dot(u) * k)
        };
        m.zoom(&mut cam, (20.0, 10.0), 0.3);
        let at = (60.0, 40.0);
        let p = m.anchor(&cam, at);
        m.zoom(&mut cam, at, 0.5);
        let q = project(&cam, p);
        assert!((q.0 - at.0).hypot(q.1 - at.1) < 0.5, "{q:?}");
        m.pan(&mut cam, p, 30.0, 0.0);
        let q = project(&cam, p);
        assert!((q.0 - 90.0).hypot(q.1 - 40.0) < 1.0, "{q:?}");
    }

    /// The first surface from above is the highest body at that place.
    #[test]
    fn picks_the_top_surface() {
        let (s, mut cam) = setup();
        let sc = &s.scene;
        cam.elevation = 89.9;
        let at = |x: f64, y: f64, layers: &[&str]| {
            let mut c = cam;
            c.target = DVec3::new(x, y, 0.0);
            c.distance = 20.0;
            let mask = s.mask(&layers.iter().map(|v| v.to_string()).collect::<Vec<_>>(), &[], false).unwrap();
            pick(sc, &c, c.basis().2, mask, 600.0, None, Look::default()).map(|p| p.z)
        };
        let z = |id: &str| sc.solids.iter().find(|b| sc.tech.layers[b.layer].id == id).unwrap().z1;
        assert!((at(0.7, 0.7, &["poly", "nwell", "pwell", "active"]).unwrap() - z("poly")).abs() < 0.02);
        assert!((at(0.3, 0.7, &["poly", "nwell", "pwell", "active"]).unwrap() - 0.0).abs() < 0.02);
        assert!((at(0.05, 1.2, &["poly", "nwell", "pwell", "active"]).unwrap() + sc.tech.sti()).abs() < 0.02);
    }
}
