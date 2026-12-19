//! Perspective software renderer, so 3D images work without a GPU or display.
//!
//! Triangles are rasterised in parallel into a lock-free buffer whose 64-bit entries
//! hold depth in the high half and colour in the low half.

use crate::geom::{Rect, Xf};
use crate::image::Image;
use crate::mesh::{chunk_mesh, Mesh};
use crate::scene::Scene;
use crate::section::{self, Section, SILICON, STI};
use crate::walk::{walk, Camera, Sink, View3};
use glam::DVec3;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Debug)]
pub struct Opts3d {
    pub width: usize,
    pub height: usize,
    pub camera: Camera,
    pub background: [u8; 3],
    pub mask: u64,
    pub min_px: f64,
    /// Samples per pixel side.
    pub aa: usize,
    pub substrate: bool,
    /// Draw every layer with its `glass` opacity.
    pub translucent: bool,
    /// Region in dbu. Geometry is cut cleanly at its sides.
    pub region: Option<Rect>,
    /// Removes everything to the right of the line from the first to the second point (dbu).
    pub cut: Option<[(f64, f64); 2]>,
}

/// Keeps points with `n.p + w >= 0` (um).
#[derive(Clone, Copy)]
struct Plane {
    n: DVec3,
    w: f64,
}

struct Raster<'a> {
    w: usize,
    h: usize,
    px: &'a [AtomicU64],
    eye: DVec3,
    basis: (DVec3, DVec3, DVec3),
    focal: f64,
    near: f64,
}

const FAR: u64 = u64::MAX;

impl Raster<'_> {
    /// Draws a convex polygon given in world coordinates.
    fn poly(&self, pts: &[DVec3], rgb: [u8; 3], cov: f32, clips: &[Plane]) {
        let mut a: Vec<DVec3> = pts.iter().map(|p| *p - self.eye).collect();
        let mut b = Vec::with_capacity(a.len() + 4);
        let near = Plane { n: self.basis.2, w: -self.near };
        for (i, c) in std::iter::once(&near).chain(clips).enumerate() {
            let w = if i == 0 { c.w } else { c.w + c.n.dot(self.eye) };
            if a.iter().all(|p| c.n.dot(*p) + w >= 0.0) {
                continue;
            }
            b.clear();
            for k in 0..a.len() {
                let (p, q) = (a[k], a[(k + 1) % a.len()]);
                let (dp, dq) = (c.n.dot(p) + w, c.n.dot(q) + w);
                if dp >= 0.0 {
                    b.push(p);
                }
                if (dp >= 0.0) != (dq >= 0.0) {
                    b.push(p + (q - p) * (dp / (dp - dq)));
                }
            }
            std::mem::swap(&mut a, &mut b);
            if a.len() < 3 {
                return;
            }
        }
        // Screen position and inverse depth; the latter is linear on screen.
        let s: Vec<[f64; 3]> = a
            .iter()
            .map(|p| {
                let iz = 1.0 / p.dot(self.basis.2);
                [self.w as f64 * 0.5 + p.dot(self.basis.0) * iz * self.focal, self.h as f64 * 0.5 - p.dot(self.basis.1) * iz * self.focal, iz]
            })
            .collect();
        for i in 1..s.len() - 1 {
            self.tri(s[0], s[i], s[i + 1], rgb, cov);
        }
    }

    fn tri(&self, a: [f64; 3], b: [f64; 3], c: [f64; 3], rgb: [u8; 3], cov: f32) {
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if area.abs() < 1e-12 {
            return;
        }
        let y0 = a[1].min(b[1]).min(c[1]).max(0.0);
        let y1 = a[1].max(b[1]).max(c[1]).min(self.h as f64);
        let x0 = a[0].min(b[0]).min(c[0]);
        let x1 = a[0].max(b[0]).max(c[0]);
        if y0 >= y1 || x1 <= 0.0 || x0 >= self.w as f64 {
            return;
        }
        let dzdx = ((b[2] - a[2]) * (c[1] - a[1]) - (c[2] - a[2]) * (b[1] - a[1])) / area;
        let dzdy = ((c[2] - a[2]) * (b[0] - a[0]) - (b[2] - a[2]) * (c[0] - a[0])) / area;
        let col = (rgb[0] as u64) << 16 | (rgb[1] as u64) << 8 | rgb[2] as u64;
        let edges = [(a, b), (b, c), (c, a)];
        let mut y = (y0 - 0.5).ceil().max(0.0) as usize;
        while (y as f64 + 0.5) < y1 && y < self.h {
            let yc = y as f64 + 0.5;
            let (mut l, mut r) = (f64::INFINITY, f64::NEG_INFINITY);
            for (p, q) in edges {
                if (p[1] <= yc) != (q[1] <= yc) {
                    let x = p[0] + (q[0] - p[0]) * (yc - p[1]) / (q[1] - p[1]);
                    l = l.min(x);
                    r = r.max(x);
                }
            }
            if l < r {
                let xs = (l - 0.5).ceil().max(0.0) as usize;
                let xe = ((r - 0.5).ceil().max(0.0) as usize).min(self.w);
                let mut iz = a[2] + (xs as f64 + 0.5 - a[0]) * dzdx + (yc - a[1]) * dzdy;
                for x in xs..xe {
                    if cov >= 1.0 || hash(x, y, rgb) < cov {
                        // Larger inverse depth is closer. Positive f32 bits sort like numbers.
                        let d = !(iz.max(0.0) as f32).to_bits() as u64;
                        self.px[y * self.w + x].fetch_min(d << 32 | col, Relaxed);
                    }
                    iz += dzdx;
                }
            }
            y += 1;
        }
    }
}

/// Ordered dither threshold (4x4 Bayer), so partial coverage averages out when downsampled.
/// Colours shift the pattern, so that translucent layers do not hide each other.
fn hash(x: usize, y: usize, rgb: [u8; 3]) -> f32 {
    const B: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
    let k = rgb.iter().fold(7usize, |k, v| k * 31 + *v as usize);
    (B[(y + k / 4) & 3][(x + k) & 3] as f32 + 0.5) / 16.0
}

/// Shaded colour for a world normal: a fixed key light plus a light at the viewer, so
/// that no visible side goes black.
pub fn shade(c: [u8; 3], n: DVec3, fwd: DVec3) -> [u8; 3] {
    let l = DVec3::new(-0.42, -0.58, 0.70).normalize();
    let k = 0.42 + 0.10 * n.z + 0.34 * n.dot(l).max(0.0) + 0.26 * (-n.dot(fwd)).max(0.0);
    c.map(|v| (v as f64 * k).clamp(0.0, 255.0) as u8)
}

#[derive(Default)]
struct Items {
    chunks: Vec<(usize, usize, Xf)>,
    boxes: Vec<(u16, Rect, f32)>,
}
impl Sink for Items {
    fn chunk(&mut self, c: usize, i: usize, xf: &Xf, _: f64) {
        self.chunks.push((c, i, *xf));
    }
    fn proxy(&mut self, s: u16, r: &Rect, cov: f32) {
        self.boxes.push((s, *r, cov));
    }
}

/// The four sides of a region, oriented so that the interior is on the left.
fn sides(r: &Rect) -> [[(f64, f64); 2]; 4] {
    let p = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)];
    [[p[0], p[1]], [p[1], p[2]], [p[2], p[3]], [p[3], p[0]]]
}

pub fn render(sc: &Scene, o: &Opts3d) -> Image {
    // The dither pattern of translucent layers averages out over 4 x 4 samples.
    let aa = if o.translucent { 4 } else { o.aa.max(1) };
    let (w, h) = (o.width * aa, o.height * aa);
    let dbu = sc.dbu();
    let zr = sc.z_range(o.mask);
    let zs = o.camera.z_scale;
    let region = o.region.unwrap_or(sc.extent()).intersect(&sc.extent());
    let mut view = View3::new(&o.camera, w as f64, h as f64, zr, dbu);
    view.region = o.region;

    // Clean cuts: clip planes plus section faces drawn on them.
    let mut cuts: Vec<[(f64, f64); 2]> = Vec::new();
    if let Some(r) = &o.region {
        cuts.extend(sides(r));
    }
    if let Some([p, q]) = o.cut {
        // Extend the user's line across the drawn region.
        let (dx, dy) = (q.0 - p.0, q.1 - p.1);
        let l = dx.hypot(dy).max(1e-9);
        let e = region.w() + region.h() + (p.0 - region.center().0).hypot(p.1 - region.center().1);
        let (ux, uy) = (dx / l * e, dy / l * e);
        cuts.push([(p.0 - ux, p.1 - uy), (p.0 + ux, p.1 + uy)]);
    }
    let planes: Vec<Plane> = cuts
        .iter()
        .map(|[p, q]| {
            let d = DVec3::new(q.0 - p.0, q.1 - p.1, 0.0).normalize();
            let n = DVec3::new(-d.y, d.x, 0.0);
            Plane {
                n,
                w: -n.dot(DVec3::new(p.0 * dbu, p.1 * dbu, 0.0)),
            }
        })
        .collect();

    let mut items = Items::default();
    walk(sc, &view, o.mask, o.min_px * aa as f64, &mut items);
    let mut keys: Vec<(usize, usize)> = items.chunks.iter().map(|c| (c.0, c.1)).collect();
    keys.sort_unstable();
    keys.dedup();
    let meshes: HashMap<(usize, usize), Mesh> = keys.into_par_iter().map(|k| (k, chunk_mesh(sc, k.0, k.1))).collect();

    let buf: Vec<AtomicU64> = (0..w * h).into_par_iter().map(|_| AtomicU64::new(FAR)).collect();
    let basis = o.camera.basis();
    let ras = Raster {
        w,
        h,
        px: &buf,
        eye: o.camera.eye(),
        basis,
        focal: h as f64 * 0.5 / (o.camera.fov_y.to_radians() * 0.5).tan(),
        near: o.camera.distance * 1e-4,
    };
    // Planes that actually cross a rectangle; None when it is entirely cut away.
    let active = |r: &Rect| -> Option<Vec<Plane>> {
        let r = r.scale(dbu);
        let mut v = Vec::new();
        for p in &planes {
            let (cx, cy) = r.center();
            let e = p.n.x.abs() * r.w() * 0.5 + p.n.y.abs() * r.h() * 0.5;
            let d = p.n.x * cx + p.n.y * cy + p.w;
            if d < -e {
                return None;
            }
            if d < e {
                v.push(*p);
            }
        }
        Some(v)
    };
    items.chunks.par_iter().for_each(|(c, i, xf)| {
        let ch = &sc.cells[*c].chunks[*i];
        let Some(clips) = active(&xf.rect(&ch.bbox)) else {
            return;
        };
        let m = &meshes[&(*c, *i)];
        let flip = xf.det() < 0.0;
        for p in &m.parts {
            if o.mask >> p.solid & 1 == 0 {
                continue;
            }
            let s = &sc.solids[p.solid as usize];
            let (rgb, alpha) = (sc.tech.rgb(s.layer), sc.tech.alpha_in(s.layer, o.translucent));
            let end = if s.foot_degenerate() { p.foot } else { p.all.end };
            let run = s.run_dbu(dbu);
            for t in m.idx[p.all.start as usize..end as usize].chunks_exact(3) {
                let v = [t[0], t[1], t[2]].map(|k| {
                    let v = &m.verts[k as usize];
                    let applied = if run > 0.0 { run.min(v.limit as f64) } else { run };
                    let (x, y) = xf.apply(v.x as f64 + v.ix as f64 * applied, v.y as f64 + v.iy as f64 * applied);
                    let z = match v.role {
                        crate::mesh::ROLE_TOP => s.z1,
                        crate::mesh::ROLE_KNEE => s.slope_from,
                        _ => s.z0,
                    };
                    DVec3::new(x * dbu, y * dbu, z * zs)
                });
                let mut n = (v[1] - v[0]).cross(v[2] - v[0]);
                if flip {
                    n = -n;
                }
                // Back faces are only needed where a clip opens the body; caps cover those.
                if n.dot(v[0] - ras.eye) >= 0.0 {
                    continue;
                }
                ras.poly(&v, shade(rgb, n.normalize_or_zero(), ras.basis.2), alpha, &clips);
            }
        }
    });
    items.boxes.par_iter().for_each(|(si, r, cov)| {
        let Some(clips) = active(r) else { return };
        let s = &sc.solids[*si as usize];
        draw_box(&ras, &r.scale(dbu), s.z0 * zs, s.z1 * zs, sc.tech.rgb(s.layer), *cov * sc.tech.alpha_in(s.layer, o.translucent), &clips);
    });

    // Section faces on the cut planes, each clipped by the other planes.
    let px_per_dbu = ras.focal / o.camera.distance * dbu;
    let faces: Vec<Section> = cuts.par_iter().map(|[p, q]| section::cut(sc, *p, *q, o.mask, Some(px_per_dbu))).collect();
    let band = |s: &Section, t0: f64, t1: f64, z0: f64, z1: f64, t0_top: f64, t1_top: f64| {
        let d = [(s.to[0] - s.from[0]) / s.length, (s.to[1] - s.from[1]) / s.length];
        let p = |t: f64, z: f64| DVec3::new(s.from[0] + d[0] * t, s.from[1] + d[1] * t, z * zs);
        [p(t0, z0), p(t1, z0), p(t1_top, z1), p(t0_top, z1)]
    };
    let quad = |s: &Section, b: &section::Slab| band(s, b.t0, b.t1, b.z0, b.z1, b.t0_top, b.t1_top);
    let others = |i: usize| -> Vec<Plane> { planes.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, p)| *p).collect() };
    for (i, s) in faces.iter().enumerate() {
        if planes[i].n.dot(ras.eye) + planes[i].w > 0.0 {
            continue; // seen from behind
        }
        let clips = others(i);
        // Later bodies paint over earlier ones, so nudge them towards the viewer.
        s.slabs.par_iter().for_each(|b| {
            let n = planes[i].n * (b.solid as f64 * -1e-6 * o.camera.distance);
            let q = quad(s, b).map(|p| p + n);
            let rgb = sc.tech.rgb(sc.solids[b.solid].layer);
            ras.poly(&q, shade(rgb, -planes[i].n, ras.basis.2), 1.0, &clips);
        });
    }

    let bg = [o.background[0], o.background[1], o.background[2]];
    let mut img = Image::new(w, h, bg);
    let solid: Vec<u64> = buf.iter().map(|v| v.load(Relaxed)).collect();
    img.px.par_iter_mut().zip(&solid).enumerate().for_each(|(i, (p, v))| {
        *p = if *v == FAR {
            // A faint vertical gradient separates the object from the backdrop.
            let t = (i / w) as f32 / h as f32;
            crate::image::mix(bg, [0, 0, 0], 0.15 * t)
        } else {
            [(v >> 16) as u8, (v >> 8) as u8, *v as u8]
        }
    });

    if o.substrate {
        // Silicon below, then the isolation that fills the trenches.
        let trench = if o.translucent { 0.35 } else { 0.9 };
        // The die ends at its back side; `z0 * zs` lands there.
        let bottom = sc.die_bottom(o.mask, zs) / zs;
        for (z0, z1, rgb, alpha) in [(bottom, -sc.tech.sti(), SILICON, 0.42), (-sc.tech.sti(), 0.0, STI, trench)] {
            buf.par_iter().for_each(|v| v.store(FAR, Relaxed));
            let cut_only: Vec<Plane> = if o.cut.is_some() { vec![*planes.last().unwrap()] } else { vec![] };
            draw_box(&ras, &region.scale(dbu), z0 * zs, z1 * zs, rgb, 1.0, &cut_only);
            if o.cut.is_some() && planes[cuts.len() - 1].n.dot(ras.eye) + planes[cuts.len() - 1].w <= 0.0 {
                let mut clips = others(cuts.len() - 1);
                clips.extend(sides(&region).iter().map(|[p, q]| {
                    let d = DVec3::new(q.0 - p.0, q.1 - p.1, 0.0).normalize_or_zero();
                    let n = DVec3::new(-d.y, d.x, 0.0);
                    Plane {
                        n,
                        w: -n.dot(DVec3::new(p.0 * dbu, p.1 * dbu, 0.0)),
                    }
                }));
                let s = &faces[cuts.len() - 1];
                ras.poly(&band(s, 0.0, s.length, z0, z1, 0.0, s.length), shade(rgb, -planes[cuts.len() - 1].n, ras.basis.2), 1.0, &clips);
            }
            img.px.par_iter_mut().zip(&solid).zip(&buf).for_each(|((p, s), b)| {
                let b = b.load(Relaxed);
                if b == FAR {
                    return;
                }
                let z = |v: u64| {
                    if v == FAR {
                        0.0
                    } else {
                        f32::from_bits(!((v >> 32) as u32))
                    }
                };
                if z(b) > z(*s) * 1.0003 {
                    *p = crate::image::mix(*p, [(b >> 16) as u8, (b >> 8) as u8, b as u8], alpha);
                }
            });
        }
    }
    img.shrink(aa)
}

fn draw_box(ras: &Raster, r: &Rect, z0: f64, z1: f64, rgb: [u8; 3], cov: f32, clips: &[Plane]) {
    let p = |x, y, z| DVec3::new(x, y, z);
    let (a, b, c, d) = (r.x0, r.x1, r.y0, r.y1);
    let faces = [
        ([p(a, c, z1), p(b, c, z1), p(b, d, z1), p(a, d, z1)], DVec3::Z),
        ([p(a, d, z0), p(b, d, z0), p(b, c, z0), p(a, c, z0)], -DVec3::Z),
        ([p(a, c, z0), p(b, c, z0), p(b, c, z1), p(a, c, z1)], -DVec3::Y),
        ([p(b, d, z0), p(a, d, z0), p(a, d, z1), p(b, d, z1)], DVec3::Y),
        ([p(a, d, z0), p(a, c, z0), p(a, c, z1), p(a, d, z1)], -DVec3::X),
        ([p(b, c, z0), p(b, d, z0), p(b, d, z1), p(b, c, z1)], DVec3::X),
    ];
    for (q, n) in faces {
        if n.dot(q[0] - ras.eye) < 0.0 {
            ras.poly(&q, shade(rgb, n, ras.basis.2), cov, clips);
        }
    }
}

/// Default camera for a region (dbu).
pub fn default_camera(sc: &Scene, mask: u64, region: Option<Rect>, az: f64, el: f64, z_scale: f64, aspect: f64) -> Camera {
    let r = region.unwrap_or(sc.extent()).intersect(&sc.extent());
    let r = if r.is_empty() { sc.extent() } else { r };
    Camera::fit(&r.scale(sc.dbu()), sc.z_range(mask), az, el, z_scale, aspect)
}
