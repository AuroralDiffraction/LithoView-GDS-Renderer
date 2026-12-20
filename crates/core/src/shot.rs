//! Realistic die shots.
//!
//! A real die looks the way it does because of optics, not paint:
//!
//! - **Thin-film interference.** Light reflects from the top of the clear dielectric stack
//!   and from whatever lies under it: a metal, polysilicon or the silicon itself. The two
//!   reflections interfere, so the colour depends on how much oxide covers each reflector
//!   and on the viewing angle. That gives the greens, blues and golds of a die shot and the
//!   shift of colour as the die tilts.
//! - **Diffraction.** Regular patterns (arrays, buses, fill) are gratings. They split light
//!   into a spectrum whose position follows the angles of light and viewer: the rainbow
//!   sheen that sweeps over a die as it turns.
//!
//! [`Shot::build`] turns the layout into material maps seen from above: the visible share
//! of each reflecting layer per texel, the edge density, pad openings, and the local
//! pitch and strength of gratings. [`render`] ray-traces the die (top, sides, back) with
//! those maps under a studio light. The HTML viewer runs the same model in a shader.

use crate::cpu2d::coverage;
use crate::geom::{Rect, Xf};
use crate::image::Image;
use crate::scene::Scene;
use crate::tech::Kind;
use crate::walk::{walk, Sink, View2};
use glam::{DMat3, DVec3};
use rayon::prelude::*;

/// Refractive indices of the oxide stack and the nitride cap of the passivation.
pub const N_OXIDE: f64 = 1.46;
pub const N_NITRIDE: f64 = 2.0;
/// Passivation over the top metal, um: oxide, then a nitride cap.
pub const PASSIVATION: f64 = 0.3;
pub const NITRIDE: f64 = 0.6;
/// Spread of the oxide thickness seen within one point (um per um of oxide, plus a floor):
/// light arriving over a cone of angles and small thickness variations average fringes
/// out, so thick oxide looks neutral.
pub const SPREAD: [f64; 2] = [0.003, 0.004];
/// Change of the nitride cap with the local density of the top metals, um per unit of
/// density: polishing erodes dense areas, so blocks of different density take different
/// colours. Offsets are kept within `OFFSET` um.
pub const CMP: f64 = 0.22;
pub const OFFSET: f64 = 0.15;
/// Scribe border around the layout and seal ring, as shares of the layout size.
pub const BORDER: f64 = 0.03;
pub const SEAL: f64 = 0.008;
/// Most reflecting layers kept; lower ones merge into the silicon.
pub const MAX_LAYERS: usize = 11;

/// A layer whose top surface reflects.
#[derive(Clone, Debug)]
pub struct Reflector {
    pub name: String,
    /// Dielectric above its top surface, um.
    pub depth: f64,
    pub metal: bool,
    /// Its hue in an enhanced die shot, linear RGB.
    pub tint: [f64; 3],
}

/// Hues of an enhanced die shot: the top metal pale gold, lower metals blue, teal, magenta
/// and olive, then copper; poly copper; silicon dark green.
pub const METAL_TINTS: [[f64; 3]; 6] = [[1.0, 0.86, 0.6], [0.5, 0.58, 0.95], [0.42, 0.8, 0.72], [0.88, 0.56, 0.82], [0.8, 0.74, 0.42], [0.72, 0.52, 0.42]];
pub const POLY_TINT: [f64; 3] = [1.0, 0.5, 0.24];
pub const SILICON_TINT: [f64; 3] = [0.025, 0.055, 0.048];
/// How much of a layer's colour is its die-shot hue rather than its film colour.
pub const TINT: f64 = 0.6;
/// The same for poly, which keeps most of its copper hue.
pub const POLY_SHARE: f64 = 0.9;

/// Material maps of a die seen from above. Rows run from the top (north) edge.
pub struct Shot {
    pub w: usize,
    pub h: usize,
    /// Size of the die in um, scribe border included.
    pub size: [f64; 2],
    /// Display thickness of the die, um.
    pub thickness: f64,
    /// Reflectors from the top down; the silicon is implied by what is left.
    pub layers: Vec<Reflector>,
    /// Dielectric above the silicon, um.
    pub si_depth: f64,
    /// Channels per texel: visible share of each reflector, padded to a multiple of 4.
    pub channels: usize,
    pub vis: Vec<u8>,
    /// Per texel: edge density, pad opening, grating strength along x and along y.
    pub aux: Vec<[u8; 4]>,
    /// Per texel: grating pitch along x and along y, coded by [`pitch_code`], and the
    /// change of the nitride cap, coded by [`offset_code`].
    pub pitch: Vec<[u8; 4]>,
}

/// Pitches from 0.2 to 50 um on a log scale; 0 means none.
pub fn pitch_code(um: f64) -> u8 {
    if !um.is_finite() || um <= 0.0 {
        return 0;
    }
    let t = ((um / 0.2).ln() / (250.0f64).ln()).clamp(0.0, 1.0);
    (1.0 + t * 254.0).round() as u8
}
pub fn offset_code(um: f64) -> u8 {
    ((um / OFFSET).clamp(-1.0, 1.0) * 127.0 + 128.0).round() as u8
}
pub fn offset_um(code: u8) -> f64 {
    (code as f64 - 128.0) / 127.0 * OFFSET
}
pub fn pitch_um(code: u8) -> f64 {
    if code == 0 {
        return 0.0;
    }
    0.2 * (250.0f64).powf((code as f64 - 1.0) / 254.0)
}

impl Shot {
    /// Material maps with about `texels` on the longer side of the die.
    pub fn build(sc: &Scene, texels: usize) -> Shot {
        let dbu = sc.dbu();
        let ext = sc.extent();
        let span = ext.w().max(ext.h());
        let border = BORDER * span;
        let die = ext.inflate(border);
        let k = texels as f64 / die.w().max(die.h());
        let (w, h) = (((die.w() * k).round() as usize).max(8), ((die.h() * k).round() as usize).max(8));
        let view = View2 { rect: Rect::new(die.x0, die.y1 - h as f64 / k, die.x0 + w as f64 / k, die.y1), px_per_dbu: k };
        let tex_um = 1.0 / (k / dbu).max(1e-12) ;
        let tex_um = tex_um.max(1e-9);

        // Reflectors: drawn layers with a top surface, from the top down. Heights come from
        // the stack itself, so an exploded scene still gives the real die.
        let solids = sc.tech.solids();
        let mut tops: Vec<(usize, f64, bool)> = vec![];
        for s in solids.iter() {
            let kind = sc.tech.layers[s.layer].kind;
            let metal = match kind {
                Kind::Metal | Kind::Mim | Kind::Pad => true,
                Kind::Poly => false,
                _ => continue,
            };
            if s.z1 <= s.z0 || s.part != crate::tech::Part::Body {
                continue;
            }
            match tops.iter_mut().find(|t| t.0 == s.layer) {
                Some(t) => t.1 = t.1.max(s.z1),
                None => tops.push((s.layer, s.z1, metal)),
            }
        }
        tops.sort_by(|a, b| b.1.total_cmp(&a.1));
        let used = sc.top_cell().mask;
        let mask_of = |layer: usize| sc.solids.iter().enumerate().filter(|(i, s)| s.layer == layer && used >> i & 1 == 1).fold(0u64, |m, (i, _)| m | 1 << i);
        tops.retain(|t| mask_of(t.0) != 0);
        let pads: u64 = tops.iter().filter(|t| sc.tech.layers[t.0].kind == Kind::Pad).fold(0, |m, t| m | mask_of(t.0));
        tops.retain(|t| sc.tech.layers[t.0].kind != Kind::Pad);
        tops.truncate(MAX_LAYERS);
        let top = tops.first().map_or(1.0, |t| t.1);
        let surface = top + PASSIVATION;
        let mut rank = 0;
        let layers: Vec<Reflector> = tops
            .iter()
            .map(|t| {
                let tint = if t.2 {
                    rank += 1;
                    METAL_TINTS[(rank - 1).min(METAL_TINTS.len() - 1)]
                } else {
                    POLY_TINT
                };
                Reflector { name: sc.tech.layers[t.0].name.clone(), depth: surface - t.1, metal: t.2, tint }
            })
            .collect();
        let channels = layers.len().div_ceil(4).max(1) * 4;

        // Visible share: each layer shows where nothing above covers it.
        let n = w * h;
        let min_px = 0.25;
        let covs: Vec<Vec<f32>> = tops.par_iter().map(|t| coverage(sc, &view, w, h, mask_of(t.0), min_px)).collect();
        let mut vis = vec![0u8; n * channels];
        let mut open = vec![1.0f32; n];
        // The seal ring: top metal in a band just inside the scribe border.
        let ring = |x: usize, y: usize| -> bool {
            let (px, py) = (view.rect.x0 + (x as f64 + 0.5) / k, view.rect.y1 - (y as f64 + 0.5) / k);
            let d = (px - die.x0).min(die.x1 - px).min(py - die.y0).min(die.y1 - py);
            d > border * 0.35 && d < border * 0.35 + SEAL * span
        };
        // Visible metal per texel, for gratings below.
        let mut metal = vec![0.0f64; n];
        for (c, cov) in covs.iter().enumerate() {
            let is_metal = tops[c].2;
            vis.par_chunks_mut(channels).zip(open.par_iter_mut()).zip(metal.par_iter_mut()).enumerate().for_each(|(i, ((v, o), m))| {
                let mut a = cov[i];
                if c == 0 && ring(i % w, i / w) {
                    a = 1.0;
                }
                let seen = a * *o;
                if is_metal {
                    *m += seen as f64;
                }
                v[c] = (seen * 255.0).round() as u8;
                *o *= 1.0 - a;
            });
        }
        let pad = if pads != 0 { coverage(sc, &view, w, h, pads, min_px) } else { vec![0.0; n] };

        // Edges: length of edges running along x and along y per texel, of all metals.
        let metals = tops.iter().filter(|t| t.2).fold(0u64, |m, t| m | mask_of(t.0));
        let mut edges = Edges { sc, to_px: Xf { a: k, b: 0.0, c: 0.0, d: -k, tx: -view.rect.x0 * k, ty: view.rect.y1 * k }, w, h, lx: vec![0.0; n], ly: vec![0.0; n], mask: metals };
        walk(sc, &view, metals, min_px, &mut edges);
        let to_um = tex_um;
        let raw: Vec<f32> = edges.lx.iter().zip(&edges.ly).map(|(a, b)| (a + b) as f32).collect();
        // Gratings need many periods: average over a window of a few um. Only dense,
        // regular patterns count, and the rainbow sits on the metal itself, never beside it.
        let r = ((2.5 / to_um).round() as usize).clamp(1, w.max(h) / 16 + 1);
        let lx = blur(&edges.lx, w, h, r);
        let ly = blur(&edges.ly, w, h, r);
        let around = blur(&metal, w, h, r);
        let area = 1.0f64; // texel area in texel units
        let mut aux = vec![[0u8; 4]; n];
        let mut pitch = vec![[0u8, 0, 128, 0]; n];
        // Density of the two top metals over a wide window; dense areas polish thinner.
        let top2: Vec<f64> = (0..n).map(|i| vis[i * channels] as f64 / 255.0 + if layers.len() > 1 { vis[i * channels + 1] as f64 / 255.0 } else { 0.0 }).collect();
        let wide = ((0.04 * span * dbu / tex_um).round() as usize).clamp(2, w.max(h) / 4 + 1);
        let density = blur(&blur(&top2, w, h, wide), w, h, wide);
        let mean = density.iter().sum::<f64>() / n as f64;
        aux.par_iter_mut().zip(pitch.par_iter_mut()).enumerate().for_each(|(i, (a, p))| {
            // Edge length per texel in texels; about 1 on the edge of a line.
            a[0] = (raw[i].min(2.0) * 127.0).round() as u8;
            a[1] = (pad[i] * 255.0).round() as u8;
            let (ex, ey) = (lx[i], ly[i]);
            let dens = (ex + ey) / (area * to_um); // um^-1
            // Dense edges on metal that is itself there, in a metal area, not beside one.
            let strength = smooth(0.4, 1.4, dens) * smooth(0.3, 0.8, metal[i]) * smooth(0.2, 0.6, around[i]);
            let tot = (ex + ey).max(1e-12);
            // One direction dominating makes a cleaner grating.
            let order = 0.4 + 0.6 * ((ex - ey).abs() / tot).sqrt();
            // Edges running along y form a grating whose vector points along x.
            let (sx, sy) = (strength * order * (ey / tot), strength * order * (ex / tot));
            a[2] = (sx.clamp(0.0, 1.0) * 255.0).round() as u8;
            a[3] = (sy.clamp(0.0, 1.0) * 255.0).round() as u8;
            // Lines of pitch p have two edges per period: p = 2 area / length.
            // Finer pitches only diffract at grazing angles; the look keeps them within
            // `PITCH` so that dense metal shows rainbows as the die turns.
            let px = if ey > 1e-9 { (2.0 * area / ey * to_um).clamp(PITCH[0], PITCH[1]) } else { 0.0 };
            let py = if ex > 1e-9 { (2.0 * area / ex * to_um).clamp(PITCH[0], PITCH[1]) } else { 0.0 };
            *p = [pitch_code(px), pitch_code(py), offset_code(-CMP * (density[i] - mean)), 0];
        });

        let size = [w as f64 * to_um, h as f64 * to_um];
        let span_um = size[0].max(size[1]);
        Shot {
            w,
            h,
            size,
            thickness: sc.tech.die_thickness.min(0.05 * span_um).max(0.01 * span_um),
            layers,
            si_depth: surface,
            channels,
            vis,
            aux,
            pitch,
        }
    }
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Box blur of radius `r` texels, separable with running sums.
fn blur(v: &[f64], w: usize, h: usize, r: usize) -> Vec<f64> {
    let pass = |src: &[f64], w: usize, h: usize| -> Vec<f64> {
        let mut out = vec![0.0; w * h];
        out.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(o, s)| {
            let mut acc = 0.0;
            let n = (2 * r + 1) as f64;
            for x in 0..w + r {
                if x < w {
                    acc += s[x];
                }
                if x > 2 * r && x - (2 * r + 1) < w {
                    acc -= s[x - (2 * r + 1)];
                }
                if x >= r && x - r < w {
                    o[x - r] = acc / n;
                }
            }
        });
        out
    };
    let t = |src: &[f64], w: usize, h: usize| -> Vec<f64> {
        let mut out = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                out[x * h + y] = src[y * w + x];
            }
        }
        out
    };
    let a = pass(v, w, h);
    let b = pass(&t(&a, w, h), h, w);
    t(&b, h, w)
}

/// Collects edge lengths per texel.
struct Edges<'a> {
    sc: &'a Scene,
    to_px: Xf,
    w: usize,
    h: usize,
    lx: Vec<f64>,
    ly: Vec<f64>,
    mask: u64,
}

impl Edges<'_> {
    fn seg(&mut self, a: (f64, f64), b: (f64, f64)) {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = dx.hypot(dy);
        if len <= 0.0 {
            return;
        }
        let steps = (len * 2.0).ceil().max(1.0) as usize;
        let (sx, sy) = (dx.abs() / steps as f64, dy.abs() / steps as f64);
        for i in 0..steps {
            let t = (i as f64 + 0.5) / steps as f64;
            let (x, y) = (a.0 + dx * t, a.1 + dy * t);
            if x < 0.0 || y < 0.0 || x >= self.w as f64 || y >= self.h as f64 {
                continue;
            }
            let j = y as usize * self.w + x as usize;
            self.lx[j] += sx;
            self.ly[j] += sy;
        }
    }
}

impl Sink for Edges<'_> {
    fn chunk(&mut self, c: usize, i: usize, xf: &Xf, _px: f64) {
        let sc = self.sc;
        let t = self.to_px.mul(xf);
        for p in &sc.cells[c].chunks[i].parts {
            if self.mask >> p.cov.solid & 1 == 0 {
                continue;
            }
            for k in p.start..p.end {
                let ring = sc.poly(c, k as usize);
                let mut a = t.apply(ring[ring.len() - 1][0] as f64, ring[ring.len() - 1][1] as f64);
                for q in ring {
                    let b = t.apply(q[0] as f64, q[1] as f64);
                    self.seg(a, b);
                    a = b;
                }
            }
        }
    }
    fn proxy(&mut self, _: u16, _: &Rect, _: f32) {}
}

// ---------------------------------------------------------------- optics

/// CIE 1931 colour matching functions, multi-lobe fit of Wyman, Sloan and Shirley (2013).
pub fn cie(nm: f64) -> [f64; 3] {
    let g = |x: f64, mu: f64, s1: f64, s2: f64| {
        let t = (x - mu) / if x < mu { s1 } else { s2 };
        (-0.5 * t * t).exp()
    };
    [
        1.056 * g(nm, 599.8, 37.9, 31.0) + 0.362 * g(nm, 442.0, 16.0, 26.7) - 0.065 * g(nm, 501.1, 20.4, 26.2),
        0.821 * g(nm, 568.8, 46.9, 40.5) + 0.286 * g(nm, 530.9, 16.3, 31.1),
        1.217 * g(nm, 437.0, 11.8, 36.0) + 0.681 * g(nm, 459.0, 26.0, 13.8),
    ]
}
fn xyz_rgb(c: [f64; 3]) -> [f64; 3] {
    [
        3.2406 * c[0] - 1.5372 * c[1] - 0.4986 * c[2],
        -0.9689 * c[0] + 1.8758 * c[1] + 0.0415 * c[2],
        0.0557 * c[0] - 0.2040 * c[1] + 1.0570 * c[2],
    ]
}

/// Wavelength samples, nm.
pub const SPECTRUM: usize = 48;
pub fn wavelength(i: usize) -> f64 {
    400.0 + 300.0 * (i as f64 + 0.5) / SPECTRUM as f64
}

/// Weights that turn a sampled reflectance spectrum into linear RGB, scaled so that a flat
/// spectrum of 1 is white.
pub fn rgb_weights() -> Vec<[f64; 3]> {
    let raw: Vec<[f64; 3]> = (0..SPECTRUM).map(|i| xyz_rgb(cie(wavelength(i)))).collect();
    let white = raw.iter().fold([0.0; 3], |a, c| [a[0] + c[0], a[1] + c[1], a[2] + c[2]]);
    raw.iter().map(|c| [c[0] / white[0], c[1] / white[1], c[2] / white[2]]).collect()
}

/// Colour of light of one wavelength, linear RGB, peak about 1.
/// The rainbow colour of metal seen at `cos_v`, with the film offset `off` (um) and the
/// position on the die shifting it: brightness about 1, fully saturated.
pub fn iridescence(cos_v: f64, off: f64, fx: f64, fy: f64) -> [f64; 3] {
    let phase = 0.3 + 2.0 * (1.0 - cos_v) + 2.0 * off + 0.6 * (fx + 0.5 * fy);
    // A seamless hue wheel, so no edge where the colour wraps round.
    let tau = std::f64::consts::TAU;
    let s = [0.0, 1.0 / 3.0, 2.0 / 3.0].map(|o: f64| 0.5 + 0.5 * (tau * (phase + o)).cos());
    let l = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
    s.map(|v| v / (l + 0.05))
}

pub fn spectral(nm: f64) -> [f64; 3] {
    let c = xyz_rgb(cie(nm));
    let k = 0.55;
    [c[0].max(0.0) * k, c[1].max(0.0) * k, c[2].max(0.0) * k]
}

/// Amplitude reflection of a reflector under oxide: patterned aluminium or silicon (the
/// minus sign is the phase flip on reflection from a denser medium). Bare aluminium
/// reflects 0.93; finely patterned metal sends much of the light out of the mirror
/// direction, which is what lets interference colour it in die shots.
pub fn r_under(metal: bool) -> f64 {
    if metal {
        -0.72
    } else {
        (N_OXIDE - 3.9) / (N_OXIDE + 3.9)
    }
}

#[derive(Clone, Copy)]
struct C(f64, f64);
impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn phase(a: f64) -> C {
        C(a.cos(), a.sin())
    }
    fn norm2(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
}

/// Reflectance of air | nitride | `depth` um of oxide | reflector at `nm`, for cosines of
/// the angle in each film.
fn stack(depth: f64, nitride: f64, metal: bool, nm: f64, cn: f64, co: f64) -> f64 {
    let r12 = (1.0 - N_NITRIDE) / (1.0 + N_NITRIDE);
    let r23 = (N_NITRIDE - N_OXIDE) / (N_NITRIDE + N_OXIDE);
    let r34 = r_under(metal);
    let k = 4.0 * std::f64::consts::PI / (nm / 1000.0);
    // Oxide over the reflector, then nitride over that (Airy sums).
    let e3 = C::phase(k * N_OXIDE * depth * co);
    let r234 = C(r23, 0.0).add(C(r34, 0.0).mul(e3)).div(C(1.0, 0.0).add(C(r23 * r34, 0.0).mul(e3)));
    let e2 = C::phase(k * N_NITRIDE * nitride * cn);
    let r = C(r12, 0.0).add(r234.mul(e2)).div(C(1.0, 0.0).add(C(r12, 0.0).mul(r234).mul(e2)));
    r.norm2()
}

/// Reflectance of the passivated stack with `depth` um of oxide over a reflector and the
/// nitride cap `NITRIDE + offset` um thick, seen at `cos_i` from the normal, as linear RGB.
/// The oxide thickness is averaged over its spread.
pub fn film(depth: f64, metal: bool, cos_i: f64, offset: f64, weights: &[[f64; 3]]) -> [f64; 3] {
    let nitride = (NITRIDE + offset).max(0.0);
    let sin_i = (1.0 - cos_i * cos_i).max(0.0).sqrt();
    let cn = (1.0 - (sin_i / N_NITRIDE).powi(2)).max(0.0).sqrt();
    let co = (1.0 - (sin_i / N_OXIDE).powi(2)).max(0.0).sqrt();
    let spread = SPREAD[0] * depth + SPREAD[1];
    const K: usize = 12;
    let mut out = [0.0; 3];
    for (i, w) in weights.iter().enumerate() {
        let nm = wavelength(i);
        let mut r = 0.0;
        for j in 0..K {
            // Even samples over +-1.5 sigma, weighted by a Gaussian.
            let t = (j as f64 + 0.5) / K as f64 * 3.0 - 1.5;
            let g = (-0.5 * t * t).exp();
            r += g * stack((depth + t * spread).max(0.0), nitride, metal, nm, cn, co);
        }
        let norm: f64 = (0..K).map(|j| {
            let t = (j as f64 + 0.5) / K as f64 * 3.0 - 1.5;
            (-0.5 * t * t).exp()
        }).sum();
        r /= norm;
        for c in 0..3 {
            out[c] += r * w[c];
        }
    }
    out
}

/// Slow variation of the dielectric thickness over the die, um: the cloudy patches of
/// colour in die shots come from it. `x`, `y` in shares of the die size.
pub fn thickness_noise(x: f64, y: f64) -> f64 {
    let mut s = 0.0;
    let mut a = 1.0;
    let mut f = 5.0;
    for o in 0..4 {
        s += a * value_noise(x * f + o as f64 * 17.3, y * f - o as f64 * 9.1);
        a *= 0.5;
        f *= 2.1;
    }
    NOISE_UM * s / 1.875
}
pub const NOISE_UM: f64 = 0.035;
/// Soft light on the face-on film colours, mirror strength of metal, and rainbow strength.
pub const BASE_LIGHT: f64 = 0.3;
pub const SHEEN: f64 = 0.7;
/// Sharp and broad (matte) reflections of the glossy non-metal surface.
pub const GLOSS: f64 = 0.6;
pub const MATTE: f64 = 0.015;
/// Idle spin of the interactive viewers and the turning GIF, degrees per second: slow
/// with the front of the die towards the viewer, fast round the back.
pub const SPIN_SLOW: f64 = 10.0;
pub const SPIN_FAST: f64 = 150.0;
/// How quickly a spin returns to the idle speed after a flick, per second.
pub const SPIN_RETURN: f64 = 0.55;

/// Idle turning speed at `turn` degrees from the front view: a smooth curve from
/// [`SPIN_SLOW`] facing the viewer to [`SPIN_FAST`] facing away.
pub fn idle_speed(turn: f64) -> f64 {
    let away = 0.5 - 0.5 * turn.to_radians().cos();
    SPIN_SLOW + (SPIN_FAST - SPIN_SLOW) * away * away
}

/// Share of the rainbow colour in metal reflections.
pub const IRIDESCENCE: f64 = 0.45;
/// Size of the lights in sharp reflections, relative to their size elsewhere.
pub const HIGHLIGHT: f64 = 0.3;
/// Soft sheen of metal.
pub const SATIN: f64 = 0.6;
pub const RAINBOW: f64 = 0.6;
/// Range of grating pitches, um.
pub const PITCH: [f64; 2] = [0.8, 8.0];

/// 32-bit integer hash to -1..1; the HTML shader uses the same one.
fn hash2(x: i64, y: i64) -> f64 {
    let mut h = (x as i32 as u32).wrapping_mul(0x8da6_b343) ^ (y as i32 as u32).wrapping_mul(0xd816_3841);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h as f64 / 4_294_967_296.0 * 2.0 - 1.0
}
fn value_noise(x: f64, y: f64) -> f64 {
    let (xi, yi) = (x.floor(), y.floor());
    let (fx, fy) = (x - xi, y - yi);
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (xi, yi) = (xi as i64, yi as i64);
    let a = hash2(xi, yi);
    let b = hash2(xi + 1, yi);
    let c = hash2(xi, yi + 1);
    let d = hash2(xi + 1, yi + 1);
    a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
}

// ---------------------------------------------------------------- lighting

/// A soft light in camera space: direction towards it, angular radius (rad), colour.
/// A vertical strip softbox: centred on `dir`, `radius` wide and `length` (rad) half-long
/// along the camera's vertical.
struct Light {
    dir: DVec3,
    radius: f64,
    length: f64,
    color: [f64; 3],
}

impl Light {
    /// The strip's axis: camera up, square to `dir`.
    fn axis(&self) -> DVec3 {
        (DVec3::Y - self.dir * self.dir.y).normalize_or(DVec3::X)
    }
    /// Angle from `d` to the nearest point of the strip.
    fn angle(&self, d: DVec3) -> f64 {
        let a = self.axis();
        let t = d.dot(a).atan2(d.dot(self.dir)).clamp(-self.length, self.length);
        let p = self.dir * t.cos() + a * t.sin();
        d.dot(p).clamp(-1.0, 1.0).acos()
    }
}

fn lights() -> [Light; 5] {
    // Tall, narrow strip softboxes, as in product photography: they show as vertical bars
    // in the reflections.
    [
        // Main softbox above the camera, where a straight die at the default tilt (-13
        // degrees) mirrors it: reflections are strongest with the die straight and fade as
        // it turns. It is wide enough to light the whole die.
        Light { dir: DVec3::new(0.0, 0.44, 0.9).normalize(), radius: 0.24, length: 0.5, color: [0.34, 0.34, 0.36] },
        // Weak strips left and right, so a turned die still catches some light.
        Light { dir: DVec3::new(-0.6, 0.45, 0.66).normalize(), radius: 0.07, length: 0.5, color: [0.32, 0.3, 0.28] },
        Light { dir: DVec3::new(0.62, 0.4, 0.68).normalize(), radius: 0.06, length: 0.5, color: [0.24, 0.27, 0.32] },
        // Coaxial strip, as under a microscope: what makes a face-on die colourful.
        Light { dir: DVec3::new(0.0, 0.0, 1.0), radius: 0.12, length: 0.08, color: [0.3, 0.3, 0.3] },
        // Low rim strip from behind.
        Light { dir: DVec3::new(0.15, -0.55, -0.8).normalize(), radius: 0.12, length: 0.5, color: [0.7, 0.75, 0.9] },
    ]
}

/// Radiance arriving from direction `d` (camera space), blurred by `rough` (rad).
fn env(d: DVec3, rough: f64, ls: &[Light]) -> [f64; 3] {
    env_sized(d, rough, 1.0, ls)
}
/// The same with each light `size` times as wide, keeping its total light.
fn env_sized(d: DVec3, rough: f64, size: f64, ls: &[Light]) -> [f64; 3] {
    let up = d.y * 0.5 + 0.5;
    let mut c = [0.03 + 0.05 * up, 0.035 + 0.055 * up, 0.05 + 0.08 * up];
    for l in ls {
        let ang = l.angle(d);
        let r = l.radius * size + rough;
        let t = smooth(r * 1.25, r * 0.6, ang) * (l.radius / r).powi(2);
        for k in 0..3 {
            c[k] += l.color[k] * t;
        }
    }
    c
}

// ---------------------------------------------------------------- rendering

#[derive(Clone, Debug)]
pub struct ShotOpts {
    pub width: usize,
    pub height: usize,
    /// Turn of the die in its own plane, degrees.
    pub spin: f64,
    /// Tilt towards the viewer about the screen's horizontal axis, degrees. -90 looks
    /// straight down onto the die from its front edge... 0 faces the viewer.
    pub tilt: f64,
    /// Turn about the screen's vertical axis, degrees; 180 shows the back.
    pub turn: f64,
    pub background: [u8; 3],
    /// Samples per pixel along each axis.
    pub aa: usize,
    /// Zoom; 1 fits the die.
    pub zoom: f64,
    /// Saturation of the film colours: 1 is physical; die shots are usually enhanced.
    pub vivid: f64,
}

impl Default for ShotOpts {
    fn default() -> Self {
        ShotOpts { width: 1200, height: 900, spin: 0.0, tilt: -13.0, turn: -17.0, background: [12, 13, 18], aa: 2, zoom: 1.0, vivid: 1.8 }
    }
}

/// Object to camera rotation.
pub fn rotation(o: &ShotOpts) -> DMat3 {
    DMat3::from_rotation_y(o.turn.to_radians()) * DMat3::from_rotation_x(o.tilt.to_radians()) * DMat3::from_rotation_z(o.spin.to_radians())
}

/// Precomputed film colours: per layer (and the silicon last), over the cosine of the
/// viewing angle and the thickness offset. Build once per [`Shot`].
pub struct Lut {
    cos_n: usize,
    off_n: usize,
    rows: Vec<[f32; 3]>,
}

impl Lut {
    pub fn new(shot: &Shot) -> Lut {
        let (cos_n, off_n) = (48, 25);
        let w = rgb_weights();
        let mut layers: Vec<(f64, bool)> = shot.layers.iter().map(|l| (l.depth, l.metal)).collect();
        layers.push((shot.si_depth, false));
        let rows = layers
            .par_iter()
            .flat_map_iter(|&(d, m)| {
                let w = &w;
                (0..cos_n).flat_map(move |ci| {
                    (0..off_n).map(move |oi| {
                        let c = ci as f64 / (cos_n - 1) as f64;
                        let off = (oi as f64 / (off_n - 1) as f64 * 2.0 - 1.0) * OFFSET;
                        let f = film(d, m, c.max(0.02), off, w);
                        [f[0] as f32, f[1] as f32, f[2] as f32]
                    })
                })
            })
            .collect();
        Lut { cos_n, off_n, rows }
    }
    fn get(&self, layer: usize, cos_i: f64, off: f64) -> [f64; 3] {
        let cf = cos_i.clamp(0.0, 1.0) * (self.cos_n - 1) as f64;
        let of = ((off / OFFSET).clamp(-1.0, 1.0) * 0.5 + 0.5) * (self.off_n - 1) as f64;
        let (c0, o0) = (cf.floor() as usize, of.floor() as usize);
        let (c1, o1) = ((c0 + 1).min(self.cos_n - 1), (o0 + 1).min(self.off_n - 1));
        let (tc, to) = (cf - c0 as f64, of - o0 as f64);
        let at = |c: usize, o: usize| self.rows[(layer * self.cos_n + c) * self.off_n + o];
        let mut out = [0.0; 3];
        for k in 0..3 {
            let a = at(c0, o0)[k] as f64 * (1.0 - to) + at(c0, o1)[k] as f64 * to;
            let b = at(c1, o0)[k] as f64 * (1.0 - to) + at(c1, o1)[k] as f64 * to;
            out[k] = a * (1.0 - tc) + b * tc;
        }
        out
    }
}

/// Renders the die.
pub fn render(shot: &Shot, o: &ShotOpts) -> Image {
    let lut = Lut::new(shot);
    render_with(shot, o, &lut)
}

fn render_with(shot: &Shot, o: &ShotOpts, lut: &Lut) -> Image {
    render_rot(shot, lut, o, rotation(o))
}

/// Renders the die turned by `rot` (object to camera); `o`'s angles are ignored.
pub fn render_rot(shot: &Shot, lut: &Lut, o: &ShotOpts, rot: DMat3) -> Image {
    let aa = o.aa.max(1);
    let (w, h) = (o.width, o.height);
    let inv = rot.transpose();
    let half = [shot.size[0] * 0.5, shot.size[1] * 0.5];
    let t = shot.thickness;
    let radius = (half[0] * half[0] + half[1] * half[1] + t * t * 0.25).sqrt();
    let fov = 28f64.to_radians();
    let dist = radius / (fov * 0.5).sin() * 1.02 / o.zoom.max(1e-3);
    let eye = DVec3::new(0.0, 0.0, dist);
    let tan = (fov * 0.5).tan();
    let aspect = w as f64 / h as f64;
    // Fit the shorter side of the image.
    let (sx, sy) = if aspect >= 1.0 { (tan * aspect, tan) } else { (tan, tan / aspect) };
    let ls = lights();
    let bg = o.background.map(|v| srgb_to_linear(v as f64 / 255.0));
    let mut img = Image::new(w, h, o.background);
    img.px.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, px) in row.iter_mut().enumerate() {
            let mut acc = [0.0; 3];
            for j in 0..aa {
                for i in 0..aa {
                    let u = ((x as f64 + (i as f64 + 0.5) / aa as f64) / w as f64) * 2.0 - 1.0;
                    let v = 1.0 - ((y as f64 + (j as f64 + 0.5) / aa as f64) / h as f64) * 2.0;
                    let d = DVec3::new(u * sx, v * sy, -1.0).normalize();
                    let c = trace(shot, lut, &ls, &rot, &inv, eye, d, half, t, o.vivid).unwrap_or_else(|| backdrop(bg, u, v));
                    for k in 0..3 {
                        acc[k] += c[k];
                    }
                }
            }
            let n = (aa * aa) as f64;
            *px = [0, 1, 2].map(|k| (linear_to_srgb(tone(acc[k] / n)) * 255.0).round().clamp(0.0, 255.0) as u8);
        }
    });
    img
}

/// Pushes a colour away from its own grey by `k`, keeping its luminance.
pub fn saturate(c: [f64; 3], k: f64) -> [f64; 3] {
    let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    c.map(|v| (l + (v - l) * k).max(0.0))
}

fn backdrop(bg: [f64; 3], u: f64, v: f64) -> [f64; 3] {
    // A soft vignette around the die.
    let r = (u * u + v * v).sqrt();
    let k = 1.15 - 0.45 * r.min(1.5);
    bg.map(|c| c * k)
}

fn tone(x: f64) -> f64 {
    // Filmic curve that keeps highlights from clipping hard.
    let x = x.max(0.0);
    let a = x * (2.51 * x + 0.03);
    let b = x * (2.43 * x + 0.59) + 0.14;
    (a / b).clamp(0.0, 1.0)
}
pub fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}
pub fn linear_to_srgb(c: f64) -> f64 {
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Colour seen along a ray from `eye` (camera space), or None if it misses the die.
#[allow(clippy::too_many_arguments)]
fn trace(shot: &Shot, lut: &Lut, ls: &[Light], rot: &DMat3, inv: &DMat3, eye: DVec3, d: DVec3, half: [f64; 2], t: f64, vivid: f64) -> Option<[f64; 3]> {
    let o = *inv * eye;
    let dir = *inv * d;
    let lo = DVec3::new(-half[0], -half[1], -t);
    let hi = DVec3::new(half[0], half[1], 0.0);
    let mut tmin = f64::NEG_INFINITY;
    let mut tmax = f64::INFINITY;
    let mut axis = 0;
    let mut sign = 1.0;
    for a in 0..3 {
        let (oa, da) = (o[a], dir[a]);
        if da.abs() < 1e-12 {
            if oa < lo[a] || oa > hi[a] {
                return None;
            }
            continue;
        }
        let (mut t0, mut t1) = ((lo[a] - oa) / da, (hi[a] - oa) / da);
        let mut s = -1.0;
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
            s = 1.0;
        }
        if t0 > tmin {
            tmin = t0;
            axis = a;
            sign = s;
        }
        tmax = tmax.min(t1);
    }
    if tmin > tmax || tmax < 0.0 {
        return None;
    }
    let p = o + dir * tmin;
    let mut n = DVec3::ZERO;
    n[axis] = sign;
    let nc = *rot * n; // normal in camera space
    let view = -d; // towards the eye, camera space
    let refl = d - nc * 2.0 * d.dot(nc);
    let cos_v = nc.dot(view).clamp(0.0, 1.0);
    if axis == 2 && sign > 0.0 {
        return Some(top(shot, lut, ls, inv, p, nc, view, refl, cos_v, half, vivid));
    }
    if axis == 2 {
        // Ground back side: grey silicon with the faint arcs of the grinding wheel.
        let span = half[0].max(half[1]) * 2.0;
        let arc = ((p.x + 1.6 * span).hypot(p.y + 1.1 * span) / (0.006 * span) * std::f64::consts::TAU).sin();
        let e = env(refl, 0.12 + 0.05 * arc, ls);
        let f = (0.30 + 0.7 * (1.0 - cos_v).powi(5)) * (1.0 + 0.06 * arc);
        let mut diff = 0.0;
        for l in ls {
            diff += nc.dot(l.dir).max(0.0) * (l.color[0] + l.color[1] + l.color[2]) / 3.0;
        }
        let sheen = (0.02 + 0.05 * diff) * (1.0 + 0.35 * arc);
        return Some([0, 1, 2].map(|k| e[k] * f * 0.85 + sheen));
    }
    // Sawn edges: matte grey silicon with a little sheen.
    let e = env(refl, 0.5, ls);
    let mut diff = 0.0;
    for l in ls {
        diff += nc.dot(l.dir).max(0.0) * (l.color[0] + l.color[1] + l.color[2]) / 3.0;
    }
    let grain = 1.0 + 0.08 * value_noise(p.x * 3.0 + p.y * 3.0, p.z * 40.0);
    Some([0, 1, 2].map(|k| (0.05 * diff + 0.12 * e[k]) * grain))
}

#[allow(clippy::too_many_arguments)]
fn top(shot: &Shot, lut: &Lut, ls: &[Light], inv: &DMat3, p: DVec3, nc: DVec3, view: DVec3, refl: DVec3, cos_v: f64, half: [f64; 2], vivid: f64) -> [f64; 3] {
    // Texture coordinates, texels; rows from the top edge.
    let fx = (p.x + half[0]) / shot.size[0];
    let fy = (half[1] - p.y) / shot.size[1];
    let tx = fx * shot.w as f64 - 0.5;
    let ty = fy * shot.h as f64 - 0.5;
    let (x0, y0) = (tx.floor().clamp(0.0, (shot.w - 1) as f64) as usize, ty.floor().clamp(0.0, (shot.h - 1) as f64) as usize);
    let (x1, y1) = ((x0 + 1).min(shot.w - 1), (y0 + 1).min(shot.h - 1));
    let (ax, ay) = ((tx - x0 as f64).clamp(0.0, 1.0), (ty - y0 as f64).clamp(0.0, 1.0));
    let wts = [((x0, y0), (1.0 - ax) * (1.0 - ay)), ((x1, y0), ax * (1.0 - ay)), ((x0, y1), (1.0 - ax) * ay), ((x1, y1), ax * ay)];
    let nl = shot.layers.len();
    let mut vis = [0.0f64; MAX_LAYERS + 1];
    let mut aux = [0.0f64; 4];
    let mut pitch = [0.0f64; 2];
    let mut cmp = 0.0;
    for ((x, y), wt) in wts {
        let i = y * shot.w + x;
        cmp += offset_um(shot.pitch[i][2]) * wt;
        let v = &shot.vis[i * shot.channels..i * shot.channels + nl];
        for (c, b) in v.iter().enumerate() {
            vis[c] += *b as f64 / 255.0 * wt;
        }
        let a = shot.aux[i];
        for k in 0..4 {
            aux[k] += a[k] as f64 * wt;
        }
        // Pitches do not blend; take the nearest texel's.
        if wt >= 0.25 && pitch[0] == 0.0 {
            pitch = [pitch_um(shot.pitch[i][0]), pitch_um(shot.pitch[i][1])];
        }
    }
    let edge = aux[0] / 127.0;
    let pad = aux[1] / 255.0;
    let (gx, gy) = (aux[2] / 255.0, aux[3] / 255.0);
    let si: f64 = 1.0 - vis[..nl].iter().sum::<f64>();
    let off = cmp + thickness_noise(fx, fy);

    // Two materials, as in an enhanced die shot.
    // - Metal looks bare: a bright mirror in its layer's hue, nothing misty over it.
    // - Everything else (poly, silicon) is a dark glossy surface: its die-shot colour lit
    //   dimly, a sharp mirror of the lights, a faint broad matte sheen, and a slight rainbow
    //   from the films that changes with the angle.
    // The dark colour follows the film colour face on, so thickness clouds still show.
    let shade = |f: [f64; 3], tint: [f64; 3], share: f64| {
        let f = saturate(f, vivid);
        let l = 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2];
        [0, 1, 2].map(|k| f[k] * (1.0 - share) + tint[k] * (0.2 + 1.3 * l) * share)
    };
    let iri = iridescence(cos_v, off, fx, fy);
    let mut dark = [0.0; 3];
    let mut metal_rgb = [0.0; 3];
    let mut metal = 0.0;
    for c in 0..nl {
        if vis[c] > 0.0 {
            let t = shot.layers[c].tint;
            if shot.layers[c].metal {
                metal += vis[c];
                // Reflectance of the bare metal: its hue, mixed with a rainbow colour that
                // runs through the spectrum as the die turns, offset by the film clouds.
                for k in 0..3 {
                    metal_rgb[k] += vis[c] * ((0.45 + 0.5 * t[k]) * (1.0 - IRIDESCENCE) + iri[k] * IRIDESCENCE);
                }
            } else {
                // Poly keeps most of its copper hue.
                let f0 = shade(lut.get(c, 1.0, off), t, POLY_SHARE);
                for k in 0..3 {
                    dark[k] += vis[c] * f0[k];
                }
            }
        }
    }
    // Silicon is dark: its hue, only brightened a little by the film.
    let f = saturate(lut.get(nl, 1.0, off), vivid);
    let l = 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2];
    for k in 0..3 {
        dark[k] += si.max(0.0) * SILICON_TINT[k] * (0.5 + 2.0 * l);
    }
    let rest = (1.0 - metal).max(0.0);
    // The slight rainbow of the glossy surface: the silicon's film colour at this angle,
    // normalised to its brightness.
    let iris = {
        let f = saturate(lut.get(nl, cos_v, off), vivid * 1.4);
        let l = (0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]).max(1e-6);
        f.map(|v| v / l)
    };

    // Line edges scatter light: slightly darker, and they dull the mirror.
    let scatter = 1.0 - (-0.7 * edge).exp();
    // Crisp, smaller highlights: glossy surfaces show the lights as shapes on a dark ground.
    let sharp = env_sized(refl, 0.02 + 0.08 * scatter, HIGHLIGHT, ls);
    let broad = env(refl, 0.6, ls);
    // Polished metal always catches some light: a soft sheen around the highlights.
    let satin = env(refl, 0.35, ls);
    let mut lambert = 0.0;
    for l in ls {
        lambert += nc.dot(l.dir).max(0.0) * (l.color[0] + l.color[1] + l.color[2]) / 3.0;
    }
    let soft = (BASE_LIGHT + 0.06 * lambert) * (1.0 - 0.25 * scatter);
    let fresnel = 0.04 + 0.45 * (1.0 - cos_v).powi(5);
    let mut c = [0.0; 3];
    for k in 0..3 {
        let gloss = (sharp[k] * fresnel * GLOSS + broad[k] * MATTE) * iris[k];
        c[k] = dark[k] * soft + rest * gloss + metal_rgb[k] * (sharp[k] * SHEEN + satin[k] * SATIN + 0.1 * soft) * (1.0 - 0.5 * scatter);
    }
    let diffuse = soft;
    // Pad openings: bare aluminium, slightly rough, no film.
    if pad > 0.0 {
        let e = env(refl, 0.18, ls);
        for k in 0..3 {
            c[k] = c[k] * (1.0 - pad) + pad * (0.82 * e[k] + 0.06 * diffuse * 4.0);
        }
    }
    // Diffraction from gratings: wavelength l reaches the eye from light L when
    // (V_t + L_t) . g = m l / p, with g the grating vector.
    if gx > 0.01 || gy > 0.01 {
        let vo = *inv * view;
        for l in ls {
            let lo = *inv * l.dir;
            let (ux, uy) = (vo.x + lo.x, vo.y + lo.y);
            let width = l.radius * 0.9 + 0.05;
            for (g, p, along, across) in [(gx, pitch[0], ux, uy), (gy, pitch[1], uy, ux)] {
                if g < 0.01 || p <= 0.0 {
                    continue;
                }
                let fall = (-(across / width).powi(2)).exp();
                if fall < 1e-3 {
                    continue;
                }
                for m in 1..=3 {
                    let nm = p * along.abs() / m as f64 * 1000.0;
                    if !(380.0..=720.0).contains(&nm) {
                        continue;
                    }
                    let s = spectral(nm);
                    let k = RAINBOW * g * fall / m as f64 * (1.0 - pad);
                    for q in 0..3 {
                        c[q] += s[q] * k * l.color[q];
                    }
                }
            }
        }
    }
    c
}

/// Frames of the die turning once about the screen's vertical axis, as a looping GIF.
pub fn gif(shot: &Shot, o: &ShotOpts, frames: usize, seconds: f64) -> anyhow::Result<Vec<u8>> {
    use gif::{Encoder, Frame, Repeat};
    let lut = Lut::new(shot);
    let frames = frames.max(2);
    // One turn at the idle speed curve, sampled at equal times: frames crowd at the front
    // and thin out round the back.
    const STEPS: usize = 3600;
    let mut time = vec![0.0; STEPS + 1];
    for k in 0..STEPS {
        let a = (k as f64 + 0.5) * 360.0 / STEPS as f64;
        time[k + 1] = time[k] + 1.0 / idle_speed(a);
    }
    let total = time[STEPS];
    let angle_at = |t: f64| {
        let k = time.partition_point(|&x| x < t * total).clamp(1, STEPS);
        let (t0, t1) = (time[k - 1], time[k]);
        (k as f64 - 1.0 + (t * total - t0) / (t1 - t0).max(1e-12)) * 360.0 / STEPS as f64
    };
    let imgs: Vec<Image> = (0..frames)
        .map(|i| {
            let mut f = o.clone();
            f.turn = o.turn + angle_at(i as f64 / frames as f64);
            render_with(shot, &f, &lut)
        })
        .collect();
    let mut out = Vec::new();
    {
        let mut enc = Encoder::new(&mut out, o.width as u16, o.height as u16, &[])?;
        enc.set_repeat(Repeat::Infinite)?;
        let delay = ((seconds / frames as f64) * 100.0).round().max(2.0) as u16;
        let encoded: Vec<Frame> = imgs
            .par_iter()
            .map(|img| {
                let rgb: Vec<u8> = img.px.iter().flat_map(|p| p.iter().copied()).collect();
                let mut f = Frame::from_rgb_speed(o.width as u16, o.height as u16, &rgb, 10);
                f.delay = delay;
                f
            })
            .collect();
        for f in &encoded {
            enc.write_frame(f)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_is_white_and_films_have_colour() {
        let w = rgb_weights();
        let sum = w.iter().fold([0.0; 3], |a, c| [a[0] + c[0], a[1] + c[1], a[2] + c[2]]);
        for c in sum {
            assert!((c - 1.0).abs() < 1e-9);
        }
        // Thin oxide over silicon is coloured and its colour moves with the angle.
        let a = film(0.5, false, 1.0, 0.0, &w);
        let b = film(0.5, false, 0.6, 0.0, &w);
        let spread = |c: [f64; 3]| c.iter().cloned().fold(f64::MIN, f64::max) - c.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread(a) > 0.05, "{a:?}");
        assert!((0..3).map(|k| (a[k] - b[k]).abs()).sum::<f64>() > 0.03);
        // Under thick oxide the fringes average out: the colour no longer swings with the
        // thickness, only the nitride cap tints it.
        let (p, q) = (film(12.0, true, 1.0, 0.0, &w), film(12.15, true, 1.0, 0.0, &w));
        assert!((0..3).map(|k| (p[k] - q[k]).abs()).sum::<f64>() < 0.03, "{p:?} {q:?}");
        // Metal reflects more than silicon; the nitride cap changes the colour.
        assert!(film(12.0, true, 1.0, 0.0, &w)[1] > film(12.0, false, 1.0, 0.0, &w)[1]);
        let (c, d) = (film(0.3, true, 1.0, -0.1, &w), film(0.3, true, 1.0, 0.1, &w));
        assert!((0..3).map(|k| (c[k] - d[k]).abs()).sum::<f64>() > 0.05);
    }

    #[test]
    fn pitch_codes_round_trip() {
        for p in [0.25, 1.0, 3.3, 20.0] {
            assert!((pitch_um(pitch_code(p)) / p - 1.0).abs() < 0.03);
        }
        assert_eq!(pitch_code(0.0), 0);
    }
}

fn rgba_png(w: usize, h: usize, px: &[u8]) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, w as u32, h as u32);
    e.set_color(png::ColorType::Rgba);
    e.set_depth(png::BitDepth::Eight);
    e.set_compression(png::Compression::Fast);
    let mut wr = e.write_header()?;
    wr.write_image_data(px)?;
    wr.finish()?;
    Ok(out)
}

/// Interactive page of the die: the material maps and the film colours as textures, and a
/// shader that runs the same model as [`render`]. Drag to turn the die.
/// A die shot packed as RGBA8 textures, for a GPU to shade (the HTML viewer and the
/// desktop app): all the per-layer work is done here, once.
pub struct Maps {
    pub w: usize,
    pub h: usize,
    /// Visible share of each reflector, four layers per texture.
    pub vis: Vec<Vec<u8>>,
    /// Edge density, pad opening, grating strength along x and y.
    pub aux: Vec<u8>,
    /// Grating pitches ([`pitch_code`]) and the nitride offset ([`offset_code`]).
    pub pitch: Vec<u8>,
    /// Film colours, square-root coded: x over the cosine of the viewing angle, rows over
    /// the offset, one block of rows per layer and the silicon last.
    pub lut: (usize, usize, Vec<u8>),
    pub lut_n: [usize; 2],
}

pub fn maps(shot: &Shot, lut: &Lut) -> Maps {
    let n = shot.w * shot.h;
    let mut vis = vec![];
    for t in 0..shot.channels / 4 {
        let mut px = vec![0u8; n * 4];
        for i in 0..n {
            px[i * 4..i * 4 + 4].copy_from_slice(&shot.vis[i * shot.channels + t * 4..i * shot.channels + t * 4 + 4]);
        }
        vis.push(px);
    }
    let (lw, lh) = (lut.cos_n, lut.off_n * (shot.layers.len() + 1));
    let mut lpx = vec![255u8; lw * lh * 4];
    for layer in 0..=shot.layers.len() {
        for oi in 0..lut.off_n {
            for ci in 0..lut.cos_n {
                let c = lut.rows[(layer * lut.cos_n + ci) * lut.off_n + oi];
                let j = ((layer * lut.off_n + oi) * lw + ci) * 4;
                for k in 0..3 {
                    lpx[j + k] = (c[k].clamp(0.0, 1.0).sqrt() * 255.0).round() as u8;
                }
            }
        }
    }
    Maps {
        w: shot.w,
        h: shot.h,
        vis,
        aux: shot.aux.iter().flatten().copied().collect(),
        pitch: shot.pitch.iter().flatten().copied().collect(),
        lut: (lw, lh, lpx),
        lut_n: [lut.cos_n, lut.off_n],
    }
}

/// The studio lights as `[x, y, z, radius, r, g, b, length]`, camera space.
pub fn light_table() -> Vec<[f64; 8]> {
    lights().iter().map(|l| [l.dir.x, l.dir.y, l.dir.z, l.radius, l.color[0], l.color[1], l.color[2], l.length]).collect()
}

pub fn html(shot: &Shot, sc: &Scene, o: &ShotOpts) -> anyhow::Result<String> {
    use base64::Engine;
    let b64 = |v: Vec<u8>| base64::engine::general_purpose::STANDARD.encode(v);
    let lut = Lut::new(shot);
    let m = maps(shot, &lut);
    let mut vis = vec![];
    for px in &m.vis {
        vis.push(format!("data:image/png;base64,{}", b64(rgba_png(shot.w, shot.h, px)?)));
    }
    let (aux, pitch) = (&m.aux, &m.pitch);
    let (lw, lh, lpx) = (m.lut.0, m.lut.1, &m.lut.2);
    let meta = serde_json::json!({
        "title": sc.lib.cells[sc.top].name,
        "size": shot.size, "thickness": shot.thickness, "layers": shot.layers.len(),
        "names": shot.layers.iter().map(|l| &l.name).collect::<Vec<_>>(),
        "lut": [lut.cos_n, lut.off_n], "offset": OFFSET, "noise": NOISE_UM,
        "tints": shot.layers.iter().map(|l| l.tint).collect::<Vec<_>>(),
        "metal": shot.layers.iter().map(|l| l.metal).collect::<Vec<_>>(),
        "siliconTint": SILICON_TINT,
        "look": {"polyShare": POLY_SHARE, "base": BASE_LIGHT, "sheen": SHEEN, "rainbow": RAINBOW, "tint": TINT, "gloss": GLOSS, "matte": MATTE, "highlight": HIGHLIGHT, "satin": SATIN},
        "lights": light_table(),
        "iridescence": IRIDESCENCE,
        "view": {"spin": o.spin, "tilt": o.tilt, "turn": o.turn, "vivid": o.vivid, "zoom": o.zoom},
        "spinning": {"slow": SPIN_SLOW, "fast": SPIN_FAST, "back": SPIN_RETURN},
        "background": format!("#{:02x}{:02x}{:02x}", o.background[0], o.background[1], o.background[2]),
        "textures": {
            "vis": vis,
            "aux": format!("data:image/png;base64,{}", b64(rgba_png(shot.w, shot.h, aux)?)),
            "pitch": format!("data:image/png;base64,{}", b64(rgba_png(shot.w, shot.h, pitch)?)),
            "lut": format!("data:image/png;base64,{}", b64(rgba_png(lw, lh, lpx)?)),
        },
    });
    let safe = |s: String| s.replace("</", "<\\/").replace("<!--", "<\\!--");
    let title = sc.lib.cells[sc.top].name.replace('&', "&amp;").replace('<', "&lt;");
    let page = include_str!("../../../assets/web/shot.html");
    let mut out = String::with_capacity(page.len() + 2_000_000);
    let mut rest = page;
    while let Some(a) = rest.find("{{") {
        let b = a + rest[a..].find("}}").expect("closed marker");
        out.push_str(&rest[..a]);
        match &rest[a + 2..b] {
            "TITLE" => out.push_str(&title),
            "META" => out.push_str(&safe(meta.to_string())),
            "THREE" => out.push_str(include_str!("../../../assets/web/three.module.min.js")),
            "SHOT" => out.push_str(include_str!("../../../assets/web/shot.js")),
            m => anyhow::bail!("unknown marker {m}"),
        }
        rest = &rest[b + 2..];
    }
    out.push_str(rest);
    Ok(out)
}
