//! 3D model export: glTF binary (GLB), Wavefront OBJ and binary STL.
//!
//! GLB can keep the hierarchy by sharing one mesh between all placements of a cell.
//! Units are micrometres. Geometry is centred on the exported region.

use crate::geom::{Pt, Rect, Xf};
use crate::mesh::{chunk_mesh, Mesh, Triangulator};
use crate::scene::Scene;
use crate::tech::Kind;
use crate::walk::{walk, Sink, View};
use anyhow::{bail, Result};
use rayon::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instancing {
    /// Merge small models, share meshes in large ones.
    Auto,
    /// One object per placement; placements of a cell share mesh data.
    Shared,
    /// One object per layer.
    Merged,
}

#[derive(Clone, Debug)]
pub struct ModelOpts {
    pub mask: u64,
    pub region: Option<Rect>,
    pub z_scale: f64,
    pub substrate: bool,
    pub instancing: Instancing,
    /// Refuse to write more triangles than this.
    pub max_triangles: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ModelInfo {
    pub format: String,
    pub objects: usize,
    pub unique_meshes: usize,
    pub triangles: usize,
    pub bytes: usize,
    pub instanced: bool,
    /// Layout position (um) of the model origin.
    pub origin_um: [f64; 2],
}

/// Everything inside an optional region, at full detail.
pub struct Everything(pub Option<Rect>);
impl View for Everything {
    fn visible(&self, r: &Rect) -> bool {
        self.0.is_none_or(|q| q.touches(r))
    }
    fn px(&self, _: &Rect) -> f64 {
        f64::INFINITY
    }
}

#[derive(Default)]
struct Placements(Vec<(usize, usize, Xf)>);
impl Sink for Placements {
    fn chunk(&mut self, c: usize, i: usize, xf: &Xf, _: f64) {
        self.0.push((c, i, *xf));
    }
    fn proxy(&mut self, _: u16, _: &Rect, _: f32) {}
}

#[derive(Default, Clone)]
struct Tris {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    idx: Vec<u32>,
}

struct Object {
    layer: usize,
    mesh: usize,
    /// Column-major placement, or none for geometry already in model space.
    xf: Option<[f32; 16]>,
}

struct Model {
    meshes: Vec<Tris>,
    objects: Vec<Object>,
    origin: (f64, f64),
    instanced: bool,
    triangles: usize,
}

const SUBSTRATE: usize = usize::MAX;

fn add_mesh(t: &mut Tris, m: &Mesh, part: usize, xf: &Xf, k: f64, solid: &crate::tech::Solid, dbu: f64, z_scale: f64) {
    let p = &m.parts[part];
    let flip = xf.det() < 0.0;
    let scale = xf.det().abs().sqrt().max(1e-12);
    let end = if solid.foot_degenerate() { p.foot } else { p.all.end };
    let idx = &m.idx[p.all.start as usize..end as usize];
    if idx.is_empty() {
        return;
    }
    let lo = idx.iter().copied().min().unwrap_or(0);
    let hi = idx.iter().copied().max().map_or(0, |v| v + 1);
    let base = t.pos.len() as u32;
    let run = solid.run_dbu(dbu);
    let tan = solid.sidewall_deg.to_radians().tan();
    for v in &m.verts[lo as usize..hi as usize] {
        let applied = if run > 0.0 { run.min(v.limit as f64) } else { run };
        let (x, y) = xf.apply(v.x as f64 + v.ix as f64 * applied, v.y as f64 + v.iy as f64 * applied);
        let z = match v.role {
            crate::mesh::ROLE_TOP => solid.z1,
            crate::mesh::ROLE_KNEE => solid.slope_from,
            _ => solid.z0,
        };
        t.pos.push([(x * k) as f32, (y * k) as f32, (z * z_scale) as f32]);
        t.nrm.push(if v.nx == 0.0 && v.ny == 0.0 {
            [0.0, 0.0, if v.role == crate::mesh::ROLE_TOP { 1.0 } else { -1.0 }]
        } else {
            let (a, b) = (v.nx as f64, v.ny as f64);
            let (nx, ny) = ((xf.a * a + xf.b * b) / scale, (xf.c * a + xf.d * b) / scale);
            let nz = if v.slope_wall == 1 { tan } else { 0.0 };
            let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
            [(nx / l) as f32, (ny / l) as f32, (nz / l) as f32]
        });
    }
    for q in idx.chunks_exact(3) {
        let q = if flip { [q[0], q[2], q[1]] } else { [q[0], q[1], q[2]] };
        t.idx.extend(q.map(|i| i - lo + base));
    }
}

/// Clips a polygon to a rectangle (Sutherland-Hodgman).
pub fn clip_ring(ring: &[(f64, f64)], r: &Rect) -> Vec<(f64, f64)> {
    let mut a = ring.to_vec();
    for side in 0..4 {
        let d = |p: &(f64, f64)| match side {
            0 => p.0 - r.x0,
            1 => r.x1 - p.0,
            2 => p.1 - r.y0,
            _ => r.y1 - p.1,
        };
        let mut b = Vec::with_capacity(a.len() + 4);
        for i in 0..a.len() {
            let (p, q) = (a[i], a[(i + 1) % a.len()]);
            let (dp, dq) = (d(&p), d(&q));
            if dp >= 0.0 {
                b.push(p);
            }
            if (dp >= 0.0) != (dq >= 0.0) {
                let t = dp / (dp - dq);
                b.push((p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t));
            }
        }
        a = b;
        if a.len() < 3 {
            return vec![];
        }
    }
    a
}

fn build(sc: &Scene, o: &ModelOpts) -> Result<Model> {
    let dbu = sc.dbu();
    let region = o.region.unwrap_or(sc.extent()).intersect(&sc.extent());
    if region.is_empty() {
        bail!("the region does not overlap the layout");
    }
    let origin = region.center();
    let to_model = Xf { tx: -origin.0, ty: -origin.1, ..Xf::ID };
    let z = |s: usize| (sc.solids[s].z0 * o.z_scale, sc.solids[s].z1 * o.z_scale);

    // Estimate first, so oversized requests fail before any memory is used.
    let flat = sc.lib.flat_counts()[sc.top];
    if o.region.is_none() && flat * 12.0 > o.max_triangles as f64 * 8.0 && o.instancing == Instancing::Merged {
        bail!(
            "the flattened model would have roughly {:.1e} triangles (limit {:.1e}); export a region, fewer layers, or use shared instancing",
            flat * 12.0,
            o.max_triangles as f64
        );
    }
    let mut pl = Placements::default();
    walk(sc, &Everything(o.region), o.mask, 0.0, &mut pl);
    let (inside, partial): (Vec<_>, Vec<_>) = pl.0.into_iter().partition(|(c, i, xf)| {
        o.region.is_none_or(|r| {
            let b = xf.rect(&sc.cells[*c].chunks[*i].bbox);
            b.x0 >= r.x0 && b.y0 >= r.y0 && b.x1 <= r.x1 && b.y1 <= r.y1
        })
    });

    let mut keys: Vec<(usize, usize)> = inside.iter().map(|p| (p.0, p.1)).collect();
    keys.sort_unstable();
    keys.dedup();
    let cache: HashMap<(usize, usize), Mesh> = keys.par_iter().map(|&k| (k, chunk_mesh(sc, k.0, k.1))).collect();
    let visible = |s: u16| o.mask >> s & 1 == 1;
    let count = |m: &Mesh| m.parts.iter().filter(|p| visible(p.solid)).map(|p| p.all.len() / 3).sum::<usize>();
    let flat_tris: usize = inside.iter().map(|p| count(&cache[&(p.0, p.1)])).sum();
    let instanced = match o.instancing {
        Instancing::Shared => true,
        Instancing::Merged => false,
        Instancing::Auto => flat_tris > 2_000_000,
    };
    let stored = if instanced { cache.values().map(count).sum() } else { flat_tris };
    if stored > o.max_triangles || (instanced && inside.len() > 1_000_000) {
        bail!("the model would need {stored} triangles and {} placements; export a smaller region or fewer layers", inside.len());
    }

    let mut layers: Vec<Tris> = vec![Tris::default(); sc.tech.layers.len()];
    let mut meshes = Vec::new();
    let mut objects = Vec::new();
    if instanced {
        let mut ids: HashMap<(usize, usize, usize), usize> = HashMap::new();
        for k in &keys {
            let m = &cache[k];
            let mut per: Vec<(usize, Tris)> = Vec::new();
            for (pi, p) in m.parts.iter().enumerate().filter(|(_, p)| visible(p.solid)) {
                let l = sc.solids[p.solid as usize].layer;
                let i = per.iter().position(|e| e.0 == l).unwrap_or_else(|| {
                    per.push((l, Tris::default()));
                    per.len() - 1
                });
                add_mesh(&mut per[i].1, m, pi, &Xf::ID, dbu, &sc.solids[p.solid as usize], dbu, o.z_scale);
            }
            for (l, t) in per {
                ids.insert((k.0, k.1, l), meshes.len());
                meshes.push(t);
            }
        }
        for (c, i, xf) in &inside {
            let x = to_model.mul(xf);
            let mut seen = 0u64;
            for p in cache[&(*c, *i)].parts.iter().filter(|p| visible(p.solid)) {
                let l = sc.solids[p.solid as usize].layer;
                if seen >> l & 1 == 1 {
                    continue;
                }
                seen |= 1 << l;
                #[rustfmt::skip]
                let m = [
                    x.a as f32, x.c as f32, 0.0, 0.0,
                    x.b as f32, x.d as f32, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    (x.tx * dbu) as f32, (x.ty * dbu) as f32, 0.0, 1.0,
                ];
                objects.push(Object {
                    layer: l,
                    mesh: ids[&(*c, *i, l)],
                    xf: Some(m),
                });
            }
        }
    } else {
        // Layers are independent, so build them in parallel.
        layers.par_iter_mut().enumerate().for_each(|(l, t)| {
            for (c, i, xf) in &inside {
                let m = &cache[&(*c, *i)];
                for (pi, p) in m.parts.iter().enumerate() {
                    if visible(p.solid) && sc.solids[p.solid as usize].layer == l {
                        add_mesh(t, m, pi, &to_model.mul(xf), dbu, &sc.solids[p.solid as usize], dbu, o.z_scale);
                    }
                }
            }
        });
    }

    // Polygons that cross the region border are clipped and closed again.
    if let Some(r) = o.region {
        let r = to_model.rect(&r);
        let mut tri = Triangulator::default();
        // Sub-dbu precision keeps clipped slopes accurate.
        const SUB: f64 = 16.0;
        for (c, i, xf) in &partial {
            let x = to_model.mul(xf);
            for p in &sc.cells[*c].chunks[*i].parts {
                if !visible(p.cov.solid) || !r.touches(&x.rect(&p.cov.bbox)) {
                    continue;
                }
                let t = &mut layers[sc.solids[p.cov.solid as usize].layer];
                let (z0, z1) = z(p.cov.solid as usize);
                for k in p.start..p.end {
                    let ring: Vec<_> = sc.poly(*c, k as usize).iter().map(|q| x.apply(q[0] as f64, q[1] as f64)).collect();
                    let mut ring: Vec<Pt> = clip_ring(&ring, &r).iter().map(|q| [(q.0 * SUB).round() as i32, (q.1 * SUB).round() as i32]).collect();
                    ring.dedup();
                    if ring.len() < 3 {
                        continue;
                    }
                    let a = crate::geom::signed_area2(&ring);
                    if a == 0.0 {
                        continue;
                    }
                    if a < 0.0 {
                        ring.reverse();
                    }
                    let (pts, tris) = tri.run(&ring);
                    let solid = &sc.solids[p.cov.solid as usize];
                    let unit = dbu / SUB;
                    let insets = crate::mesh::corner_insets(&ring);
                    let limit = crate::mesh::collapse_limit(&ring, &insets) as f64;
                    let run = solid.run_um() / unit;
                    let run = if run > 0.0 { run.min(limit) } else { run };
                    prism(t, &ring, pts, tris, &insets, unit, z0, solid.slope_from * o.z_scale, z1, run, solid.sidewall_deg.to_radians().tan());
                }
            }
        }
    }
    for (l, t) in layers.into_iter().enumerate() {
        if !t.idx.is_empty() {
            objects.push(Object { layer: l, mesh: meshes.len(), xf: None });
            meshes.push(t);
        }
    }
    if o.substrate {
        let r = to_model.rect(&region);
        let lo = sc.die_bottom(o.mask, o.z_scale) / o.z_scale;
        let ring = [[r.x0 as i32, r.y0 as i32], [r.x1 as i32, r.y0 as i32], [r.x1 as i32, r.y1 as i32], [r.x0 as i32, r.y1 as i32]];
        let mut t = Tris::default();
        let flat = [[0.0; 2]; 4];
        prism(&mut t, &ring, &ring, &[0, 1, 2, 0, 2, 3], &flat, dbu, lo * o.z_scale, lo * o.z_scale, -sc.tech.sti() * o.z_scale, 0.0, 0.0);
        objects.push(Object {
            layer: SUBSTRATE,
            mesh: meshes.len(),
            xf: None,
        });
        meshes.push(t);
    }
    if objects.iter().all(|o| o.layer == SUBSTRATE) {
        bail!("nothing to export: no visible 3D layer has geometry in this region");
    }
    let triangles = meshes.iter().map(|m| m.idx.len() / 3).sum();
    Ok(Model {
        meshes,
        objects,
        origin: (origin.0 * dbu, origin.1 * dbu),
        instanced,
        triangles,
    })
}

fn prism(t: &mut Tris, ring: &[Pt], pts: &[Pt], tris: &[u32], insets: &[[f32; 2]], k: f64, z0: f64, knee: f64, z1: f64, run: f64, tan: f64) {
    let inset_of = |q: &Pt| crate::mesh::point_inset(ring, insets, *q);
    let p = |q: &Pt, z: f64, inset: [f32; 2]| [(q[0] as f64 * k + inset[0] as f64 * run * k) as f32, (q[1] as f64 * k + inset[1] as f64 * run * k) as f32, z as f32];
    let mut cap = |z: f64, n: f32, top: bool| {
        let b = t.pos.len() as u32;
        t.pos.extend(pts.iter().map(|q| p(q, z, if top { inset_of(q) } else { [0.0; 2] })));
        t.nrm.extend(pts.iter().map(|_| [0.0, 0.0, n]));
        for q in tris.chunks_exact(3) {
            let q = if n > 0.0 { [q[0], q[1], q[2]] } else { [q[0], q[2], q[1]] };
            t.idx.extend(q.map(|i| b + i));
        }
    };
    cap(z1, 1.0, true);
    cap(z0, -1.0, false);
    let foot = knee > z0 + 1e-9;
    for i in 0..ring.len() {
        let (a, c) = (&ring[i], &ring[(i + 1) % ring.len()]);
        let (dx, dy) = (c[0] as f32 - a[0] as f32, c[1] as f32 - a[1] as f32);
        let l = dx.hypot(dy).max(1e-9);
        let (nx, ny) = (dy / l, -dx / l);
        let nz = tan as f32;
        let ln = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        let slope_n = [nx / ln, ny / ln, nz / ln];
        let mut wall = |z_lo: f64, z_hi: f64, top_inset: bool, n: [f32; 3]| {
            let b = t.pos.len() as u32;
            let ia = if top_inset { inset_of(a) } else { [0.0; 2] };
            let ic = if top_inset { inset_of(c) } else { [0.0; 2] };
            t.pos.extend([p(a, z_lo, [0.0; 2]), p(c, z_lo, [0.0; 2]), p(c, z_hi, ic), p(a, z_hi, ia)]);
            t.nrm.extend([n; 4]);
            t.idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        };
        wall(if foot { knee } else { z0 }, z1, true, slope_n);
        if foot {
            wall(z0, knee, false, [nx, ny, 0.0]);
        }
    }
}

fn name_of(sc: &Scene, l: usize) -> String {
    if l == SUBSTRATE {
        "substrate".into()
    } else {
        sc.tech.layers[l].id.clone()
    }
}
/// Linear colour, opacity, metalness and roughness.
fn material(sc: &Scene, l: usize) -> ([f32; 3], f32, f32, f32) {
    let lin = |c: [u8; 3]| c.map(|v| (v as f32 / 255.0).powf(2.2));
    if l == SUBSTRATE {
        return (lin(crate::section::SILICON), 0.35, 0.0, 0.9);
    }
    let t = &sc.tech.layers[l];
    let metal = matches!(t.kind, Kind::Metal | Kind::Via | Kind::Contact | Kind::Mim);
    (lin(sc.rgb3(l)), if sc.connector(l) { crate::scene::CONNECTOR_ALPHA } else { t.opacity }, if metal { 0.4 } else { 0.0 }, if metal { 0.45 } else { 0.8 })
}

/// Writes a model; the extension selects the format (`glb`, `obj` or `stl`).
pub fn write_model(sc: &Scene, path: &Path, o: &ModelOpts) -> Result<ModelInfo> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    if !["glb", "obj", "stl"].contains(&ext.as_str()) {
        bail!("unsupported model format .{ext}; use .glb, .obj or .stl");
    }
    let mut o = o.clone();
    if ext != "glb" {
        o.instancing = Instancing::Merged; // the other formats cannot share meshes
    }
    let m = build(sc, &o)?;
    let bytes = match ext.as_str() {
        "glb" => {
            let b = glb(sc, &m)?;
            std::fs::write(path, &b)?;
            b.len()
        }
        "stl" => {
            let b = stl(&m);
            std::fs::write(path, &b)?;
            b.len()
        }
        _ => obj(sc, &m, path)?,
    };
    Ok(ModelInfo {
        format: ext,
        objects: m.objects.len(),
        unique_meshes: m.meshes.len(),
        triangles: m.triangles,
        bytes,
        instanced: m.instanced,
        origin_um: [m.origin.0, m.origin.1],
    })
}

fn glb(sc: &Scene, m: &Model) -> Result<Vec<u8>> {
    let mut used: Vec<usize> = m.objects.iter().map(|o| o.layer).collect();
    used.sort_unstable();
    used.dedup();
    let slot = |l: usize| used.binary_search(&l).unwrap();
    let materials: Vec<_> = used
        .iter()
        .map(|&l| {
            let (c, a, metal, rough) = material(sc, l);
            let mut j = json!({"name": name_of(sc, l), "pbrMetallicRoughness": {
                "baseColorFactor": [c[0], c[1], c[2], a], "metallicFactor": metal, "roughnessFactor": rough}});
            if a < 1.0 {
                j["alphaMode"] = json!("BLEND");
            }
            j
        })
        .collect();

    let mut bin: Vec<u8> = Vec::new();
    let (mut views, mut acc, mut meshes) = (vec![], vec![], vec![]);
    let mut mesh_layer = vec![0; m.meshes.len()];
    for o in &m.objects {
        mesh_layer[o.mesh] = o.layer;
    }
    for (i, t) in m.meshes.iter().enumerate() {
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in &t.pos {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let a = acc.len();
        for (data, target) in [(&t.pos, 34962), (&t.nrm, 34962)] {
            views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": data.len() * 12, "target": target}));
            bin.extend(data.iter().flatten().flat_map(|v| v.to_le_bytes()));
        }
        views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": t.idx.len() * 4, "target": 34963}));
        bin.extend(t.idx.iter().flat_map(|v| v.to_le_bytes()));
        let v = views.len() - 3;
        acc.push(json!({"bufferView": v, "componentType": 5126, "count": t.pos.len(), "type": "VEC3", "min": lo, "max": hi}));
        acc.push(json!({"bufferView": v + 1, "componentType": 5126, "count": t.nrm.len(), "type": "VEC3"}));
        acc.push(json!({"bufferView": v + 2, "componentType": 5125, "count": t.idx.len(), "type": "SCALAR"}));
        meshes.push(json!({"name": format!("{}_{i}", name_of(sc, mesh_layer[i])), "primitives": [{
            "attributes": {"POSITION": a, "NORMAL": a + 1}, "indices": a + 2, "material": slot(mesh_layer[i])}]}));
    }
    // Node 0 turns z-up into glTF's y-up. Below it, one group per layer.
    let mut nodes = vec![json!({"name": sc.lib.cells[sc.top].name, "rotation": [-std::f64::consts::FRAC_1_SQRT_2, 0.0, 0.0, std::f64::consts::FRAC_1_SQRT_2]})];
    let mut groups = vec![];
    for &l in &used {
        let objs: Vec<&Object> = m.objects.iter().filter(|o| o.layer == l).collect();
        if let [Object { xf: None, mesh, .. }] = objs[..] {
            groups.push(nodes.len());
            nodes.push(json!({"name": name_of(sc, l), "mesh": mesh}));
            continue;
        }
        let g = nodes.len();
        groups.push(g);
        nodes.push(json!({}));
        let first = nodes.len();
        for o in &objs {
            nodes.push(match o.xf {
                Some(x) => json!({"mesh": o.mesh, "matrix": x}),
                None => json!({"mesh": o.mesh}),
            });
        }
        nodes[g] = json!({"name": name_of(sc, l), "children": (first..nodes.len()).collect::<Vec<_>>()});
    }
    nodes[0]["children"] = json!(groups);
    let doc = json!({
        "asset": {"version": "2.0", "generator": "lithoview"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": nodes, "meshes": meshes, "materials": materials,
        "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": bin.len()}],
    });
    let mut js = serde_json::to_vec(&doc)?;
    while js.len() % 4 != 0 {
        js.push(b' ');
    }
    let total = 28 + js.len() + bin.len();
    if total > u32::MAX as usize {
        bail!("the GLB would exceed 4 GB; export a smaller region");
    }
    let mut out = Vec::with_capacity(total);
    out.extend(b"glTF");
    for v in [2u32, total as u32, js.len() as u32, 0x4E4F_534A] {
        out.extend(v.to_le_bytes());
    }
    out.extend(js);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(0x004E_4942u32.to_le_bytes());
    out.extend(bin);
    Ok(out)
}

fn stl(m: &Model) -> Vec<u8> {
    let mut out = vec![0u8; 80];
    out[..9].copy_from_slice(b"lithoview");
    // The substrate would swallow the wells in a single-material format.
    let objs: Vec<_> = m.objects.iter().filter(|o| o.layer != SUBSTRATE).map(|o| &m.meshes[o.mesh]).collect();
    let n: usize = objs.iter().map(|t| t.idx.len() / 3).sum();
    out.extend((n as u32).to_le_bytes());
    for t in objs {
        for q in t.idx.chunks_exact(3) {
            let v = t.nrm[q[0] as usize].iter().chain(q.iter().flat_map(|i| &t.pos[*i as usize]));
            out.extend(v.flat_map(|f| f.to_le_bytes()));
            out.extend([0, 0]);
        }
    }
    out
}

fn obj(sc: &Scene, m: &Model, path: &Path) -> Result<usize> {
    use std::io::Write;
    let mtl = path.with_extension("mtl");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&mtl)?);
    let mut seen = Vec::new();
    for o in &m.objects {
        if !seen.contains(&o.layer) {
            seen.push(o.layer);
            let (c, a, ..) = material(sc, o.layer);
            let c = c.map(|v| v.powf(1.0 / 2.2));
            writeln!(f, "newmtl {}\nKd {:.4} {:.4} {:.4}\nd {a}\n", name_of(sc, o.layer), c[0], c[1], c[2])?;
        }
    }
    f.flush()?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "# lithoview, units: um, z up\nmtllib {}", mtl.file_name().unwrap().to_string_lossy())?;
    let mut base = 1;
    for o in &m.objects {
        let t = &m.meshes[o.mesh];
        writeln!(f, "o {0}\nusemtl {0}", name_of(sc, o.layer))?;
        for p in &t.pos {
            writeln!(f, "v {} {} {}", p[0], p[1], p[2])?;
        }
        for q in t.idx.chunks_exact(3) {
            writeln!(f, "f {} {} {}", q[0] + base, q[1] + base, q[2] + base)?;
        }
        base += t.pos.len() as u32;
    }
    f.flush()?;
    Ok(std::fs::metadata(path)?.len() as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clipping() {
        let r = Rect::new(0.0, 0.0, 10.0, 10.0);
        let a = |v: &[(f64, f64)]| (0..v.len()).map(|i| (v[i], v[(i + 1) % v.len()])).map(|(p, q)| p.0 * q.1 - q.0 * p.1).sum::<f64>() / 2.0;
        assert_eq!(a(&clip_ring(&[(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)], &r)), 25.0);
        assert!(clip_ring(&[(20.0, 20.0), (30.0, 20.0), (30.0, 30.0)], &r).is_empty());
    }
}
