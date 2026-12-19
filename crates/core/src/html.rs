//! Self-contained interactive HTML export (three.js, works offline).
//!
//! The page receives the *hierarchy*, not a flattened model: every cell's polygons are
//! stored once, and the page expands placements on the fly with the same culling and
//! level-of-detail rules as the native renderers.

use crate::geom::signed_area2;
use crate::mesh::Triangulator;
use crate::scene::{Cov, Scene};
use anyhow::Result;
use base64::Engine;
use std::io::Write;

/// Binary writer with one integer and one float stream.
#[derive(Default)]
struct Out {
    i: Vec<i32>,
    f: Vec<f64>,
}

impl Out {
    fn rect(&mut self, r: &crate::geom::Rect) {
        self.f.extend([r.x0, r.y0, r.x1, r.y1]);
    }
    fn cov(&mut self, v: &[Cov]) {
        self.i.push(v.len() as i32);
        for c in v {
            self.i.push(c.solid as i32);
            self.rect(&c.bbox);
            self.f.push(c.area);
        }
    }
}

/// Flattened polygon counts without the computed device regions.
fn drawn(lib: &crate::gds::Library) -> Vec<f64> {
    let mut n = vec![0.0; lib.cells.len()];
    for &c in &lib.order {
        let cell = &lib.cells[c];
        n[c] = cell.sets.iter().filter(|s| s.key.0 != crate::devices::DERIVED).map(|s| s.len() as f64).sum::<f64>()
            + cell.refs.iter().map(|r| n[r.cell as usize] * r.cols as f64 * r.rows as f64).sum::<f64>();
    }
    n
}

pub fn build(sc: &Scene, title: &str, z_scale: f64) -> Result<Vec<u8>> {
    // Keep only the cells below the top, renumbered in bottom-up order.
    let mut need = vec![false; sc.cells.len()];
    need[sc.top] = true;
    for &c in sc.lib.order.iter().rev() {
        if need[c] {
            sc.cells[c].insts.iter().for_each(|t| need[t.cell as usize] = true);
        }
    }
    let order: Vec<usize> = sc.lib.order.iter().copied().filter(|&c| need[c]).collect();
    let mut id = vec![0; sc.cells.len()];
    order.iter().enumerate().for_each(|(i, &c)| id[c] = i as i32);

    let mut o = Out::default();
    let mut tri = Triangulator::default();
    let mut ring = Vec::new();
    for &c in &order {
        let cell = &sc.cells[c];
        if cell.bbox.is_empty() {
            o.f.extend([0.0; 4]);
        } else {
            o.rect(&cell.bbox);
        }
        o.cov(&cell.cov);
        o.i.push(cell.chunks.len() as i32);
        for ch in &cell.chunks {
            o.rect(&ch.bbox);
            o.i.push(ch.parts.len() as i32);
            for p in &ch.parts {
                o.cov(std::slice::from_ref(&p.cov));
                o.i.push((p.end - p.start) as i32);
                for k in p.start..p.end {
                    ring.clear();
                    ring.extend_from_slice(sc.poly(c, k as usize));
                    if signed_area2(&ring) < 0.0 {
                        ring.reverse();
                    }
                    let (pts, idx) = tri.run(&ring);
                    // Quads split as 0-1-2-0-2-3 are implied; other outlines carry triangles,
                    // and separate cap points when the triangulator had to add corners.
                    let quad = idx == [0, 1, 2, 0, 2, 3];
                    let extra = pts != ring.as_slice();
                    o.i.extend([ring.len() as i32, if quad { 0 } else { idx.len() as i32 }, if extra { pts.len() as i32 } else { 0 }]);
                    o.i.extend(ring.iter().flatten());
                    if !quad {
                        o.i.extend(idx.iter().map(|&t| t as i32));
                    }
                    if extra {
                        o.i.extend(pts.iter().flatten());
                    }
                }
            }
        }
        o.i.push(cell.insts.len() as i32);
        for t in &cell.insts {
            o.i.extend([id[t.cell as usize], t.cols as i32, t.rows as i32]);
            o.f.extend([t.xf.a, t.xf.b, t.xf.c, t.xf.d, t.xf.tx, t.xf.ty, t.col[0], t.col[1], t.row[0], t.row[1]]);
        }
        o.i.push(cell.nodes.len() as i32);
        for n in &cell.nodes {
            o.i.extend([n.start as i32, n.end as i32, n.child as i32]);
            o.rect(&n.bbox);
            o.cov(&n.cov);
        }
    }
    let pack = |b: Vec<u8>| -> Result<String> {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(7));
        e.write_all(&b)?;
        Ok(base64::engine::general_purpose::STANDARD.encode(e.finish()?))
    };
    let meta = serde_json::json!({
        "title": title, "cell": sc.lib.cells[sc.top].name, "dbu": sc.dbu(), "top": id[sc.top], "cells": order.len(),
        "tech": sc.tech, "zScale": z_scale, "explode": sc.explode, "palettes": palettes(sc),
        "flat": drawn(&sc.lib)[sc.top],
    });
    let safe = |s: String| s.replace("</", "<\\/").replace("<!--", "<\\!--");
    let esc = title.replace('&', "&amp;").replace('<', "&lt;");
    let html = include_str!("../../../assets/web/viewer.html");
    // Replace from the back so inserted text is never scanned for markers.
    let mut out = String::with_capacity(html.len() + 1_500_000);
    let mut rest = html;
    while let Some(a) = rest.find("{{") {
        let b = a + rest[a..].find("}}").expect("closed marker");
        out.push_str(&rest[..a]);
        match &rest[a + 2..b] {
            "TITLE" => out.push_str(&esc),
            "META" => out.push_str(&safe(meta.to_string())),
            "INTS" => out.push_str(&pack(o.i.iter().flat_map(|v| v.to_le_bytes()).collect())?),
            "FLOATS" => out.push_str(&pack(o.f.iter().flat_map(|v| v.to_le_bytes()).collect())?),
            "THREE" => out.push_str(include_str!("../../../assets/web/three.module.min.js")),
            "VIEWER" => out.push_str(include_str!("../../../assets/web/viewer.js")),
            m => unreachable!("unknown marker {m}"),
        }
        rest = &rest[b + 2..];
    }
    out.push_str(rest);
    Ok(out.into_bytes())
}

/// Every colour palette, resolved to one colour per layer, for the viewer's menu. The first
/// entry is the colours as exported.
fn palettes(sc: &Scene) -> serde_json::Value {
    let base: Vec<&str> = sc.tech.layers.iter().map(|l| l.color.as_str()).collect();
    let list: Vec<serde_json::Value> = crate::palette::PALETTES
        .iter()
        .map(|(slug, title)| {
            let c = crate::palette::colors(&sc.tech, slug).unwrap_or_default();
            let colors: Vec<&str> = base.iter().enumerate().map(|(i, b)| c.get(i).and_then(|c| c.as_deref()).unwrap_or(b)).collect();
            // The page cannot know the PDK's own colours if a palette was applied on export.
            let name = if *slug == "pdk" { "As exported" } else { title };
            serde_json::json!({ "name": name, "colors": colors })
        })
        .collect();
    serde_json::Value::Array(list)
}
