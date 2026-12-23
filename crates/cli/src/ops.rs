//! Operations shared by the command line and the MCP server. Arguments are JSON
//! objects, so both front ends accept the same options and behave the same way.

use anyhow::{anyhow, bail, Context, Result};
use litho_core::cpu2d::{self, Opts2d};
use litho_core::cpu3d::{self, Opts3d};
use litho_core::export::{write_model, Instancing, ModelOpts};
use litho_core::html;
use litho_core::section::{self, SectionOpts};
use litho_core::scene::Scene;
use litho_core::session::Session;
use std::borrow::Cow;
use litho_core::tech::parse_color;
use serde_json::{json, Value};
use std::path::Path;

pub struct Rendered {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub meta: Value,
}

fn num(a: &Value, k: &str) -> Result<Option<f64>> {
    match &a[k] {
        Value::Null => Ok(None),
        v => v.as_f64().filter(|v| v.is_finite()).map(Some).ok_or_else(|| anyhow!("{k} must be a number")),
    }
}
fn flag(a: &Value, k: &str, d: bool) -> bool {
    a[k].as_bool().unwrap_or(d)
}
fn arr<const N: usize>(a: &Value, k: &str) -> Result<Option<[f64; N]>> {
    match &a[k] {
        Value::Null => Ok(None),
        Value::Array(v) if v.len() == N => {
            let mut o = [0.0; N];
            for (o, v) in o.iter_mut().zip(v) {
                *o = v.as_f64().ok_or_else(|| anyhow!("{k} must contain numbers"))?;
            }
            Ok(Some(o))
        }
        _ => bail!("{k} must be an array of {N} numbers (micrometres)"),
    }
}
pub fn strings(a: &Value, k: &str) -> Vec<String> {
    match &a[k] {
        Value::String(s) => vec![s.clone()],
        Value::Array(v) => v.iter().filter_map(|s| s.as_str().map(String::from)).collect(),
        _ => vec![],
    }
}
fn size(a: &Value, dw: usize, dh: usize) -> Result<(usize, usize)> {
    let w = num(a, "width")?.map_or(dw, |v| v as usize);
    let h = num(a, "height")?.map_or(dh, |v| v as usize);
    if !(16..=16384).contains(&w) || !(16..=16384).contains(&h) {
        bail!("image size must be between 16 and 16384 pixels per side");
    }
    Ok((w, h))
}
fn background(a: &Value) -> Result<[u8; 3]> {
    match a["background"].as_str().unwrap_or("dark") {
        "dark" => Ok([20, 23, 28]),
        "light" => Ok([250, 250, 248]),
        c => parse_color(c).ok_or_else(|| anyhow!("background must be dark, light or #rrggbb")),
    }
}
/// The scene with the layers above the silicon pulled apart, if `explode` asks for it.
fn exploded<'a>(s: &'a Session, a: &Value) -> Result<Cow<'a, Scene>> {
    match num(a, "explode")? {
        Some(k) if !(0.0..=10.0).contains(&k) => bail!("explode must be between 0 and 10"),
        Some(k) if k > 0.0 => {
            let mut sc = s.scene.clone();
            sc.explode = k;
            sc.restack();
            Ok(Cow::Owned(sc))
        }
        _ => Ok(Cow::Borrowed(&s.scene)),
    }
}

fn z_scale(a: &Value) -> Result<Option<f64>> {
    match num(a, "z_scale")? {
        Some(z) if !(0.01..=1000.0).contains(&z) => bail!("z_scale must be between 0.01 and 1000"),
        z => Ok(z),
    }
}

/// Image size that matches the region's aspect ratio when only the width is known.
fn fit_height(a: &Value, w: f64, h: f64) -> Value {
    let mut a = a.clone();
    if a["height"].is_null() {
        let width = a["width"].as_f64().unwrap_or(1400.0);
        a["height"] = json!((width * h / w.max(1e-9)).clamp(300.0, 2000.0).round());
    }
    a
}

pub fn top(s: &Session, a: &Value) -> Result<Rendered> {
    let region = s.region(arr::<4>(a, "region")?)?;
    let r = region.unwrap_or(s.scene.extent());
    let (width, height) = size(&fit_height(a, r.w(), r.h()), 1400, 1000)?;
    let mask = s.mask(&strings(a, "layers"), &strings(a, "hide"), true)?;
    let o = Opts2d {
        width,
        height,
        region,
        background: background(a)?,
        mask,
        min_px: num(a, "detail_px")?.unwrap_or(2.0),
        decorations: !flag(a, "plain", false),
        pins: flag(a, "pins", false),
    };
    let img = cpu2d::render(&s.scene, &o);
    let v = cpu2d::frame(&r, width, height, if region.is_some() { 0.0 } else { 0.04 });
    let k = s.scene.dbu();
    let b = v.rect.scale(k);
    Ok(Rendered {
        bytes: img.png()?,
        mime: "image/png",
        meta: json!({"view": "top", "width": width, "height": height, "window_um": [b.x0, b.y0, b.x1, b.y1], "um_per_px": k / v.px_per_dbu}),
    })
}

pub fn cut(s: &Session, a: &Value, svg: bool) -> Result<Rendered> {
    let k = s.scene.dbu();
    let e = s.scene.extent();
    let line = match arr::<4>(a, "line")? {
        Some(l) => l.map(|v| v / k),
        // Default: a horizontal cut through the middle.
        None => [e.x0, e.center().1, e.x1, e.center().1],
    };
    if line[0] == line[2] && line[1] == line[3] {
        bail!("the cut line needs two different points");
    }
    let mask = s.mask(&strings(a, "layers"), &strings(a, "hide"), false)?;
    let (width, height) = size(a, 1400, 600)?;
    let o = SectionOpts {
        width,
        height,
        background: background(a)?,
        z_scale: z_scale(a)?,
        decorations: !flag(a, "plain", false),
        z: s.scene.z_range(mask),
    };
    let len = (line[2] - line[0]).hypot(line[3] - line[1]);
    let sec = section::cut(&s.scene, (line[0], line[1]), (line[2], line[3]), mask, Some(width as f64 / len));
    let exag = section::layout(&s.scene, &sec, &o).1;
    let mut meta = json!({"view": "section", "width": width, "height": height, "from_um": sec.from, "to_um": sec.to,
        "length_um": sec.length, "vertical_exaggeration": exag, "slab_count": sec.slabs.len()});
    if flag(a, "data", false) {
        // The data is exact even though the picture uses level of detail.
        let exact = section::cut(&s.scene, (line[0], line[1]), (line[2], line[3]), mask, None);
        let limit = num(a, "limit")?.unwrap_or(2000.0) as usize;
        meta["slab_count"] = json!(exact.slabs.len());
        meta["slabs"] = json!(exact.slabs.iter().take(limit).collect::<Vec<_>>());
    }
    Ok(if svg {
        Rendered { bytes: section::render_svg(&s.scene, &sec, &o).into_bytes(), mime: "image/svg+xml", meta }
    } else {
        Rendered { bytes: section::render(&s.scene, &sec, &o).png()?, mime: "image/png", meta }
    })
}

pub fn view3d(s: &Session, a: &Value) -> Result<Rendered> {
    let region = s.region(arr::<4>(a, "region")?)?;
    let (width, height) = size(a, 1400, 900)?;
    let mask = s.mask(&strings(a, "layers"), &strings(a, "hide"), false)?;
    let sc = exploded(s, a)?;
    let k = sc.dbu();
    let z = z_scale(a)?.unwrap_or(1.0);
    let el = num(a, "elevation")?.unwrap_or(35.0).clamp(-89.9, 89.9);
    let mut camera =
        cpu3d::default_camera(&sc, mask, region, num(a, "azimuth")?.unwrap_or(30.0), el, z, width as f64 / height as f64);
    if let Some(v) = num(a, "zoom")? {
        if v <= 0.0 {
            bail!("zoom must be positive");
        }
        camera.distance /= v;
    }
    let cut = arr::<4>(a, "cut")?.map(|l| l.map(|v| v / k)).map(|l| [(l[0], l[1]), (l[2], l[3])]);
    if cut.is_some_and(|c| c[0] == c[1]) {
        bail!("the cut line needs two different points");
    }
    let o = Opts3d {
        width,
        height,
        camera,
        background: background(a)?,
        mask,
        min_px: num(a, "detail_px")?.unwrap_or(3.0),
        aa: num(a, "aa")?.map_or(2, |v| (v as usize).clamp(1, 4)),
        substrate: flag(a, "substrate", true),
        translucent: flag(a, "translucent", false),
        region,
        cut,
    };
    let t = camera.target;
    Ok(Rendered {
        bytes: cpu3d::render(&sc, &o).png()?,
        mime: "image/png",
        meta: json!({"view": "3d", "width": width, "height": height, "azimuth": camera.azimuth, "elevation": camera.elevation,
            "distance_um": camera.distance, "target_um": [t.x, t.y, t.z], "z_scale": z}),
    })
}

pub fn query(s: &Session, a: &Value) -> Result<Value> {
    let region = s.region(arr::<4>(a, "region")?)?.ok_or_else(|| anyhow!("region is required"))?;
    let mask = s.mask(&strings(a, "layers"), &strings(a, "hide"), true)?;
    Ok(s.query(region, mask, num(a, "limit")?.unwrap_or(200.0) as usize))
}

pub fn export(s: &Session, a: &Value) -> Result<Value> {
    let out = a["output"].as_str().ok_or_else(|| anyhow!("output is required"))?;
    let path = Path::new(out);
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let z = z_scale(a)?.unwrap_or(1.0);
    let region = s.region(arr::<4>(a, "region")?)?;
    if ext == "html" || ext == "htm" {
        if region.is_some() {
            bail!("the HTML viewer always contains the whole cell; choose a smaller cell instead of a region");
        }
        let mut sc = exploded(s, a)?.into_owned();
        let mask = s.mask(&strings(a, "layers"), &strings(a, "hide"), false)?;
        for i in 0..sc.tech.layers.len() {
            sc.tech.layers[i].visible = sc.solids.iter().enumerate().any(|(k, b)| b.layer == i && mask >> k & 1 == 1);
        }
        let title = a["title"].as_str().map(String::from).unwrap_or_else(|| s.scene.lib.cells[s.scene.top].name.clone());
        sc.tech.translucent = flag(a, "translucent", false);
        let b = html::build(&sc, &title, z)?;
        std::fs::write(path, &b).with_context(|| format!("cannot write {out}"))?;
        return Ok(json!({"output": out, "format": "html", "bytes": b.len()}));
    }
    let o = ModelOpts {
        mask: s.mask(&strings(a, "layers"), &strings(a, "hide"), false)?,
        region,
        z_scale: z,
        substrate: flag(a, "substrate", false),
        instancing: match a["instancing"].as_str().unwrap_or("auto") {
            "auto" => Instancing::Auto,
            "shared" => Instancing::Shared,
            "merged" => Instancing::Merged,
            v => bail!("instancing must be auto, shared or merged, not {v}"),
        },
        max_triangles: num(a, "max_triangles")?.unwrap_or(20e6) as usize,
    };
    let i = write_model(&*exploded(s, a)?, path, &o)?;
    let mut v = serde_json::to_value(i)?;
    v["output"] = json!(out);
    Ok(v)
}

/// Changes thickness, visibility, opacity or layer assignment. Returns the resulting stack.
pub fn set_layers(s: &mut Session, a: &Value) -> Result<Value> {
    let mut t = s.scene.tech.clone();
    let entries = |k: &str| a[k].as_object().cloned().unwrap_or_default();
    for (n, v) in entries("thickness") {
        t.set_thickness(&n, v.as_f64().ok_or_else(|| anyhow!("thickness of {n} must be a number"))?)?;
    }
    for (n, v) in entries("visible") {
        let i = t.find(&n)?;
        t.layers[i].visible = v.as_bool().ok_or_else(|| anyhow!("visible.{n} must be true or false"))?;
    }
    for (n, v) in entries("opacity") {
        let i = t.find(&n)?;
        let v = v.as_f64().filter(|v| (0.0..=1.0).contains(v)).ok_or_else(|| anyhow!("opacity of {n} must be from 0 to 1"))?;
        t.layers[i].glass = Some(v as f32);
    }
    for (n, v) in entries("color") {
        let i = t.find(&n)?;
        t.layers[i].color = v.as_str().unwrap_or("").into();
    }
    let map = entries("map");
    for (k, v) in &map {
        t.add_mapping(v.as_str().ok_or_else(|| anyhow!("map.{k} must be a layer name"))?, k)?;
    }
    if map.is_empty() {
        t.validate()?;
        s.scene.tech = t;
        s.scene.restack();
    } else {
        s.set_tech(t)?;
    }
    Ok(json!(s.layers()))
}

/// Pins and text labels of the viewed cell, in um.
pub fn pins(s: &Session) -> Result<Value> {
    let sc = &s.scene;
    let k = sc.dbu();
    let pins: Vec<Value> = sc
        .pins()
        .iter()
        .map(|p| json!({"text": p.text, "at_um": [p.at.0 * k, p.at.1 * k], "layer": p.layer.map(|l| sc.tech.layers[l].id.clone()), "z_um": p.z}))
        .collect();
    Ok(json!({"cell": sc.lib.cells[sc.top].name, "pins": pins}))
}

/// Nets of the viewed cell: a summary of the named ones, or one net by `net` (name) or
/// `at` (point in um), with the pins of placed cells it reaches.
pub fn nets(s: &Session, a: &Value) -> Result<Value> {
    let sc = &s.scene;
    let list = sc.nets()?;
    let k = sc.dbu();
    let limit = num(a, "limit")?.unwrap_or(100.0) as usize;
    let u = |v: f64| (v * k * 1e6).round() / 1e6;
    let layers = |n: usize| list.layers(sc, n).iter().map(|&l| sc.tech.layers[l].id.clone()).collect::<Vec<_>>();
    let brief = |n: usize| {
        let net = &list.nets[n];
        let b = net.bbox;
        json!({"net": net.label(n), "aliases": net.aliases, "shapes": net.shapes.len(), "layers": layers(n),
               "pins": net.pins.len(), "bbox_um": [u(b.x0), u(b.y0), u(b.x1), u(b.y1)]})
    };
    let one = |n: usize| {
        let mut v = brief(n);
        let pins = &list.nets[n].pins;
        v["pins"] = json!(pins.iter().take(limit).map(|p| json!({"cell": p.cell, "pin": p.pin, "at_um": [u(p.at.0), u(p.at.1)]})).collect::<Vec<_>>());
        v["pins_total"] = json!(pins.len());
        v
    };
    if let Some(name) = a["net"].as_str() {
        let n = list.find(name).ok_or_else(|| anyhow!("no net named {name}"))?;
        return Ok(one(n));
    }
    if let Some([x, y]) = arr::<2>(a, "at")? {
        let mask = s.mask(&strings(a, "layers"), &strings(a, "hide"), true)?;
        let Some(i) = list.shape_at(sc, x / k, y / k, None, mask) else {
            return Ok(json!({"net": null, "note": "no conductor at this point"}));
        };
        let shape = &list.shapes[i];
        let mut v = one(shape.net as usize);
        v["layer"] = json!(sc.tech.layers[sc.solids[shape.solid as usize].layer].id);
        v["cell"] = json!(sc.lib.cells[shape.cell as usize].name);
        v["blocks"] = json!(sc.blocks_at(x / k, y / k).iter().map(|b| b.name.clone()).collect::<Vec<_>>());
        return Ok(v);
    }
    let mut named: Vec<usize> = (0..list.nets.len()).filter(|&n| list.nets[n].name.is_some()).collect();
    named.sort_by(|&a, &b| list.nets[a].name.cmp(&list.nets[b].name));
    Ok(json!({"cell": sc.lib.cells[sc.top].name, "shapes": list.shapes.len(), "nets": list.nets.len(),
              "named": named.iter().map(|&n| brief(n)).collect::<Vec<_>>(),
              "unnamed": list.nets.len() - named.len()}))
}
