//! Model Context Protocol server over stdio (JSON-RPC 2.0, one message per line).
//! Lets an AI agent open layouts, look at them and measure them.

use crate::ops;
use anyhow::{anyhow, bail, Result};
use base64::Engine;
use litho_core::session::{OpenOpts, Session};
use serde_json::{json, Value};
use std::io::{BufRead, Write};

const VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const INSTRUCTIONS: &str = "Process-aware GDSII viewer. Call open_layout first. All coordinates are micrometres in layout space; z = 0 is the silicon surface. Layers have generic ids (nwell, poly, contact, li, met1, via1, met2, ...) and any common alias works (M1, MET1, OD, GatPoly). Active and implant layers are masks: the silicon is shown as regions computed from them (n_sd, p_sd, n_tap, p_tap, n_channel, p_channel, gate_oxide, pwell). For a process that is not built in, pass its Virtuoso layer map as `layermap`; without one, layers are identified from their shapes, so check identify_layers. Start with view_top, zoom with `region`, then use view_section or view_3d to see the vertical structure. Use query_region or view_section with data=true for exact numbers instead of reading them off a picture.";

fn tools() -> Value {
    let layers = json!({"type": "array", "items": {"type": "string"}, "description": "Show only these layers (ids, aliases, or patterns like met*)"});
    let hide = json!({"type": "array", "items": {"type": "string"}, "description": "Hide these layers"});
    let region = json!({"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "x0,y0,x1,y1 in um; default is the whole cell"});
    let line = json!({"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "x0,y0,x1,y1 in um"});
    let int = |d: &str| json!({"type": "integer", "description": d});
    let number = |d: &str| json!({"type": "number", "description": d});
    let string = |d: &str| json!({"type": "string", "description": d});
    let boolean = |d: &str| json!({"type": "boolean", "description": d});
    let bg = string("dark, light or #rrggbb");
    let tool = |name: &str, desc: &str, props: Value, req: Value, ro: bool| {
        json!({"name": name, "description": desc,
            "inputSchema": {"type": "object", "properties": props, "required": req, "additionalProperties": false},
            "annotations": {"readOnlyHint": ro, "openWorldHint": false}})
    };
    json!([
        tool("open_layout", "Open a GDSII file (.gds, .gds.gz). Detects the process from layer numbers unless told otherwise. Returns a summary.",
            json!({"path": string("File path"), "cell": string("Top cell; default is the largest"),
                "tech": string("sky130, gf180mcu, ihp-sg13g2, generic, or a JSON stack file"),
                "layermap": string("Layer map file: Cadence Virtuoso (layer purpose stream datatype), Innovus, KLayout .lyp or plain text"),
                "map": {"type": "array", "items": {"type": "string"}, "description": "Assignments such as \"68/20=M1\""}}),
            json!(["path"]), true),
        tool("layout_info", "Summary of the open layout: size, hierarchy, layers with z ranges, notes.", json!({}), json!([]), true),
        tool("list_cells", "Cells with size and polygon counts, largest first.",
            json!({"filter": string("Case-insensitive substring"), "limit": int("Default 50")}), json!([]), true),
        tool("select_cell", "Make another cell the top of all views.", json!({"cell": string("Cell name")}), json!(["cell"]), false),
        tool("identify_layers", "What each GDS layer is, going by its shapes: the best guess first, with how sure it is (low, medium, high) and why, next to what it is assigned to now. Correct an assignment with set_layers `map`.", json!({}), json!([]), true),
        tool("set_layers", "Change layer thickness (um; \"die\" sets the die thickness), visibility, colour, opacity or GDS assignment. Heights are recomputed from the process order, so layers can never be stacked wrongly. Returns the stack.",
            json!({"thickness": {"type": "object", "description": "{\"met1\": 0.5}"}, "visible": {"type": "object", "description": "{\"poly\": false}"},
                "color": {"type": "object", "description": "{\"met1\": \"#3366ff\"}"}, "opacity": {"type": "object", "description": "0 to 1, used by translucent views: {\"met1\": 0.2}"}, "map": {"type": "object", "description": "{\"68/20\": \"met1\"}"}}), json!([]), false),
        tool("view_top", "Top view (2D) as an image. Returns the exact window so pixels can be converted to um.",
            json!({"region": region, "layers": layers, "hide": hide, "width": int("Pixels"), "height": int("Pixels"), "background": bg, "pins": boolean("Draw the pins and text labels of the cell")}), json!([]), true),
        tool("list_pins", "Pins and text labels of the current cell (not of the cells placed in it), with position, layer and height.", json!({}), json!([]), true),
        tool("view_section", "Vertical cross section along a line, as an image and optionally exact slab data.",
            json!({"line": line, "layers": layers, "hide": hide, "z_scale": number("Vertical exaggeration; default fills the image"),
                "data": boolean("Also return every slab with layer, t0, t1, z0, z1 (um)"), "limit": int("Maximum slabs returned, default 2000"),
                "width": int("Pixels"), "height": int("Pixels"), "background": bg}), json!([]), true),
        tool("view_3d", "Perspective 3D image of the layer stack. A region is cut out cleanly; `cut` removes everything right of a line and shows the cut face.",
            json!({"region": region, "cut": line, "azimuth": number("Degrees; 0 looks along +y"), "elevation": number("Degrees above the wafer"),
                "zoom": number("1 fits the region"), "z_scale": number("Vertical exaggeration"), "explode": number("Pull the layers above the silicon apart; 1 spreads them over a height equal to the width of the layout"), "substrate": boolean("Translucent silicon, default true"), "translucent": boolean("See through wires and vias to the devices below; opacities come from set_layers"),
                "layers": layers, "hide": hide, "width": int("Pixels"), "height": int("Pixels"), "background": bg}), json!([]), true),
        tool("list_nets", "Connectivity of the current cell. Without arguments: the nets named by its labels, with layers, size and how many pins of placed cells they reach. With `net` (a label or netN) or `at` ([x, y] um): that one net, with the pins it reaches; `at` also gives the layer, source cell and blocks there.",
            json!({"net": string("Net name"), "at": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2, "description": "x,y in um"}, "layers": layers, "hide": hide, "limit": int("Most pins listed, default 100")}), json!([]), true),
        tool("query_region", "Polygons touching a region, with layer, source cell, z range and points in um, and the placed blocks (cell instances) under its centre, outermost first.",
            json!({"region": region, "layers": layers, "hide": hide, "limit": int("Default 200")}), json!(["region"]), true),
        tool("export_model", "Write a file: .glb, .obj, .stl (3D model) or .html (interactive three.js viewer).",
            json!({"output": string("Output path; the extension selects the format"), "region": region, "layers": layers, "hide": hide,
                "z_scale": number("Vertical exaggeration"), "explode": number("Pull the layers above the silicon apart; 1 spreads them over a height equal to the width of the layout"), "substrate": boolean("Include the silicon block"), "translucent": boolean("Start the .html viewer in translucent mode"),
                "instancing": {"type": "string", "enum": ["auto", "shared", "merged"]}}), json!(["output"]), false),
    ])
}

fn call(state: &mut Option<Session>, name: &str, a: &Value) -> Result<Vec<Value>> {
    let text = |v: &Value| json!({"type": "text", "text": v.to_string()});
    let image = |r: ops::Rendered| {
        vec![
            json!({"type": "image", "data": base64::engine::general_purpose::STANDARD.encode(&r.bytes), "mimeType": r.mime}),
            text(&r.meta),
        ]
    };
    if name == "open_layout" {
        let o = OpenOpts {
            tech: a["tech"].as_str().map(Into::into),
            layermap: a["layermap"].as_str().map(Into::into),
            map: ops::strings(a, "map"),
            thickness: vec![],
            cell: a["cell"].as_str().map(Into::into),
        };
        let s = Session::open(a["path"].as_str().ok_or_else(|| anyhow!("path is required"))?, &o)?;
        let info = s.info();
        *state = Some(s);
        return Ok(vec![text(&info)]);
    }
    let s = state.as_mut().ok_or_else(|| anyhow!("no layout is open; call open_layout first"))?;
    Ok(match name {
        "layout_info" => vec![text(&s.info())],
        "list_cells" => vec![text(&s.cells(a["filter"].as_str().unwrap_or(""), a["limit"].as_u64().unwrap_or(50) as usize))],
        "select_cell" => {
            s.set_cell(a["cell"].as_str().ok_or_else(|| anyhow!("cell is required"))?)?;
            vec![text(&s.info())]
        }
        "identify_layers" => vec![text(&s.identified())],
        "set_layers" => vec![text(&ops::set_layers(s, a)?)],
        "view_top" => image(ops::top(s, a)?),
        "list_pins" => vec![text(&ops::pins(s)?)],
        "view_section" => image(ops::cut(s, a, false)?),
        "view_3d" => image(ops::view3d(s, a)?),
        "query_region" => vec![text(&ops::query(s, a)?)],
        "list_nets" => vec![text(&ops::nets(s, a)?)],
        "export_model" => vec![text(&ops::export(s, a)?)],
        _ => bail!("unknown tool {name}"),
    })
}

pub fn serve(mut state: Option<Session>) -> Result<()> {
    let stdin = std::io::stdin().lock();
    let mut out = std::io::stdout().lock();
    for line in stdin.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(r) = handle(&mut state, &line) {
            writeln!(out, "{r}")?;
            out.flush()?;
        }
    }
    Ok(())
}

fn handle(state: &mut Option<Session>, line: &str) -> Option<Value> {
    let m: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})),
    };
    let id = m.get("id")?.clone(); // notifications need no reply
    let p = &m["params"];
    let result = match m["method"].as_str().unwrap_or("") {
        "initialize" => {
            let want = p["protocolVersion"].as_str().unwrap_or("");
            let v = if VERSIONS.contains(&want) { want } else { VERSIONS[0] };
            json!({"protocolVersion": v, "capabilities": {"tools": {}}, "instructions": INSTRUCTIONS,
                "serverInfo": {"name": "lithoview", "version": env!("CARGO_PKG_VERSION")}})
        }
        "ping" => json!({}),
        "tools/list" => json!({"tools": tools()}),
        "tools/call" => {
            let none = json!({});
            let args = p.get("arguments").unwrap_or(&none);
            let name = p["name"].as_str().unwrap_or("");
            // A bug in one request must not end the session.
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| call(state, name, args)))
                .unwrap_or_else(|_| Err(anyhow!("internal error while running {name}")));
            match r {
                Ok(c) => json!({"content": c, "isError": false}),
                Err(e) => json!({"content": [{"type": "text", "text": format!("{e:#}")}], "isError": true}),
            }
        }
        other => {
            return Some(json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": format!("unknown method {other}")}}))
        }
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use litho_core::session::demo;

    #[test]
    fn protocol() {
        let mut st = None;
        let mut rpc = |m: &str, p: Value| handle(&mut st, &json!({"jsonrpc": "2.0", "id": 1, "method": m, "params": p}).to_string());
        assert_eq!(rpc("initialize", json!({"protocolVersion": "2025-06-18"})).unwrap()["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(rpc("tools/call", json!({"name": "view_top"})).unwrap()["result"]["isError"], true);
        assert!(rpc("nope", json!({})).unwrap()["error"].is_object());
        assert!(handle(&mut None, r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());

        let mut st = Some(Session::from_library("d".into(), demo::array(16, 16), &OpenOpts::default()).unwrap());
        for t in tools().as_array().unwrap() {
            let n = t["name"].as_str().unwrap();
            let a = match n {
                "open_layout" | "export_model" => continue,
                "select_cell" => json!({"cell": "TOP"}),
                "set_layers" => json!({"thickness": {"M1": 0.5}, "visible": {"poly": true}, "opacity": {"M1": 0.2}, "map": {"68/20": "Metal1"}}),
                "query_region" => json!({"region": [0, 0, 2, 2]}),
                "view_section" => json!({"data": true, "width": 300, "height": 200}),
                "view_top" => json!({"width": 200, "height": 150, "pins": true}),
                "view_3d" => json!({"width": 200, "height": 150, "translucent": true}),
                _ => json!({}),
            };
            let c = call(&mut st, n, &a).unwrap();
            assert!(!c.is_empty(), "{n}");
        }
        let s = st.unwrap();
        assert_eq!(s.scene.tech.layers[s.scene.tech.index("met1").unwrap()].thickness, 0.5);
    }
}
