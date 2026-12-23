//! `lithoview`: command line front end and MCP server.

mod mcp;
mod ops;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use litho_core::gds::write;
use litho_core::session::{demo, parse_region, OpenOpts, Session};
use litho_core::tech::{builtin_names, Tech};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "lithoview", version, about = "Process-aware GDSII viewer: top views, cross sections, 3D images and models",
    after_help = "Coordinates are micrometres. Layers accept any common name: met1, M1, MET1, OD, GatPoly, met*.\nCommands that write a file print one JSON object describing it.")]
struct Cli {
    /// Print machine-readable JSON
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone, Default)]
struct Source {
    /// GDSII file (.gds or .gds.gz)
    file: PathBuf,
    /// Top cell (default: the largest)
    #[arg(short, long)]
    cell: Option<String>,
    /// Process stack: sky130, gf180mcu, ihp-sg13g2, generic, or a JSON file (default: detect)
    #[arg(short, long)]
    tech: Option<String>,
    /// Layer map: Cadence Virtuoso (`layer purpose stream datatype`), Innovus, KLayout .lyp or plain text
    #[arg(long)]
    layermap: Option<PathBuf>,
    /// Assign a GDS layer, e.g. --map 68/20=M1 (repeatable)
    #[arg(long, value_name = "L/D=NAME")]
    map: Vec<String>,
    /// Override a thickness in um, e.g. --thickness met1=0.5 or die=100 (repeatable)
    #[arg(long, value_name = "LAYER=UM")]
    thickness: Vec<String>,
    /// Colours: pdk, klayout, okabe-ito, tol-muted, tol-vibrant or viridis (metals by height)
    #[arg(long)]
    palette: Option<String>,
    /// Draw the silicon as thick as the die (300 um unless --thickness die=...). By default
    /// it is a thin slab under the wells
    #[arg(long)]
    die_to_scale: bool,
}

impl Source {
    fn open(&self) -> Result<Session> {
        let mut s = Session::open(
            &self.file,
            &OpenOpts {
                tech: self.tech.clone(),
                layermap: self.layermap.clone(),
                map: self.map.clone(),
                thickness: self.thickness.clone(),
                cell: self.cell.clone(),
            },
        )?;
        if let Some(p) = &self.palette {
            litho_core::palette::apply(&mut s.scene.tech, p)?;
        }
        s.scene.tech.die_to_scale |= self.die_to_scale;
        for n in &s.notes {
            eprintln!("note: {n}");
        }
        Ok(s)
    }
}

#[derive(Args, Clone, Default)]
struct Select {
    /// Show only these layers, comma separated
    #[arg(short, long, value_delimiter = ',')]
    layers: Vec<String>,
    /// Hide these layers, comma separated
    #[arg(long, value_delimiter = ',')]
    hide: Vec<String>,
}

#[derive(Args, Clone, Default)]
struct Picture {
    /// Output file
    #[arg(short, long)]
    output: PathBuf,
    #[arg(short = 'W', long)]
    width: Option<u32>,
    #[arg(short = 'H', long)]
    height: Option<u32>,
    /// dark, light or #rrggbb
    #[arg(short, long, default_value = "dark")]
    background: String,
    /// No scale bar, axes or labels
    #[arg(long)]
    plain: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Summarise a layout
    Info {
        #[command(flatten)]
        src: Source,
    },
    /// Say what each GDS layer is, going by its shapes, with the next best guesses
    Identify {
        #[command(flatten)]
        src: Source,
    },
    /// List cells, largest first
    Cells {
        #[command(flatten)]
        src: Source,
        #[arg(short, long, default_value = "")]
        filter: String,
        #[arg(short, long, default_value_t = 40)]
        limit: usize,
    },
    /// Top view as PNG
    Top {
        #[command(flatten)]
        src: Source,
        #[command(flatten)]
        sel: Select,
        #[command(flatten)]
        pic: Picture,
        /// x0,y0,x1,y1 in um
        #[arg(short, long, allow_hyphen_values = true)]
        region: Option<String>,
        /// Merge detail smaller than this many pixels
        #[arg(long)]
        detail_px: Option<f64>,
        /// Draw the pins and text labels of the cell
        #[arg(long)]
        pins: bool,
    },
    /// Cross section as PNG, SVG or JSON
    Section {
        #[command(flatten)]
        src: Source,
        #[command(flatten)]
        sel: Select,
        #[command(flatten)]
        pic: Picture,
        /// Cut line x0,y0,x1,y1 in um (default: horizontal through the middle)
        #[arg(short = 'L', long, allow_hyphen_values = true)]
        line: Option<String>,
        /// Vertical exaggeration (default: fill the image)
        #[arg(short, long)]
        z_scale: Option<f64>,
    },
    /// 3D view as PNG, rendered without a GPU
    View3d {
        #[command(flatten)]
        src: Source,
        #[command(flatten)]
        sel: Select,
        #[command(flatten)]
        pic: Picture,
        /// Cut out x0,y0,x1,y1 in um
        #[arg(short, long, allow_hyphen_values = true)]
        region: Option<String>,
        /// Remove everything right of the line x0,y0,x1,y1
        #[arg(long, allow_hyphen_values = true)]
        cut: Option<String>,
        #[arg(short, long, default_value_t = 30.0, allow_hyphen_values = true)]
        azimuth: f64,
        #[arg(short, long, default_value_t = 35.0, allow_hyphen_values = true)]
        elevation: f64,
        #[arg(long, default_value_t = 1.0)]
        zoom: f64,
        #[arg(short, long, default_value_t = 1.0)]
        z_scale: f64,
        /// Pull the layers above the silicon apart; 1 spreads them over a height equal to the width of the layout
        #[arg(long, default_value_t = 0.0)]
        explode: f64,
        #[arg(long)]
        no_substrate: bool,
        /// See through wires and vias to the devices below
        #[arg(long)]
        translucent: bool,
        /// Opacity of single layers in translucent views, such as met1=0.1,poly=0.8
        #[arg(long, value_delimiter = ',')]
        opacity: Vec<String>,
    },
    /// Realistic die shot with thin-film colours and diffraction: .png, a turning .gif, or an
    /// interactive .html
    Shot {
        #[command(flatten)]
        src: Source,
        /// Output file: .png, .gif or .html
        #[arg(short, long)]
        output: PathBuf,
        #[arg(short = 'W', long)]
        width: Option<usize>,
        #[arg(short = 'H', long)]
        height: Option<usize>,
        /// dark, light or #rrggbb
        #[arg(short, long, default_value = "dark")]
        background: String,
        /// Turn of the die in its own plane, degrees
        #[arg(long, allow_hyphen_values = true)]
        spin: Option<f64>,
        /// Tilt about the screen's horizontal axis, degrees: 0 faces the viewer, -90 lies flat
        #[arg(long, allow_hyphen_values = true)]
        tilt: Option<f64>,
        /// Turn about the screen's vertical axis, degrees; 180 shows the back
        #[arg(long, allow_hyphen_values = true)]
        turn: Option<f64>,
        #[arg(long, default_value_t = 1.0)]
        zoom: f64,
        /// Texels on the longer side of the material maps
        #[arg(long, default_value_t = 2048)]
        texture: usize,
        /// Saturation of the film colours: 1 is physical, die shots are usually enhanced
        #[arg(long, default_value_t = 1.8)]
        vivid: f64,
        /// GIF: number of frames for one turn
        #[arg(long, default_value_t = 48)]
        frames: usize,
        /// GIF: seconds for one turn
        #[arg(long, default_value_t = 4.0)]
        seconds: f64,
    },
    /// Export .glb, .obj, .stl or an interactive .html
    Export {
        #[command(flatten)]
        src: Source,
        #[command(flatten)]
        sel: Select,
        #[arg(short, long)]
        output: String,
        #[arg(short, long, allow_hyphen_values = true)]
        region: Option<String>,
        #[arg(short, long, default_value_t = 1.0)]
        z_scale: f64,
        /// Pull the layers above the silicon apart; 1 spreads them over a height equal to the width of the layout.
        /// In .html it is where the viewer's slider starts
        #[arg(long, default_value_t = 0.0)]
        explode: f64,
        /// Include the silicon block (models only)
        #[arg(long)]
        substrate: bool,
        /// GLB: auto, shared (linked meshes per cell) or merged (one object per layer)
        #[arg(long, default_value = "auto")]
        instancing: String,
        /// See through wires and vias to the devices below (HTML only)
        #[arg(long)]
        translucent: bool,
        /// Opacity of single layers in translucent views, such as met1=0.1,poly=0.8
        #[arg(long, value_delimiter = ',')]
        opacity: Vec<String>,
        #[arg(long, default_value_t = 20_000_000)]
        max_triangles: usize,
    },
    /// Polygons in a region as JSON
    Query {
        #[command(flatten)]
        src: Source,
        #[command(flatten)]
        sel: Select,
        #[arg(short, long, allow_hyphen_values = true)]
        region: String,
        #[arg(long, default_value_t = 200)]
        limit: usize,
    },
    /// Nets of the cell: the named ones, or one net by name or point, with the pins it reaches
    Nets {
        #[command(flatten)]
        src: Source,
        #[command(flatten)]
        sel: Select,
        /// Net name (a label of the cell) or netN
        #[arg(long)]
        net: Option<String>,
        /// Point x,y in um: the net of the topmost conductor there (of the selected layers)
        #[arg(long, allow_hyphen_values = true)]
        at: Option<String>,
        /// Most pins to list
        #[arg(long, default_value_t = 100)]
        limit: usize,
    },
    /// Show or check process stacks
    Tech {
        /// Built-in name or JSON file; prints the JSON so it can be edited and passed to --tech
        name: Option<String>,
    },
    /// Write a synthetic SKY130 layout for trying things out
    Demo {
        #[arg(short, long, default_value = "demo.gds")]
        output: PathBuf,
        #[arg(long, default_value_t = 64)]
        columns: u32,
        #[arg(long, default_value_t = 64)]
        rows: u32,
    },
    /// Time loading and rendering of a layout
    Bench {
        #[command(flatten)]
        src: Source,
    },
    /// Run as a Model Context Protocol server on stdin/stdout
    Mcp {
        /// Open this layout at start
        file: Option<PathBuf>,
    },
    /// Open the graphical viewer
    Gui { file: Option<PathBuf> },
}

fn region(r: &Option<String>) -> Result<Value> {
    Ok(match r {
        Some(s) => json!(parse_region(s)?),
        None => Value::Null,
    })
}
fn args(sel: &Select, pic: Option<&Picture>, extra: Value) -> Value {
    let mut a = json!({"layers": sel.layers, "hide": sel.hide});
    if let Some(p) = pic {
        a["width"] = json!(p.width);
        a["height"] = json!(p.height);
        a["background"] = json!(p.background);
        a["plain"] = json!(p.plain);
    }
    for (k, v) in extra.as_object().unwrap() {
        a[k] = v.clone();
    }
    a
}
fn save(pic: &Picture, r: ops::Rendered, t: Instant) -> Result<()> {
    std::fs::write(&pic.output, &r.bytes).with_context(|| format!("cannot write {}", pic.output.display()))?;
    let mut m = r.meta;
    m["output"] = json!(pic.output.display().to_string());
    m["ms"] = json!(t.elapsed().as_millis());
    println!("{m}");
    Ok(())
}
fn ext(p: &std::path::Path) -> String {
    p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase()
}

fn with_opacity(mut s: Session, list: &[String]) -> Result<Session> {
    let mut m = serde_json::Map::new();
    for e in list {
        let v = e.split_once('=').and_then(|(n, v)| Some((n.trim(), v.trim().parse::<f64>().ok()?)));
        let (n, v) = v.ok_or_else(|| anyhow::anyhow!("--opacity needs layer=value, not {e}"))?;
        m.insert(n.into(), json!(v));
    }
    ops::set_layers(&mut s, &json!({"opacity": m}))?;
    Ok(s)
}

fn main() {
    let cli = Cli::parse();
    let json = cli.json;
    if let Err(e) = run(cli) {
        // A closed pipe (for example `| head`) is not an error worth reporting.
        if json {
            println!("{}", json!({"error": format!("{e:#}")}));
        } else {
            eprintln!("error: {e:#}");
        }
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    let t = Instant::now();
    match cli.cmd {
        Cmd::Info { src } => {
            let i = src.open()?.info();
            if cli.json {
                println!("{i}");
            } else {
                print_info(&i);
            }
        }
        Cmd::Identify { src } => {
            let i = src.open()?.identified();
            if cli.json {
                println!("{i}");
            } else {
                println!("{:<10} {:<10} {:<10} {:<7} {:<22} reason", "gds", "assigned", "guess", "", "or");
                for l in i["layers"].as_array().unwrap() {
                    let id = |v: &Value| v.as_str().unwrap_or("-").to_string();
                    let p = l["guesses"].as_array().unwrap();
                    let other: Vec<String> = p[1..].iter().map(|p| id(&p["id"])).filter(|p| p != "-").collect();
                    println!("{:<10} {:<10} {:<10} {:<7} {:<22} {}", id(&l["gds"]), id(&l["assigned"]), id(&p[0]["id"]), id(&p[0]["sure"]), other.join(" "), id(&p[0]["why"]));
                }
            }
        }
        Cmd::Cells { src, filter, limit } => {
            let c = src.open()?.cells(&filter, limit);
            if cli.json {
                println!("{c}");
            } else {
                println!("{:<48} {:>12} {:>14} {:>20}", "cell", "own polygons", "flattened", "size (um)");
                for x in c["cells"].as_array().unwrap() {
                    let s = x["size_um"].as_array().map_or("-".into(), |s| format!("{:.2} x {:.2}", s[0].as_f64().unwrap(), s[1].as_f64().unwrap()));
                    println!("{:<48} {:>12} {:>14} {:>20}", x["name"].as_str().unwrap(), x["own_polygons"], x["flattened_polygons"].as_f64().unwrap(), s);
                }
                println!("{} cells in total", c["total"]);
            }
        }
        Cmd::Top { src, sel, pic, region: r, detail_px, pins } => {
            if ext(&pic.output) != "png" {
                bail!("top views are written as .png");
            }
            let a = args(&sel, Some(&pic), json!({"region": region(&r)?, "detail_px": detail_px, "pins": pins}));
            save(&pic, ops::top(&src.open()?, &a)?, t)?;
        }
        Cmd::Section { src, sel, pic, line, z_scale } => {
            let e = ext(&pic.output);
            let data = e == "json";
            if !["png", "svg", "json"].contains(&e.as_str()) {
                bail!("sections are written as .png, .svg or .json");
            }
            let a = args(&sel, Some(&pic), json!({"line": region(&line)?, "z_scale": z_scale, "data": data, "limit": 1e9}));
            let mut r = ops::cut(&src.open()?, &a, e == "svg")?;
            if data {
                r.bytes = serde_json::to_vec_pretty(&r.meta)?;
                r.meta.as_object_mut().unwrap().remove("slabs");
            }
            save(&pic, r, t)?;
        }
        Cmd::View3d { src, sel, pic, region: r, cut, azimuth, elevation, zoom, z_scale, explode, no_substrate, translucent, opacity } => {
            if ext(&pic.output) != "png" {
                bail!("3D views are written as .png; use `export` for models and HTML");
            }
            let a = args(
                &sel,
                Some(&pic),
                json!({"region": region(&r)?, "cut": region(&cut)?, "azimuth": azimuth, "elevation": elevation,
                    "zoom": zoom, "z_scale": z_scale, "explode": explode, "substrate": !no_substrate, "translucent": translucent}),
            );
            save(&pic, ops::view3d(&with_opacity(src.open()?, &opacity)?, &a)?, t)?;
        }
        Cmd::Shot { src, output, width, height, background, spin, tilt, turn, zoom, texture, vivid, frames, seconds } => {
            use litho_core::shot::{Shot, ShotOpts};
            let e = ext(&output);
            if !["png", "gif", "html"].contains(&e.as_str()) {
                bail!("die shots are written as .png, .gif or .html");
            }
            if !(64..=8192).contains(&texture) {
                bail!("--texture must be between 64 and 8192");
            }
            let s = src.open()?;
            let shot = Shot::build(&s.scene, texture);
            let gif = e == "gif";
            let d = ShotOpts::default();
            let o = ShotOpts {
                width: width.unwrap_or(if gif { 560 } else { d.width }).clamp(16, 8192),
                height: height.unwrap_or(if gif { 560 } else { d.height }).clamp(16, 8192),
                spin: spin.unwrap_or(d.spin),
                tilt: tilt.unwrap_or(d.tilt),
                turn: turn.unwrap_or(d.turn),
                background: match background.as_str() {
                    "dark" => d.background,
                    "light" => [236, 237, 241],
                    c => litho_core::tech::parse_color(c).ok_or_else(|| anyhow::anyhow!("background must be dark, light or #rrggbb"))?,
                },
                aa: if gif { 2 } else { 3 },
                zoom,
                vivid,
            };
            let bytes = match e.as_str() {
                "png" => litho_core::shot::render(&shot, &o).png()?,
                "gif" => litho_core::shot::gif(&shot, &o, frames, seconds)?,
                _ => litho_core::shot::html(&shot, &s.scene, &o)?.into_bytes(),
            };
            std::fs::write(&output, &bytes).with_context(|| format!("cannot write {}", output.display()))?;
            println!("{}", json!({"output": output.display().to_string(), "bytes": bytes.len(), "texture": [shot.w, shot.h],
                "layers": shot.layers.iter().map(|l| &l.name).collect::<Vec<_>>(), "ms": t.elapsed().as_millis()}));
        }
        Cmd::Export { src, sel, output, region: r, z_scale, explode, substrate, instancing, max_triangles, translucent, opacity } => {
            let a = args(
                &sel,
                None,
                json!({"output": output, "region": region(&r)?, "z_scale": z_scale, "explode": explode, "substrate": substrate,
                    "instancing": instancing, "max_triangles": max_triangles, "translucent": translucent}),
            );
            let mut v = ops::export(&with_opacity(src.open()?, &opacity)?, &a)?;
            v["ms"] = json!(t.elapsed().as_millis());
            println!("{v}");
        }
        Cmd::Query { src, sel, region: r, limit } => {
            let a = args(&sel, None, json!({"region": parse_region(&r)?, "limit": limit}));
            println!("{}", ops::query(&src.open()?, &a)?);
        }
        Cmd::Nets { src, sel, net, at, limit } => {
            let at = match at {
                Some(p) => {
                    let v: Vec<f64> = p.split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>().map_err(|_| anyhow::anyhow!("--at takes x,y"))?;
                    anyhow::ensure!(v.len() == 2, "--at takes x,y");
                    json!(v)
                }
                None => Value::Null,
            };
            let a = args(&sel, None, json!({"net": net, "at": at, "limit": limit}));
            println!("{}", serde_json::to_string_pretty(&ops::nets(&src.open()?, &a)?)?);
        }
        Cmd::Tech { name: None } => println!("{}", builtin_names().join("\n")),
        Cmd::Tech { name: Some(n) } => println!("{}", serde_json::to_string_pretty(&Tech::load(&n)?)?),
        Cmd::Demo { output, columns, rows } => {
            if columns == 0 || rows == 0 || columns.max(rows) > 60_000 {
                bail!("columns and rows must be between 1 and 60000");
            }
            let lib = demo::array(columns, rows);
            std::fs::write(&output, write::library(&lib))?;
            let flat = lib.flat_counts()[lib.top(None)?];
            println!("{}", json!({"output": output.display().to_string(), "stored_polygons": lib.stored_polys(), "flattened_polygons": flat}));
        }
        Cmd::Bench { src } => bench(&src)?,
        Cmd::Mcp { file } => {
            let s = file.map(|f| Session::open(f, &OpenOpts::default())).transpose()?;
            mcp::serve(s)?;
        }
        Cmd::Gui { file } => {
            let exe = std::env::current_exe()?.with_file_name(format!("lithoview-gui{}", std::env::consts::EXE_SUFFIX));
            let mut c = std::process::Command::new(&exe);
            c.args(file);
            c.spawn().with_context(|| format!("cannot start {}", exe.display()))?;
        }
    }
    Ok(())
}

fn print_info(i: &Value) {
    let f = |v: &Value| v.as_f64().unwrap_or(0.0);
    println!("File        {}", i["file"].as_str().unwrap());
    println!("Top cell    {} ({} top cells, {} cells)", i["top_cell"].as_str().unwrap(), i["top_cell_count"], i["cells"]);
    println!("Size        {:.3} x {:.3} um, 1 dbu = {} um", f(&i["size_um"][0]), f(&i["size_um"][1]), i["dbu_um"]);
    println!("Polygons    {} stored, {} if flattened", i["stored_polygons"], f(&i["flattened_polygons"]));
    println!("Process     {} ({:.1}% of polygons on known layers)\n", i["tech"].as_str().unwrap(), f(&i["recognised_fraction"]) * 100.0);
    println!("{:<12} {:<28} {:<14} {:>10} {:>10} {:>20}", "layer", "name", "gds", "polygons", "thick um", "z um");
    for l in i["layers"].as_array().unwrap().iter().rev() {
        let gds: Vec<_> = l["gds"].as_array().unwrap().iter().filter_map(|g| g.as_str()).collect();
        let (t, z) = match l["thickness_um"].as_f64() {
            Some(t) => (t.to_string(), format!("{:.3} .. {:.3}", f(&l["z_um"][0]), f(&l["z_um"][1]))),
            None => ("-".into(), "2D only".into()),
        };
        println!("{:<12} {:<28} {:<14} {:>10} {:>10} {:>20}", l["id"].as_str().unwrap(), l["name"].as_str().unwrap(), if l["derived"] == true && gds.is_empty() { "computed".into() } else { gds.join(" ") }, if l["derived"] == true { "-".into() } else { l["polygons"].to_string() }, t, z);
    }
}

fn bench(src: &Source) -> Result<()> {
    let ms = |t: Instant| (t.elapsed().as_secs_f64() * 1e4).round() / 10.0;
    let t = Instant::now();
    let s = src.open()?;
    let open = ms(t);
    let e = s.scene.extent().scale(s.scene.dbu());
    let (cx, cy) = e.center();
    let mut views = serde_json::Map::new();
    for k in [1.0, 10.0, 100.0] {
        let (w, h) = (e.w() / k / 2.0, e.h() / k / 2.0);
        let r = json!([cx - w, cy - h, cx + w, cy + h]);
        let t = Instant::now();
        ops::top(&s, &json!({"region": r, "width": 1600, "height": 1000}))?;
        views.insert(format!("top_{k}x_ms"), json!(ms(t)));
        let t = Instant::now();
        ops::view3d(&s, &json!({"region": r, "width": 1600, "height": 1000, "aa": 1}))?;
        views.insert(format!("view3d_{k}x_ms"), json!(ms(t)));
    }
    let t = Instant::now();
    ops::cut(&s, &json!({}), false)?;
    views.insert("section_ms".into(), json!(ms(t)));
    println!("{}", json!({"open_ms": open, "stored_polygons": s.lib.stored_polys(),
        "flattened_polygons": s.scene.lib.flat_counts()[s.scene.top], "views": views}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Cli;
    use clap::CommandFactory;

    /// Catches clashing option names, such as two options sharing a short flag,
    /// which clap otherwise reports only when the command is run in a debug build.
    #[test]
    fn options_are_consistent() {
        Cli::command().debug_assert();
    }
}
