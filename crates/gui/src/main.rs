//! `lithoview-gui`: interactive top view, cross section and 3D view of a GDSII layout.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod cells;
mod gpu;
mod mapper;
mod shotgpu;

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Sense, Stroke, Vec2};
use eframe::egui_wgpu;
use glam::DVec3;
use gpu::{Frame3, Gpu, Pane};
use mapper::{swatch, used_colors, Ask, Mapper};
use litho_core::blocks::Block;
use litho_core::nets::Netlist;
use litho_core::cpu2d::{self, Opts2d};
use litho_core::cpu3d::{self, Opts3d};
use litho_core::export::{write_model, Instancing, ModelOpts};
use litho_core::geom::Rect;
use litho_core::html;
use litho_core::image::{length_label, nice};
use litho_core::pick::{Look, Mover};
use litho_core::section::{self, Section, SectionOpts, OXIDE, SILICON, STI};
use litho_core::session::{OpenOpts, Origin, Session};
use litho_core::tech::Kind;
use litho_core::walk::{Camera, View2};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};

const BG: [u8; 3] = [20, 23, 28];
const CUT: Color32 = Color32::from_rgb(255, 214, 64);
/// Outline of the block under the pointer.
const BLOCK: Color32 = Color32::from_rgb(110, 200, 255);
const VIEW3: Color32 = Color32::from_rgb(96, 170, 255);

/// Errors of the graphics card, picked up by the next frame. Left alone, wgpu would end the
/// program at the first one.
static GPU_ERRORS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(vec![]);

/// Notes when the memory is full. Rust then ends the program at once, without a panic.
struct Memory;

#[global_allocator]
static MEMORY: Memory = Memory;

impl Memory {
    #[cold]
    fn full(size: usize) {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        // Writing the report needs some memory itself, which may fail again.
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            report(&format!("Out of memory: no room for {size} more bytes\n{}", std::backtrace::Backtrace::force_capture()));
        }
    }
}

// SAFETY: everything is passed on to the system's allocator.
unsafe impl std::alloc::GlobalAlloc for Memory {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc(l) };
        if p.is_null() {
            Memory::full(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc_zeroed(l) };
        if p.is_null() {
            Memory::full(l.size());
        }
        p
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, size: usize) -> *mut u8 {
        let p = unsafe { std::alloc::System.realloc(p, l, size) };
        if p.is_null() {
            Memory::full(size);
        }
        p
    }
}

/// Where the reason for a crash is written.
fn crash_file() -> PathBuf {
    std::env::temp_dir().join("lithoview-crash.txt")
}

/// Adds a report to [`crash_file`].
fn report(text: &str) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(crash_file()) {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let _ = writeln!(f, "LithoView {} at {t} (seconds since 1970)\n{text}\n", env!("CARGO_PKG_VERSION"));
    }
}

/// The program has no console, so say why it ends: in a file and, unless it runs from a
/// script, in a message.
fn explain_crashes(quiet: bool) {
    let main = std::thread::current().id();
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |p| {
        before(p);
        report(&format!("{p}\n{}", std::backtrace::Backtrace::force_capture()));
        // Background work that fails is reported where its result is awaited.
        if !quiet && std::thread::current().id() == main {
            let text = format!("LithoView has to close because of an error:\n\n{p}\n\nDetails are in {}", crash_file().display());
            // From another thread, as this one may be in the middle of a window message.
            let _ = std::thread::spawn(move || {
                rfd::MessageDialog::new().set_level(rfd::MessageLevel::Error).set_title("LithoView").set_description(text).show();
            })
            .join();
        }
    }));
}

fn main() -> eframe::Result {
    let mut file = None;
    let mut shot = None;
    let mut demo_view = None;
    let mut play = None;
    let mut layermap = None;
    let mut translucent = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            // Automation: open the file, save a picture of the window and exit.
            "--screenshot" => shot = args.next().map(PathBuf::from),
            // Automation: start with this region (x0,y0,x1,y1 in um) and a cut through its middle.
            "--region" => demo_view = args.next().and_then(|s| litho_core::session::parse_region(&s).ok()),
            // Automation: scripted pointer input, see `Play`.
            "--play" => play = args.next().map(|s| Play::parse(&s)),
            "--translucent" => translucent = true,
            "--layermap" => layermap = args.next().map(PathBuf::from),
            _ => file = Some(PathBuf::from(a)),
        }
    }
    explain_crashes(shot.is_some());
    let mut opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1480.0, 920.0]).with_min_inner_size([760.0, 480.0]).with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    if let egui_wgpu::WgpuSetup::CreateNew(s) = &mut opts.wgpu_options.wgpu_setup {
        s.power_preference = egui_wgpu::wgpu::PowerPreference::HighPerformance;
        let base = s.device_descriptor.clone();
        s.device_descriptor = std::sync::Arc::new(move |a| {
            let mut d = base(a);
            d.required_features |= a.features() & egui_wgpu::wgpu::Features::DEPTH32FLOAT_STENCIL8;
            d.required_limits.max_buffer_size = a.limits().max_buffer_size.min(2 << 30);
            d
        });
    }
    eframe::run_native(
        "LithoView",
        opts,
        Box::new(move |cc| {
            cc.egui_ctx.set_theme(egui::Theme::Dark);
            let rs = cc.wgpu_render_state.as_ref().ok_or("this program needs a GPU that supports wgpu")?;
            rs.device.on_uncaptured_error(std::sync::Arc::new(|e: egui_wgpu::wgpu::Error| {
                if let Ok(mut l) = GPU_ERRORS.lock() {
                    // One failure makes many others follow.
                    if l.len() < 20 {
                        l.push(e.to_string());
                    }
                }
            }));
            let gpu = Gpu::new(rs);
            let (p2, p3) = (gpu.pane(rs), gpu.pane(rs));
            let mut app = App {
                gpu,
                p2,
                p3,
                doc: None,
                job: None,
                status: "Open a GDSII file, or drop one here".into(),
                error: None,
                layout: Layout::All,
                shot,
                frames: 0,
                start: demo_view,
                translucent,
                play,
                map: None,
                applying: None,
                waiting: None,
                masks_open: false,
            };
            if let Some(f) = file {
                app.load(f, OpenOpts { layermap, ..Default::default() }, &cc.egui_ctx);
            }
            Ok(Box::new(app))
        }),
    )
}

/// Layouts built into the app for trying it out: title, what it is, its kind, file name,
/// contents.
const EXAMPLES: [(&str, &str, &str, &str, &[u8]); 2] = [
    ("UART controller", "Standard cells, placed and routed · SKY130", "Digital", "uart_top.gds", include_bytes!("../../../assets/examples/uart_top.gds")),
    ("Telescopic-cascode OTA", "Fully differential amplifier · SKY130", "Analog", "tele_ota.gds", include_bytes!("../../../assets/examples/tele_ota.gds")),
];

/// One example on the start screen, as a card; true when clicked.
fn example_card(ui: &mut egui::Ui, title: &str, what: &str, kind: &str) -> bool {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(400.0, 62.0), Sense::click());
    let hover = resp.hovered();
    let p = ui.painter_at(rect.expand(1.0));
    p.rect(
        rect,
        8.0,
        if hover { Color32::from_rgb(40, 44, 54) } else { Color32::from_rgb(28, 31, 38) },
        Stroke::new(1.0, if hover { Color32::from_rgb(90, 130, 190) } else { Color32::from_rgb(52, 57, 68) }),
        egui::StrokeKind::Inside,
    );
    let left = rect.left() + 18.0;
    p.text(Pos2::new(left, rect.top() + 12.0), Align2::LEFT_TOP, title, FontId::proportional(15.5), Color32::from_gray(238));
    p.text(Pos2::new(left, rect.bottom() - 12.0), Align2::LEFT_BOTTOM, what, FontId::proportional(12.5), Color32::from_gray(150));
    // The kind as a small tag on the right.
    let g = p.layout_no_wrap(kind.into(), FontId::proportional(11.5), Color32::from_rgb(170, 200, 240));
    let tag = Align2::RIGHT_CENTER.anchor_size(Pos2::new(rect.right() - 16.0, rect.center().y), g.size() + Vec2::new(16.0, 6.0));
    p.rect_filled(tag, 9.0, Color32::from_rgb(34, 52, 78));
    p.galley(tag.center() - g.size() / 2.0, g, Color32::WHITE);
    if hover {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp.clicked()
}

#[derive(Clone, Copy, PartialEq)]
enum Layout {
    All,
    Top,
    Cut,
    Three,
}
#[derive(Clone, Copy)]
enum Grab {
    New,
    Start,
    End,
    Whole,
}

enum Done {
    Opened(Box<anyhow::Result<Session>>),
    Message(anyhow::Result<String>),
}

/// The realistic view tilts from lying back to facing down, never right over, degrees,
/// slowing smoothly over `REAL_SOFT` degrees before either end.
const REAL_TILT: [f64; 2] = [-85.0, 60.0];
const REAL_SOFT: f64 = 25.0;

/// Tilt `t` by `d` degrees, slowed near the ends of [`REAL_TILT`].
fn tilt_by(t: f64, d: f64) -> f64 {
    let room = if d < 0.0 { t - REAL_TILT[0] } else { REAL_TILT[1] - t };
    t + d * (room.max(0.0) / REAL_SOFT).min(1.0)
}

/// Realistic die shot mode of the 3D pane: material maps and the current pose.
struct Real {
    shot: std::sync::Arc<litho_core::shot::Shot>,
    lut: std::sync::Arc<litho_core::shot::Lut>,
    /// Pose, degrees: the die turns freely about the vertical (`turn`) and tilts within
    /// `REAL_TILT`.
    spin: f64,
    tilt: f64,
    turn: f64,
    /// Turning speed while dragged, and after a flick the speed above the idle curve,
    /// degrees per second.
    vel: f64,
    extra: f64,
    zoom: f64,
    vivid: f64,
    turning: bool,
    /// The die's material maps ready to upload, then on the GPU.
    maps: Option<shotgpu::Prepared>,
    gpu: Option<shotgpu::ShotGpu>,
}

impl Real {
    fn new(sc: &litho_core::scene::Scene) -> Real {
        let shot = litho_core::shot::Shot::build(sc, 2048);
        let lut = litho_core::shot::Lut::new(&shot);
        let maps = shotgpu::prepare(&shot, &lut);
        let o = litho_core::shot::ShotOpts::default();
        Real {
            shot: shot.into(),
            lut: lut.into(),
            spin: o.spin,
            tilt: o.tilt,
            turn: o.turn,
            // Turning slowly from the start, at the idle speed curve.
            vel: 0.0,
            extra: 0.0,
            zoom: 1.0,
            vivid: o.vivid,
            turning: true,
            maps: Some(maps),
            gpu: None,
        }
    }
    fn pose(&mut self, spin: f64, tilt: f64, turn: f64) {
        (self.spin, self.tilt, self.turn, self.vel, self.extra) = (spin, tilt, turn, 0.0, 0.0);
    }
    /// Idle turning speed here: slow facing front, fast round the back; 0 with Turn off.
    fn idle(&self) -> f64 {
        if self.turning {
            litho_core::shot::idle_speed(self.turn - litho_core::shot::ShotOpts::default().turn)
        } else {
            0.0
        }
    }
    fn rot(&self) -> glam::DMat3 {
        let o = litho_core::shot::ShotOpts { spin: self.spin, tilt: self.tilt, turn: self.turn, ..Default::default() };
        litho_core::shot::rotation(&o)
    }
}

struct Doc {
    /// Show the pins and text of the viewed cell.
    labels: bool,
    /// Those labels, and what they were made for (viewed cell and explode).
    pins: (String, Vec<litho_core::labels::Pin>),
    /// Blocks under the pointer in the top view, outermost first.
    hover: Vec<Block>,
    /// The same for the 3D view, and the pointer and camera they were found for.
    hover3: (String, Vec<Block>, Option<usize>),
    /// Nets of the viewed cell, the job finding them, and what they were found for.
    nets: Option<std::sync::Arc<Netlist>>,
    nets_job: Option<Receiver<anyhow::Result<Netlist>>>,
    /// Ends the net search when it is no longer wanted.
    nets_stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Why there are no nets.
    nets_off: Option<String>,
    nets_key: String,
    /// Conductor shape under the pointer in the top view.
    wire: Option<usize>,
    /// Selected net and the triangles of its shapes: solid and points in dbu, lowest first.
    net: Option<(u32, Vec<(u16, u32, Vec<[f64; 2]>)>)>,
    /// Cells opened from a block, to go back up: the parent of the viewed cell is last.
    trail: Vec<String>,
    /// The hierarchy for the cell menu, made when it is first shown.
    tree: Option<cells::CellTree>,
    /// Realistic die shot in the 3D pane.
    realistic: bool,
    real: Option<Real>,
    /// The material maps being made in the background.
    real_job: Option<std::sync::mpsc::Receiver<Real>>,
    /// The cell and the stack that the die shot was made for.
    real_key: (usize, String),
    real_failed: bool,
    /// Colour palette in use, by its short name, and the stack's own colours to go back to.
    palette: &'static str,
    pdk_colors: HashMap<String, String>,
    s: Session,
    /// Top view: centre in dbu and scale in pixels per dbu.
    center: (f64, f64),
    scale: f64,
    cam: Camera,
    cut: [(f64, f64); 2],
    grab: Option<Grab>,
    /// Same for the cut line in the overview map.
    mini_grab: Option<Grab>,
    cut3d: bool,
    substrate: bool,
    show_unmapped: bool,
    /// Visible part of the section, in um along the cut.
    window: (f64, f64),
    /// Height shown in the middle of the section once it is zoomed in, in um.
    zmid: f64,
    section: Section,
    section_key: String,
    section3: Section,
    section3_key: String,
    picked: Vec<String>,
    fitted: bool,
    fitted3: bool,
    /// Size of the open cell if it were flattened.
    flat: f64,
    /// Point of the model that the current drag in the 3D view holds on to.
    held: Option<glam::DVec3>,
    /// What the turning wheel zooms to: cursor, point, its distance at first, time of the
    /// last turn.
    grip: Option<(Pos2, glam::DVec3, f64, f64)>,
    /// View and height range before the layers were pulled apart, and the view that gave.
    unexploded: Option<(Camera, (f64, f64), Camera)>,
    /// Cut plane of the last 3D frame, with the kept side on its left.
    plane: Option<[(f64, f64); 2]>,
    /// The 3D view was sent to another place since the last frame.
    jumped: bool,
    /// Fading of close layers, and whether the isolation is shown.
    look: Look,
    /// Opacity of the isolation in the translucent mode.
    trench: f32,
    mini: Option<(String, egui::TextureHandle)>,
    /// Size of the top view in points.
    pane: (f64, f64),
}

struct App {
    gpu: Gpu,
    p2: Pane,
    p3: Pane,
    doc: Option<Doc>,
    job: Option<Receiver<Done>>,
    status: String,
    error: Option<String>,
    layout: Layout,
    shot: Option<PathBuf>,
    frames: usize,
    start: Option<[f64; 4]>,
    /// First document opens in translucent mode.
    translucent: bool,
    play: Option<Play>,
    map: Option<Mapper>,
    applying: Option<std::sync::mpsc::Receiver<anyhow::Result<Session>>>,
    /// Layer map or stack that was dropped before any layout.
    waiting: Option<OpenOpts>,
    masks_open: bool,
}

fn rgb(c: [u8; 3]) -> Color32 {
    Color32::from_rgb(c[0], c[1], c[2])
}

impl Drop for Doc {
    fn drop(&mut self) {
        self.nets_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Doc {
    /// Labels of the viewed cell, made again when the cell or the stack heights change.
    /// Only those on visible layers.
    fn pins(&mut self) -> Vec<litho_core::labels::Pin> {
        let sc = &self.s.scene;
        let key = format!("{} {} {}", sc.top, sc.explode, sc.solids.iter().map(|s| s.z1).sum::<f64>());
        if self.pins.0 != key {
            self.pins = (key, sc.pins());
        }
        self.pins.1.iter().filter(|p| p.layer.is_none_or(|l| sc.tech.layers[l].visible)).cloned().collect()
    }

    /// Finds the nets in the background when the cell or the layer assignment changes.
    fn poll_nets(&mut self, ctx: &egui::Context) {
        let sc = &self.s.scene;
        let key = format!("{} {}", sc.top, sc.tech.layers.iter().map(|l| l.gds.join(",")).collect::<Vec<_>>().join(";"));
        if key != self.nets_key {
            self.nets_key = key;
            (self.nets, self.net, self.wire, self.nets_off) = (None, None, None, None);
            self.nets_stop.store(true, std::sync::atomic::Ordering::Relaxed);
            self.nets_stop = Default::default();
            let stop = self.nets_stop.clone();
            let (tx, rx) = channel();
            let sc = sc.clone();
            std::thread::spawn(move || {
                let _ = tx.send(sc.nets_until(&stop));
            });
            self.nets_job = Some(rx);
        }
        if let Some(rx) = &self.nets_job {
            match rx.try_recv() {
                Ok(n) => {
                    match n {
                        Ok(n) => self.nets = Some(std::sync::Arc::new(n)),
                        Err(e) => self.nets_off = Some(e.to_string()),
                    }
                    self.nets_job = None;
                    ctx.request_repaint();
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(100)),
                Err(_) => self.nets_job = None,
            }
        }
    }

    /// Selects the net of `shape`, or clears the selection; selecting the selected net
    /// again clears it too.
    fn select_net(&mut self, shape: Option<usize>) {
        let (Some(list), Some(i)) = (self.nets.clone(), shape) else {
            self.net = None;
            return;
        };
        let n = list.shapes[i].net;
        if self.net.as_ref().is_some_and(|x| x.0 == n) {
            self.net = None;
            return;
        }
        let sc = &self.s.scene;
        let mut tri = litho_core::mesh::Triangulator::default();
        let mut out = vec![];
        for &k in &list.nets[n as usize].shapes {
            let sh = &list.shapes[k as usize];
            let mut ring: Vec<litho_core::geom::Pt> = sh.pts.iter().map(|p| [p[0].round() as i32, p[1].round() as i32]).collect();
            if litho_core::geom::signed_area2(&ring) < 0.0 {
                ring.reverse();
            }
            let (pts, idx) = tri.run(&ring);
            out.push((sh.solid, k, idx.iter().map(|&j| [pts[j as usize][0] as f64, pts[j as usize][1] as f64]).collect()));
        }
        out.sort_by(|a, b| sc.solids[a.0 as usize].z1.total_cmp(&sc.solids[b.0 as usize].z1));
        self.net = Some((n, out));
    }

    /// What the selected net is: name, size, layers and the pins it reaches.
    fn net_info(&self) -> Option<String> {
        let (n, _) = self.net.as_ref()?;
        let list = self.nets.as_ref()?;
        let (n, sc) = (*n as usize, &self.s.scene);
        let net = &list.nets[n];
        let mut t = format!("Net {}", net.label(n));
        if !net.aliases.is_empty() {
            t += &format!(" (also {})", net.aliases.join(", "));
        }
        let layers: Vec<&str> = list.layers(sc, n).iter().map(|&l| sc.tech.layers[l].id.as_str()).collect();
        t += &format!("\n{} shapes on {}", net.shapes.len(), layers.join(" "));
        if !net.pins.is_empty() {
            // Pin names per cell, the library prefix dropped: "pfet_01v8_2T9JEF  B S (x4)".
            let mut cells: std::collections::BTreeMap<&str, (std::collections::BTreeSet<&str>, usize)> = Default::default();
            for p in &net.pins {
                let short = p.cell.rsplit("__").next().unwrap_or(&p.cell);
                let e = cells.entry(short).or_default();
                e.0.insert(&p.pin);
                e.1 += 1;
            }
            t += &format!("\nReaches {} pins in {} kinds of cell", net.pins.len(), cells.len());
            for (c, (pins, n)) in cells.iter().take(5) {
                let pins: Vec<&str> = pins.iter().copied().collect();
                t += &format!("\n  {c}  {}{}", pins.join(" "), if *n > pins.len() { format!("  ({n} in all)") } else { String::new() });
            }
            if cells.len() > 5 {
                t += &format!("\n  and {} more", cells.len() - 5);
            }
        }
        Some(t + "\nClick elsewhere or Esc to clear")
    }

    /// Hover lines for the conductor `shape`: layer, net and the cell it is drawn in.
    fn wire_lines(&self, shape: Option<usize>) -> Vec<String> {
        let Some(list) = &self.nets else {
            return if self.nets_job.is_some() { vec!["Finding nets…".into()] } else { vec![] };
        };
        let Some(i) = shape else { return vec![] };
        let (sc, s) = (&self.s.scene, &list.shapes[i]);
        let layer = &sc.tech.layers[sc.solids[s.solid as usize].layer];
        let n = s.net as usize;
        vec![format!("{} · net {}", layer.name, list.nets[n].label(n)), format!("drawn in {}", sc.lib.cells[s.cell as usize].name)]
    }

    fn new(s: Session) -> Doc {
        let e = s.scene.extent();
        let y = e.center().1;
        let empty = Section {
            from: [0.0; 2],
            to: [0.0; 2],
            length: 0.0,
            slabs: vec![],
        };
        let cam = cpu3d::default_camera(&s.scene, s.scene.visible_mask(false), None, 30.0, 35.0, 1.0, 1.4);
        Doc {
            labels: true,
            pins: (String::new(), vec![]),
            hover: vec![],
            hover3: (String::new(), vec![], None),
            nets: None,
            nets_job: None,
            nets_stop: Default::default(),
            nets_off: None,
            nets_key: String::new(),
            wire: None,
            net: None,
            trail: vec![],
            tree: None,
            realistic: false,
            real: None,
            real_job: None,
            real_key: (usize::MAX, String::new()),
            real_failed: false,
            palette: "pdk",
            pdk_colors: s.scene.tech.layers.iter().map(|l| (l.id.clone(), l.color.clone())).collect(),
            center: e.center(),
            scale: 1.0,
            cam,
            cut: [(e.x0, y), (e.x1, y)],
            grab: None,
            mini_grab: None,
            cut3d: false,
            substrate: true,
            show_unmapped: false,
            window: (0.0, e.w() * s.scene.dbu()),
            zmid: 0.5,
            section: empty.clone(),
            section_key: String::new(),
            section3: empty,
            section3_key: String::new(),
            picked: vec![],
            fitted: false,
            fitted3: false,
            flat: s.flat_polys(),
            held: None,
            grip: None,
            unexploded: None,
            plane: None,
            jumped: false,
            look: Look { fade: true, trench: true },
            trench: 0.35,
            mini: None,
            pane: (600.0, 400.0),
            s,
        }
    }
    fn length(&self) -> f64 {
        let [a, b] = self.cut;
        (b.0 - a.0).hypot(b.1 - a.1) * self.s.scene.dbu()
    }
    fn set_cut(&mut self, a: (f64, f64), b: (f64, f64)) {
        self.cut = [a, b];
        self.window = (0.0, self.length().max(1e-6));
    }
    fn reset_view(&mut self) {
        let z = self.cam.z_scale;
        let e = self.s.scene.extent();
        self.fitted = false;
        self.fitted3 = false;
        self.cam = cpu3d::default_camera(&self.s.scene, self.s.scene.visible_mask(false), None, 30.0, 35.0, z, 1.4);
        let y = e.center().1;
        self.set_cut((e.x0, y), (e.x1, y));
    }
    /// Area shown in the top view, limited to the layout.
    fn reach(&self) -> Rect {
        let (hw, hh) = (360.0 / self.scale, 240.0 / self.scale);
        let (x, y) = self.center;
        Rect::new(x - hw, y - hh, x + hw, y + hh).intersect(&self.s.scene.extent())
    }
    /// Centres the top view and the 3D view on a point (dbu).
    fn go_to(&mut self, x: f64, y: f64) {
        (self.plane, self.jumped) = (None, true);
        self.center = (x, y);
        let k = self.s.scene.dbu();
        (self.cam.target.x, self.cam.target.y) = (x * k, y * k);
    }
    /// Everything that changes a section apart from its position.
    fn style_key(&self) -> String {
        let sc = &self.s.scene;
        let z: f64 = sc.solids.iter().enumerate().map(|(i, s)| (s.z1 * 1.7 + s.z0) * (i + 1) as f64).sum();
        format!("{} {:x} {z}", sc.top, sc.visible_mask(false))
    }
}

impl App {
    /// Opens one of the built-in [`EXAMPLES`].
    fn load_example(&mut self, i: usize, ctx: &egui::Context) {
        let (title, _, _, name, data) = EXAMPLES[i];
        self.status = format!("Opening the example {title} ...");
        self.run(ctx, move || Done::Opened(Box::new(litho_core::gds::Library::parse(data).and_then(|lib| Session::from_library(name.into(), lib, &OpenOpts::default())))));
    }
    fn load(&mut self, path: PathBuf, o: OpenOpts, ctx: &egui::Context) {
        self.status = format!("Opening {} ...", path.display());
        self.run(ctx, move || Done::Opened(Box::new(Session::open(path, &o))));
    }
    /// Opens a layout, with the layer map or stack that was dropped before it.
    fn open(&mut self, path: PathBuf, ctx: &egui::Context) {
        let o = self.waiting.take().unwrap_or_default();
        self.load(path, o, ctx);
    }
    /// Reads the open layout with another layer map or stack. Added layers stay.
    fn reread(&mut self, mut o: OpenOpts, ctx: &egui::Context) {
        let Some(d) = &self.doc else { return };
        let (path, lib) = (d.s.path.clone(), (*d.s.lib).clone());
        let added: Vec<_> = d.s.scene.tech.layers.iter().filter(|l| l.formula.is_some()).cloned().collect();
        o.cell = Some(lib.cells[d.s.top].name.clone());
        self.status = "Reading the layers ...".into();
        self.run(ctx, move || {
            Done::Opened(Box::new(Session::from_library(path, lib, &o).and_then(|mut s| {
                s.keep_added(added)?;
                Ok(s)
            })))
        });
    }
    /// Runs slow work in the background and wakes the interface when it finishes.
    fn run(&mut self, ctx: &egui::Context, f: impl FnOnce() -> Done + Send + 'static) {
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let r = f();
            let _ = tx.send(r);
            ctx.request_repaint();
        });
        self.job = Some(rx);
    }
    fn poll(&mut self) {
        let Some(rx) = &self.job else { return };
        let done = match rx.try_recv() {
            Ok(d) => d,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(_) => Done::Message(Err(anyhow::anyhow!("the background task stopped unexpectedly"))),
        };
        self.job = None;
        match done {
            Done::Opened(r) => match *r {
                Ok(s) => {
                    self.status = s.notes.join("; ");
                    self.gpu.reset(&s.scene);
                    self.p2.invalidate();
                    self.p3.invalidate();
                    let mut d = Doc::new(s);
                    d.s.scene.tech.translucent |= std::mem::take(&mut self.translucent);
                    if let Some(r) = self.start.take() {
                        let k = d.s.scene.dbu();
                        let q = Rect::new(r[0], r[1], r[2], r[3]).scale(1.0 / k);
                        let y = q.center().1;
                        d.center = q.center();
                        d.scale = 420.0 / q.w().max(q.h());
                        d.fitted = true;
                        d.fitted3 = true;
                        d.set_cut((q.x0, y), (q.x1, y));
                        d.cut3d = true;
                        d.cam = Camera::fit(&q.scale(k), (-0.5, 3.0), 20.0, 30.0, 1.0, 1.4);
                    }
                    // Without a matching process, the first step is to say what the layers are.
                    // Show what was made of an unknown file, or of a layer map, before it is used.
                    let check = matches!(d.s.origin, Origin::Shapes | Origin::Unknown | Origin::Names);
                    self.map = check.then(|| Mapper::new(&d.s));
                    self.doc = Some(d);
                }
                Err(e) => self.error = Some(format!("{e:#}")),
            },
            Done::Message(Ok(m)) => self.status = m,
            Done::Message(Err(e)) => self.error = Some(format!("{e:#}")),
        }
    }

    fn export(&mut self, ext: &'static str, ctx: &egui::Context) {
        let Some(d) = &self.doc else { return };
        let sc = &d.s.scene;
        let name = format!("{}.{ext}", sc.lib.cells[sc.top].name);
        let Some(path) = rfd::FileDialog::new().set_file_name(name).add_filter(ext, &[ext]).save_file() else {
            return;
        };
        // The scene shares the parsed file, so this copy is cheap compared with the export.
        let (sc, cam, substrate) = (sc.clone(), d.cam, d.substrate);
        self.status = format!("Writing {} ...", path.display());
        self.run(ctx, move || {
            let go = || -> anyhow::Result<String> {
                let mask = sc.visible_mask(false);
                match ext {
                    "html" => {
                        let b = html::build(&sc, &sc.lib.cells[sc.top].name, cam.z_scale)?;
                        std::fs::write(&path, b)?;
                    }
                    _ => {
                        let o = ModelOpts {
                            mask,
                            region: None,
                            z_scale: cam.z_scale,
                            substrate,
                            instancing: Instancing::Auto,
                            max_triangles: 20_000_000,
                        };
                        let i = write_model(&sc, &path, &o)?;
                        return Ok(format!("Wrote {} ({} objects, {} triangles)", path.display(), i.objects, i.triangles));
                    }
                }
                Ok(format!("Wrote {}", path.display()))
            };
            Done::Message(go())
        });
    }

    /// Realistic die shot as a PNG (in the pose shown, if the 3D pane is in that mode), a
    /// turning GIF or an interactive page.
    fn export_shot(&mut self, ext: &'static str, ctx: &egui::Context) {
        use litho_core::shot::{gif, html, render_rot, Lut, Shot, ShotOpts};
        let Some(d) = &self.doc else { return };
        let sc = &d.s.scene;
        let name = format!("{}_die.{ext}", sc.lib.cells[sc.top].name);
        let Some(path) = rfd::FileDialog::new().set_file_name(name).add_filter(ext, &[ext]).save_file() else {
            return;
        };
        let sc = sc.clone();
        let pose = d.real.as_ref().map(|r| (r.shot.clone(), r.lut.clone(), r.rot(), r.zoom, r.vivid));
        self.status = format!("Writing {} ...", path.display());
        self.run(ctx, move || {
            let go = || -> anyhow::Result<String> {
                let (shot, lut) = match &pose {
                    Some((s, l, ..)) => (s.clone(), l.clone()),
                    None => {
                        let s = Shot::build(&sc, 2048);
                        let l = Lut::new(&s);
                        (s.into(), l.into())
                    }
                };
                let mut o = ShotOpts { aa: 3, ..Default::default() };
                if let Some((.., zoom, vivid)) = pose {
                    (o.zoom, o.vivid) = (zoom, vivid);
                }
                let bytes = match ext {
                    "png" => {
                        o.width = 2400;
                        o.height = 1800;
                        let rot = pose.as_ref().map_or_else(|| litho_core::shot::rotation(&o), |p| p.2);
                        render_rot(&shot, &lut, &o, rot).png()?
                    }
                    "gif" => {
                        (o.width, o.height, o.aa, o.spin, o.tilt) = (560, 560, 2, 0.0, -12.0);
                        gif(&shot, &o, 48, 4.0)?
                    }
                    _ => html(&shot, &sc, &o)?.into_bytes(),
                };
                std::fs::write(&path, bytes)?;
                Ok(format!("Wrote {}", path.display()))
            };
            Done::Message(go())
        });
    }

    fn export_image(&mut self, what: Layout, ctx: &egui::Context) {
        let Some(d) = &self.doc else { return };
        let name = match what {
            Layout::Top => "top.png",
            Layout::Cut => "section.png",
            _ => "view3d.png",
        };
        let mut dlg = rfd::FileDialog::new().set_file_name(name).add_filter("PNG image", &["png"]);
        if what == Layout::Cut {
            dlg = dlg.add_filter("SVG drawing", &["svg"]);
        }
        let Some(path) = dlg.save_file() else { return };
        let sc = d.s.scene.clone();
        let (cam, cut, window, substrate, cut3d, center, scale, pins) = (d.cam, d.cut, d.window, d.substrate, d.cut3d, d.center, d.scale, d.labels);
        self.status = format!("Writing {} ...", path.display());
        self.run(ctx, move || {
            let go = || -> anyhow::Result<String> {
                let (w, h) = (2400usize, 1600usize);
                match what {
                    Layout::Top => {
                        // Same window as on screen, at print resolution.
                        let (hw, hh) = (360.0 / scale, 240.0 / scale);
                        let region = Rect::new(center.0 - hw, center.1 - hh, center.0 + hw, center.1 + hh);
                        let o = Opts2d {
                            width: w,
                            height: h,
                            region: Some(region),
                            background: BG,
                            mask: sc.visible_mask(true),
                            min_px: 2.0,
                            decorations: true,
                            pins,
                        };
                        std::fs::write(&path, cpu2d::render(&sc, &o).png()?)?;
                    }
                    Layout::Cut => {
                        let mask = sc.visible_mask(false);
                        let (a, b) = sub_line(cut, window, sc.dbu());
                        let s = section::cut(&sc, a, b, mask, None);
                        let o = SectionOpts {
                            width: 1800,
                            height: 800,
                            background: [250, 250, 248],
                            z_scale: None,
                            decorations: true,
                            z: sc.z_range(mask),
                        };
                        if path.extension().is_some_and(|e| e == "svg") {
                            std::fs::write(&path, section::render_svg(&sc, &s, &o))?;
                        } else {
                            std::fs::write(&path, section::render(&sc, &s, &o).png()?)?;
                        }
                    }
                    _ => {
                        let o = Opts3d {
                            width: w,
                            height: h,
                            camera: cam,
                            background: BG,
                            mask: sc.visible_mask(false),
                            min_px: 2.0,
                            aa: 2,
                            translucent: sc.tech.translucent,
                            substrate,
                            region: None,
                            cut: cut3d.then_some(cut),
                        };
                        std::fs::write(&path, cpu3d::render(&sc, &o).png()?)?;
                    }
                }
                Ok(format!("Wrote {}", path.display()))
            };
            Done::Message(go())
        });
    }

    fn menu(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let has = self.doc.is_some();
        ui.horizontal_wrapped(|ui| {
            if ui.button("Open…").clicked() {
                if let Some(p) = rfd::FileDialog::new().add_filter("GDSII layout", &["gds", "gds2", "gdsii", "gz"]).pick_file() {
                    self.open(p, &ctx);
                }
            }
            ui.menu_button("Examples", |ui| {
                for (i, (title, what, ..)) in EXAMPLES.iter().enumerate() {
                    if ui.button(*title).on_hover_text(*what).clicked() {
                        ui.close();
                        self.load_example(i, &ctx);
                    }
                }
            });
            ui.add_enabled_ui(has, |ui| {
                ui.menu_button("Export", |ui| {
                    for (t, e) in [("Interactive HTML…", "html"), ("GLB model (Blender)…", "glb"), ("OBJ model…", "obj"), ("STL model…", "stl")] {
                        if ui.button(t).clicked() {
                            ui.close();
                            self.export(e, &ctx);
                        }
                    }
                    ui.separator();
                    for (t, e) in [("Die shot image…", "png"), ("Die shot turning GIF…", "gif"), ("Die shot interactive HTML…", "html")] {
                        if ui.button(t).clicked() {
                            ui.close();
                            self.export_shot(e, &ctx);
                        }
                    }
                    ui.separator();
                    for (t, w) in [("Top view image…", Layout::Top), ("Section image…", Layout::Cut), ("3D image…", Layout::Three)] {
                        if ui.button(t).clicked() {
                            ui.close();
                            self.export_image(w, &ctx);
                        }
                    }
                });
                ui.menu_button("Process", |ui| self.process_menu(ui, &ctx));
                ui.menu_button("Colours", |ui| self.palette_menu(ui));
                self.cell_menu(ui);
            });
            ui.separator();
            for (l, t) in [(Layout::All, "All views"), (Layout::Top, "Top"), (Layout::Cut, "Section"), (Layout::Three, "3D")] {
                ui.selectable_value(&mut self.layout, l, t);
            }
            if let Some(d) = &mut self.doc {
                ui.separator();
                if ui.button("Fit").on_hover_text("Show the whole cell (F)").clicked() {
                    d.reset_view();
                }
                let (c, r) = (d.center, d.reach());
                if ui.button("Cut X").on_hover_text("Cut horizontally through the centre of the top view").clicked() {
                    d.set_cut((r.x0, c.1), (r.x1, c.1));
                }
                if ui.button("Cut Y").on_hover_text("Cut vertically through the centre of the top view").clicked() {
                    d.set_cut((c.0, r.y0), (c.0, r.y1));
                }
                ui.checkbox(&mut d.cut3d, "Cut 3D").on_hover_text("Open the 3D view along the section line (X)");
                ui.checkbox(&mut d.labels, "Labels").on_hover_text("Show the pins and text of the cell being viewed (L)");
                ui.checkbox(&mut d.s.scene.tech.translucent, "Translucent")
                    .on_hover_text("See through the layers (T). Set the opacity of each one in the layer panel.");
                ui.menu_button("3D options", |ui| {
                    ui.checkbox(&mut d.look.fade, "Fade layers near the camera").on_hover_text("They become translucent, so that you can zoom in past them");
                    ui.checkbox(&mut d.substrate, "Silicon substrate");
                    ui.add_enabled_ui(d.substrate, |ui| {
                        ui.checkbox(&mut d.s.scene.tech.die_to_scale, "Die to scale")
                            .on_hover_text("Draw the silicon as thick as the die. Off, it is a thin slab under the wells.");
                        ui.add_enabled_ui(d.s.scene.tech.die_to_scale, |ui| {
                            ui.horizontal(|ui| {
                                let dv = egui::DragValue::new(&mut d.s.scene.tech.die_thickness).range(0.1..=2000.0).speed(1.0).max_decimals(1).suffix(" µm");
                                ui.add(dv).on_hover_text("Silicon from the surface to the back of the die. Below the wells it is drawn true to size, whatever the Z exaggeration.");
                                ui.label("Die thickness");
                            });
                        });
                    });
                });
                ui.add(egui::Slider::new(&mut d.cam.z_scale, 1.0..=50.0).logarithmic(true).text("Z").custom_formatter(|v, _| format!("×{v:.1}")));
            }
        });
    }

    /// Colour palettes for the main layers. "PDK default" restores the stack's own colours.
    fn palette_menu(&mut self, ui: &mut egui::Ui) {
        let Some(d) = &mut self.doc else { return };
        for (slug, title) in litho_core::palette::PALETTES {
            if ui.selectable_label(d.palette == slug, title).clicked() {
                let t = &mut d.s.scene.tech;
                for l in &mut t.layers {
                    l.color = d.pdk_colors.entry(l.id.clone()).or_insert_with(|| l.color.clone()).clone();
                }
                if let Err(e) = litho_core::palette::apply(t, slug) {
                    self.error = Some(format!("{e:#}"));
                }
                d.palette = slug;
                ui.close();
            }
        }
        ui.separator();
        ui.label(egui::RichText::new("Okabe-Ito and Tol muted stay distinct for\ncolour-blind readers. Colours set in the\nlayer panel are replaced.").small().weak());
    }

    fn process_menu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Some(d) = &self.doc else { return };
        let mut load = None;
        for n in ["sky130", "gf180mcu", "ihp-sg13g2"] {
            if ui.selectable_label(d.s.scene.tech.name == n, n).clicked() {
                load = Some(OpenOpts { tech: Some(n.into()), ..Default::default() });
            }
        }
        ui.separator();
        if ui.button("Load stack…").clicked() {
            if let Some(p) = rfd::FileDialog::new().add_filter("Process stack", &["json"]).pick_file() {
                load = Some(OpenOpts {
                    tech: Some(p.display().to_string()),
                    ..Default::default()
                });
            }
        }
        if ui.button("Load layer map (Virtuoso, .lyp)…").on_hover_text("Rows of: layer name, purpose, stream number, datatype").clicked() {
            let dlg = rfd::FileDialog::new().add_filter("All files", &["*"]).add_filter("Layer map", &["layermap", "map", "tf", "lyp", "txt"]);
            if let Some(p) = dlg.pick_file() {
                load = Some(OpenOpts { layermap: Some(p), ..Default::default() });
            }
        }
        if ui.button("Layer mapper…").on_hover_text("Which GDS layer is what, and layers of your own").clicked() {
            ui.close();
            self.map = Some(Mapper::new(&d.s));
        }
        if ui.button("Save stack…").clicked() {
            ui.close();
            if let Some(p) = rfd::FileDialog::new().set_file_name("stack.json").add_filter("Process stack", &["json"]).save_file() {
                let t = d.s.scene.tech.portable();
                match serde_json::to_string_pretty(&t).map_err(anyhow::Error::from).and_then(|s| Ok(std::fs::write(&p, s)?)) {
                    Ok(()) => self.status = format!("Wrote {}", p.display()),
                    Err(e) => self.error = Some(format!("{e:#}")),
                }
            }
        }
        if let Some(o) = load {
            ui.close();
            self.reread(o, ctx);
        }
    }

    fn cell_menu(&mut self, ui: &mut egui::Ui) {
        let Some(d) = &mut self.doc else { return };
        let tree = d.tree.get_or_insert_with(|| cells::CellTree::new(&d.s.lib));
        if let Some((name, above)) = tree.menu(ui, &d.s.lib, d.s.top, &d.trail) {
            egui::Popup::close_all(ui.ctx());
            // Up leads back through the hierarchy.
            d.trail = above;
            self.open_cell(&name);
        }
    }

    /// Makes `name` the viewed cell.
    fn open_cell(&mut self, name: &str) {
        let Some(d) = &mut self.doc else { return };
        if d.s.set_cell(name).is_ok() {
            d.flat = d.s.flat_polys();
            d.hover.clear();
            d.hover3 = (String::new(), vec![], None);
            d.picked.clear();
            d.reset_view();
            self.refresh();
        }
    }

    /// Opens the block under the pointer, remembering where it came from.
    fn open_block(&mut self, name: String) {
        let Some(d) = &mut self.doc else { return };
        let here = d.s.lib.cells[d.s.top].name.clone();
        if here != name {
            d.trail.push(here);
            self.open_cell(&name);
        }
    }

    /// Back to the cell the viewed one was opened from.
    fn go_up(&mut self) {
        if let Some(n) = self.doc.as_mut().and_then(|d| d.trail.pop()) {
            self.open_cell(&n);
        }
    }

    /// Drops everything that was computed from the previous scene.
    fn refresh(&mut self) {
        let Some(d) = &mut self.doc else { return };
        self.gpu.reset(&d.s.scene);
        self.p2.invalidate();
        self.p3.invalidate();
        d.section_key.clear();
        d.section3_key.clear();
        d.plane = None;
        d.mini = None;
    }

    /// Overview of the whole cell with the areas shown in the other views.
    fn minimap(&mut self, ui: &mut egui::Ui) {
        let Some(d) = &mut self.doc else { return };
        let e = d.s.scene.extent();
        let room = Vec2::new(ui.available_width(), 210.0);
        let k = (room.x as f64 / e.w().max(1.0)).min(room.y as f64 / e.h().max(1.0));
        let size = Vec2::new((e.w() * k) as f32, (e.h() * k) as f32).max(Vec2::splat(12.0));
        let (area, resp) = ui.allocate_exact_size(Vec2::new(room.x, size.y), Sense::click_and_drag());
        let rect = egui::Rect::from_center_size(area.center(), size);
        let ppp = ui.ctx().pixels_per_point();
        let (w, h) = (((size.x * ppp) as usize).max(16), ((size.y * ppp) as usize).max(16));
        let mask = d.s.scene.visible_mask(true);
        let colors: Vec<&str> = d.s.scene.tech.layers.iter().map(|l| l.color.as_str()).collect();
        let key = format!("{w} {h} {mask:x} {} {}", d.s.top, colors.concat());
        if d.mini.as_ref().is_none_or(|m| m.0 != key) {
            let o = Opts2d {
                width: w,
                height: h,
                region: Some(e),
                background: [12, 14, 18],
                mask,
                min_px: 2.0,
                decorations: false,
                pins: false,
            };
            let img = cpu2d::render(&d.s.scene, &o);
            let img = egui::ColorImage::from_rgb([w, h], img.px.as_flattened());
            d.mini = Some((key, ui.ctx().load_texture("minimap", img, egui::TextureOptions::LINEAR)));
        }
        let paint = ui.painter_at(area);
        paint.image(d.mini.as_ref().unwrap().1.id(), rect, egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        let at = |x: f64, y: f64| Pos2::new(rect.left() + ((x - e.x0) * k) as f32, rect.bottom() - ((y - e.y0) * k) as f32);
        // The cut line can be moved here too: drag it or its ends, or Shift-drag a new one.
        // Anything else moves the views to the pointer.
        let world = |p: Pos2| (e.x0 + (p.x - rect.left()) as f64 / k, e.y0 + (rect.bottom() - p.y) as f64 / k);
        let shift = ui.input(|i| i.modifiers.shift);
        let (ca, cb) = (at(d.cut[0].0, d.cut[0].1), at(d.cut[1].0, d.cut[1].1));
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(p) = ui.input(|i| i.pointer.press_origin()) {
                d.mini_grab = match grab_at(p, ca, cb) {
                    Grab::New if !shift => None,
                    Grab::New => {
                        let w = world(p);
                        d.set_cut(w, w);
                        Some(Grab::New)
                    }
                    g => Some(g),
                };
            }
        }
        match (d.mini_grab, resp.interact_pointer_pos()) {
            (Some(g), Some(p)) if resp.dragged() => {
                let v = resp.drag_delta();
                let snap = !ui.input(|i| i.modifiers.command);
                drag_cut(d, g, world(rect.clamp(p)), (v.x as f64 / k, -v.y as f64 / k), snap);
            }
            (None, Some(p)) if resp.clicked() || resp.dragged() => {
                let w = world(rect.clamp(p));
                d.go_to(w.0, w.1);
            }
            _ => {}
        }
        if resp.drag_stopped() {
            d.mini_grab = None;
        }
        if let (Some(p), None) = (resp.hover_pos(), d.mini_grab) {
            ui.ctx().set_cursor_icon(match grab_at(p, ca, cb) {
                Grab::Whole => egui::CursorIcon::Grab,
                Grab::Start | Grab::End => egui::CursorIcon::Move,
                Grab::New => egui::CursorIcon::Crosshair,
            });
        }
        let [a, b] = d.cut;
        paint.line_segment([at(a.0, a.1), at(b.0, b.1)], Stroke::new(1.0, CUT));
        // Area seen by the 3D camera on the silicon surface.
        let (r, u, f) = d.cam.basis();
        let (eye, t, dbu) = (d.cam.eye(), (d.cam.fov_y.to_radians() * 0.5).tan(), d.s.scene.dbu());
        let corner = |x: f64, y: f64| {
            let v = f + r * (x * t * 1.4) + u * (y * t);
            let far = d.cam.distance * 4.0;
            let s = if v.z < -1e-6 { (-eye.z / v.z).min(far) } else { far };
            let p = eye + v * s;
            at(p.x / dbu, p.y / dbu)
        };
        if self.layout != Layout::Top {
            let mut q: Vec<Pos2> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| corner(x, y)).to_vec();
            q.push(q[0]);
            paint.add(egui::Shape::line(q, Stroke::new(1.5, VIEW3)));
            paint.circle_filled(at(d.cam.target.x / dbu, d.cam.target.y / dbu), 3.0, VIEW3);
        }
        if self.layout != Layout::Three {
            let (hw, hh) = (d.pane.0 / d.scale / 2.0, d.pane.1 / d.scale / 2.0);
            let (x, y) = d.center;
            let r = egui::Rect::from_two_pos(at(x - hw, y - hh), at(x + hw, y + hh));
            // Keep the marker visible when the view covers less than a few pixels.
            let r = egui::Rect::from_center_size(r.center(), r.size().max(Vec2::splat(6.0)));
            paint.rect_stroke(r, 0.0, Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Outside);
        }
        ui.horizontal(|ui| {
            for (c, t) in [(Color32::WHITE, "Top view"), (VIEW3, "3D view"), (CUT, "Section")] {
                let (r, _) = ui.allocate_exact_size(Vec2::new(10.0, 10.0), Sense::hover());
                ui.painter().rect_filled(r.shrink2(Vec2::new(0.0, 3.5)), 0.0, c);
                ui.label(egui::RichText::new(t).small());
            }
        });
    }

    /// The layer mapper, while it is open.
    fn map_window(&mut self, ctx: &egui::Context) {
        let (Some(m), Some(d)) = (&mut self.map, &mut self.doc) else {
            return;
        };
        match m.show(self.applying.is_some(), ctx) {
            Ask::Nothing => {}
            Ask::Close => (self.map, self.applying) = (None, None),
            Ask::LoadMap => self.ask_map(ctx),
            Ask::Apply(t) => match d.s.with_tech(*t) {
                Ok(work) => {
                    let (tx, rx) = channel();
                    let ctx = ctx.clone();
                    std::thread::spawn(move || {
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
                        let _ = tx.send(r.unwrap_or_else(|_| Err(anyhow::anyhow!("the layers could not be applied"))));
                        ctx.request_repaint();
                    });
                    self.applying = Some(rx);
                }
                Err(e) => self.error = Some(format!("{e:#}")),
            },
        }
    }
    /// Takes over the layers once the main views are ready for them.
    fn poll_applied(&mut self) {
        let Some(rx) = &self.applying else { return };
        let r = match rx.try_recv() {
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(_) => Err(anyhow::anyhow!("the layers could not be applied")),
            Ok(r) => r,
        };
        self.applying = None;
        let Some(d) = &mut self.doc else { return };
        match r {
                // Another file or cell was opened, or the window closed, in the meantime.
                Ok(s) if self.map.is_none() || s.top != d.s.top || !std::sync::Arc::ptr_eq(&s.lib, &d.s.lib) => {}
                Ok(s) => {
                    d.s = s;
                    for l in &d.s.scene.tech.layers {
                        if d.palette == "pdk" || l.formula.is_some() {
                            d.pdk_colors.insert(l.id.clone(), l.color.clone());
                        }
                    }
                    self.map = None;
                    let mut n = vec![format!("{:.0}% of the shapes are in the stack", d.s.recognised * 100.0)];
                    n.extend(d.s.notes.iter().cloned());
                    self.status = n.join("; ");
                    self.refresh();
                }
                Err(e) => self.error = Some(format!("{e:#}")),
        }
    }
    fn ask_map(&mut self, ctx: &egui::Context) {
        let dlg = rfd::FileDialog::new().add_filter("All files", &["*"]).add_filter("Layer map", &["layermap", "map", "tf", "lyp", "txt"]);
        if let Some(p) = dlg.pick_file() {
            self.reread(OpenOpts { layermap: Some(p), ..Default::default() }, ctx);
        }
    }

    fn layers(&mut self, ui: &mut egui::Ui) {
        let Some(d) = &mut self.doc else { return };
        ui.horizontal(|ui| {
            let title = format!("Layers ({})", d.s.scene.tech.name);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("None").clicked() {
                    d.s.scene.tech.layers.iter_mut().for_each(|l| l.visible = false);
                }
                if ui.small_button("All").clicked() {
                    d.s.scene.tech.layers.iter_mut().filter(|l| !l.kind.flat()).for_each(|l| l.visible = true);
                }
                ui.menu_button("Walls", |ui| {
                    if ui
                        .button("Typical angles")
                        .on_hover_text("Metals 5°, poly 2°, MiM 3° narrower at the top; contacts and vias 3° wider at the top. Silicon stays vertical.")
                        .clicked()
                    {
                        d.s.scene.tech.typical_sidewalls();
                        d.s.scene.restack();
                        ui.close();
                    }
                    if ui.button("All vertical").clicked() {
                        d.s.scene.tech.vertical_sidewalls();
                        d.s.scene.restack();
                        ui.close();
                    }
                    ui.label(egui::RichText::new("Set single layers with the … button\nat the end of their row.").small().weak());
                })
                .response
                .on_hover_text("Sidewall angles of all layers");
                if ui.small_button("+ Layer").on_hover_text("Add a layer computed from others").clicked() {
                    let mut m = Mapper::new(&d.s);
                    m.add();
                    self.map = Some(m);
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| ui.add(egui::Label::new(egui::RichText::new(&title).strong()).truncate()).on_hover_text(&title));
            });
        });
        ui.separator();
        let used = d.s.scene.top_cell().mask;
        let mut present = vec![false; d.s.scene.tech.layers.len()];
        for (i, s) in d.s.scene.solids.iter().enumerate() {
            present[s.layer] |= used >> i & 1 == 1 || d.s.scene.tech.layers[s.layer].formula.is_some();
        }
        let ids: Vec<(String, String)> = d.s.scene.tech.layers.iter().filter(|l| l.kind != Kind::Marker && !l.kind.derived()).map(|l| (l.id.clone(), l.name.clone())).collect();
        let mut assign: Option<(String, String)> = None;
        let mut restack = None;
        let mut solo = None;
        let mut edit: Option<String> = None;
        let used_col = used_colors(&d.s.scene.tech);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let n = d.s.scene.tech.layers.len();
            let show = d.show_unmapped;
            // Bodies from top to bottom, then the masks they were computed from.
            let order: Vec<usize> = (0..n)
                .rev()
                .filter(|&i| !d.s.scene.tech.layers[i].kind.flat())
                .chain((0..n).rev().filter(|&i| {
                    let l = &d.s.scene.tech.layers[i];
                    l.kind == Kind::Marker && l.formula.is_some()
                }))
                .chain((0..n).rev().filter(|&i| matches!(d.s.scene.tech.layers[i].kind, Kind::Active | Kind::Implant)))
                .collect();
            let mut section = "";
            let glass = d.s.scene.tech.translucent;
            if glass {
                ui.weak("Opacity in the 3D view");
            }
            for i in order {
                let l = &mut d.s.scene.tech.layers[i];
                if !present[i] {
                    continue;
                }
                let s = match l.kind {
                    Kind::Poly | Kind::GateOxide => "Gates",
                    Kind::Diffusion | Kind::Channel => "Device regions",
                    Kind::Well | Kind::DeepWell => "Wells",
                    Kind::Active | Kind::Implant => "Masks (top view only)",
                    Kind::Marker => "Added (top view only)",
                    // An added layer stays with its neighbours.
                    Kind::Custom if !section.is_empty() => section,
                    _ => "Interconnect",
                };
                if s != section {
                    section = s;
                    ui.add_space(4.0);
                    if matches!(l.kind, Kind::Active | Kind::Implant) {
                        let t = if self.masks_open { "–" } else { "+" };
                        if ui.selectable_label(false, egui::RichText::new(format!("{t} {s}")).weak()).clicked() {
                            self.masks_open = !self.masks_open;
                        }
                    } else {
                        ui.weak(s);
                    }
                    if s == "Wells" {
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut d.look.trench, "");
                            let (r, _) = ui.allocate_exact_size(Vec2::new(22.0, 18.0), Sense::hover());
                            ui.painter().rect_filled(r, 4.0, rgb(STI));
                            ui.label("Trench isolation").on_hover_text("Oxide that fills the trenches around active silicon");
                            if glass {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| percent(ui, &mut d.trench));
                            }
                        });
                    }
                }
                if matches!(l.kind, Kind::Active | Kind::Implant) && !self.masks_open {
                    continue;
                }
                ui.horizontal(|ui| {
                    ui.checkbox(&mut l.visible, "");
                    let mut c = litho_core::tech::parse_color(&l.color).unwrap_or([128; 3]);
                    if swatch(ui, i, &mut c, &used_col) {
                        l.color = litho_core::palette::hex(c);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if !l.kind.flat() && sidewall_menu(ui, l) {
                            restack = Some(i);
                        }
                        if l.formula.is_some() && ui.small_button("Edit").on_hover_text("Formula, position, colour").clicked() {
                            edit = Some(l.id.clone());
                        }
                        if glass && !l.kind.flat() {
                            percent(ui, l.glass.get_or_insert(l.kind.glass()));
                        } else if !matches!(l.kind, Kind::Implant | Kind::Marker) {
                            let dv = egui::DragValue::new(&mut l.thickness).range(0.001..=100.0).speed(0.005).max_decimals(4).suffix(" µm");
                            let tip = match l.kind {
                                Kind::Active => "Depth of the trench isolation around active silicon",
                                Kind::Diffusion => "Junction depth, shared by all doped regions",
                                Kind::Channel => "Depth of the inversion layer, shared by all channels",
                                Kind::Well | Kind::DeepWell => "Depth below the silicon surface",
                                _ => "Thickness. Heights of all layers above follow automatically.",
                            };
                            if ui.add_sized([74.0, 18.0], dv).on_hover_text(tip).changed() {
                                restack = Some(i);
                            }
                        }
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            let t = egui::Label::new(&l.name).truncate().sense(Sense::click());
                            let from = if let Some(f) = &l.formula {
                                f.to_string()
                            } else if l.kind.derived() || l.gds.is_empty() {
                                "computed from the masks".into()
                            } else {
                                format!("GDS {}", l.gds.join(", "))
                            };
                            let tip = format!("{} ({from}). Double-click to show only this layer.", l.id);
                            if ui.add(t).on_hover_text(tip).double_clicked() {
                                solo = Some(i);
                            }
                        });
                    });
                });
            }
            let k = d.s.scene.tech.layers.iter().enumerate().filter(|(i, l)| present[*i] && l.kind == Kind::Marker && l.formula.is_none()).count();
            if k > 0 {
                ui.separator();
                ui.checkbox(&mut d.show_unmapped, format!("{k} layers outside the stack"))
                    .on_hover_text("Drawn in the top view only. Assign one to a generic layer to place it in the stack.");
                for i in (0..n).filter(|_| show) {
                    let l = &mut d.s.scene.tech.layers[i];
                    if !present[i] || l.kind != Kind::Marker || l.formula.is_some() {
                        continue;
                    }
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut l.visible, &l.name);
                        ui.menu_button("Assign", |ui| {
                            egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                                for (id, name) in &ids {
                                    if ui.button(name).clicked() {
                                        assign = Some((l.gds[0].clone(), id.clone()));
                                        ui.close();
                                    }
                                }
                            });
                        });
                    });
                }
            }
        });
        if let Some(id) = edit {
            let mut m = Mapper::new(&d.s);
            m.edit(&id);
            self.map = Some(m);
        }
        if let Some(i) = solo {
            for (j, l) in d.s.scene.tech.layers.iter_mut().enumerate() {
                l.visible = i == j;
            }
        }
        if let Some(i) = restack {
            d.s.scene.tech.share_depth(i);
            d.s.scene.restack();
        }
        if let Some((gds, id)) = assign {
            let mut t = d.s.scene.tech.clone();
            match t.add_mapping(&id, &gds).and_then(|_| d.s.set_tech(t)) {
                Ok(()) => self.refresh(),
                Err(e) => self.error = Some(format!("{e:#}")),
            }
        }
    }

    fn top_view(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let (Some(d), Some(rs)) = (&mut self.doc, frame.wgpu_render_state()) else {
            return;
        };
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        if rect.width() < 8.0 || rect.height() < 8.0 {
            return;
        }
        let ppp = ui.ctx().pixels_per_point() as f64;
        let dbu = d.s.scene.dbu();
        d.pane = (rect.width() as f64, rect.height() as f64);
        if !d.fitted {
            let e = d.s.scene.extent();
            d.center = e.center();
            d.scale = (rect.width() as f64 / e.w().max(1.0)).min(rect.height() as f64 / e.h().max(1.0)) * 0.92;
            d.fitted = true;
        }
        let mid = rect.center();
        let to_world = |p: Pos2, c: (f64, f64), s: f64| (c.0 + (p.x - mid.x) as f64 / s, c.1 - (p.y - mid.y) as f64 / s);
        // Zoom keeps the point under the cursor fixed.
        if let Some(p) = resp.hover_pos() {
            let z = ui.input(|i| i.smooth_scroll_delta().y as f64 * 0.004 + (i.zoom_delta() as f64).ln());
            if z != 0.0 {
                let w = to_world(p, d.center, d.scale);
                let e = d.s.scene.extent();
                let least = (rect.width() as f64 / e.w().max(1.0)).min(rect.height() as f64 / e.h().max(1.0)) * 0.2;
                d.scale = (d.scale * z.exp()).min(100.0).max(least.min(d.scale));
                let v = to_world(p, d.center, d.scale);
                d.center = (d.center.0 + w.0 - v.0, d.center.1 + w.1 - v.1);
            }
        }
        let e = d.s.scene.extent();
        d.center = (d.center.0.clamp(e.x0, e.x1), d.center.1.clamp(e.y0, e.y1));
        let (center, scale) = (d.center, d.scale);
        let to_screen = |w: (f64, f64)| mid + Vec2::new(((w.0 - center.0) * scale) as f32, (-(w.1 - center.1) * scale) as f32);

        // One mode: the cut line and its ends can always be dragged, Shift-drag draws a new
        // line, any other drag pans and a click lists the shapes under the pointer.
        let shift = ui.input(|i| i.modifiers.shift);
        let (ca, cb) = (to_screen(d.cut[0]), to_screen(d.cut[1]));
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(p) = ui.input(|i| i.pointer.press_origin()) {
                d.grab = match grab_at(p, ca, cb) {
                    Grab::New if !shift => None,
                    Grab::New => {
                        let w = to_world(p, center, scale);
                        d.set_cut(w, w);
                        Some(Grab::New)
                    }
                    g => Some(g),
                };
            }
        }
        if resp.dragged() {
            let delta = resp.drag_delta();
            let snap = !ui.input(|i| i.modifiers.command);
            match (d.grab, resp.interact_pointer_pos()) {
                (Some(g), Some(p)) => drag_cut(d, g, to_world(p, center, scale), (delta.x as f64 / scale, -delta.y as f64 / scale), snap),
                _ => {
                    let c = (center.0 - delta.x as f64 / scale, center.1 + delta.y as f64 / scale);
                    d.center = (c.0.clamp(e.x0, e.x1), c.1.clamp(e.y0, e.y1));
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                }
            }
        }
        if let (Some(p), None) = (resp.hover_pos(), d.grab) {
            ui.ctx().set_cursor_icon(match grab_at(p, ca, cb) {
                Grab::Whole => egui::CursorIcon::Grab,
                Grab::Start | Grab::End => egui::CursorIcon::Move,
                Grab::New if shift => egui::CursorIcon::Crosshair,
                Grab::New => egui::CursorIcon::Default,
            });
        }
        if resp.drag_stopped() {
            d.grab = None;
        }
        d.poll_nets(ui.ctx());
        (d.hover, d.wire) = match (resp.hover_pos(), d.grab) {
            (Some(p), None) if !resp.dragged() => {
                let w = to_world(p, center, scale);
                let wire = d.nets.as_ref().and_then(|l| l.shape_at(&d.s.scene, w.0, w.1, None, d.s.scene.visible_mask(true)));
                (d.s.scene.blocks_at(w.0, w.1), wire)
            }
            _ => (vec![], None),
        };
        let mut open = None;
        if resp.double_clicked() {
            d.picked.clear();
            open = d.hover.first().map(|b| b.name.clone());
        } else if resp.clicked() && d.wire.is_some() {
            d.picked.clear();
            let w = d.wire;
            d.select_net(w);
        } else if resp.clicked() {
            d.select_net(None);
            if let Some(p) = resp.interact_pointer_pos() {
                let w = to_world(p, center, scale);
                let q = d.s.query(Rect::new(w.0, w.1, w.0, w.1), d.s.scene.visible_mask(true), 100);
                d.picked = q["polygons"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|p| format!("{} in {}", p["layer"].as_str().unwrap_or(""), p["cell"].as_str().unwrap_or("")))
                    .collect();
                d.picked.dedup();
                d.picked.insert(0, format!("At {:.3}, {:.3} µm", w.0 * dbu, w.1 * dbu));
            }
        }

        let size = ((rect.width() as f64 * ppp) as u32, (rect.height() as f64 * ppp) as u32);
        let (hw, hh) = (rect.width() as f64 / d.scale / 2.0, rect.height() as f64 / d.scale / 2.0);
        let view = View2 {
            rect: Rect::new(d.center.0 - hw, d.center.1 - hh, d.center.0 + hw, d.center.1 + hh),
            px_per_dbu: d.scale * ppp,
        };
        let sc = &d.s.scene;
        let id = self.gpu.draw2(rs, &mut self.p2, sc, &view, sc.visible_mask(true), size, BG);
        let paint = ui.painter_at(rect);
        paint.image(id, rect, egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

        let (center, scale) = (d.center, d.scale);
        let to_screen = |w: (f64, f64)| mid + Vec2::new(((w.0 - center.0) * scale) as f32, (-(w.1 - center.1) * scale) as f32);
        let (a, b) = (to_screen(d.cut[0]), to_screen(d.cut[1]));
        paint.line_segment([a, b], Stroke::new(3.5, Color32::from_black_alpha(160)));
        paint.line_segment([a, b], Stroke::new(1.5, CUT));
        for (p, t) in [(a, "A"), (b, "B")] {
            paint.circle(p, 5.0, Color32::from_rgb(30, 34, 41), Stroke::new(1.5, Color32::WHITE));
            paint.text(p + Vec2::new(0.0, -8.0), Align2::CENTER_BOTTOM, t, FontId::proportional(13.0), Color32::WHITE);
        }
        let world = Rect::new(center.0 - hw, center.1 - hh, center.0 + hw, center.1 + hh);
        draw_net(&paint, rect, d, Some(world), |w, _| Some(to_screen(w)));
        if d.labels {
            let pins = d.pins();
            let sc = &d.s.scene;
            draw_pins(&paint, rect, &pins, |p| Some(to_screen((p.at.0, p.at.1))), |l| sc.tech.rgb(l));
        }
        if let Some(p) = resp.hover_pos() {
            if let Some(b) = d.hover.first().filter(|_| d.net.is_none()) {
                let r = egui::Rect::from_two_pos(to_screen((b.rect.x0, b.rect.y0)), to_screen((b.rect.x1, b.rect.y1)));
                paint.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(110, 200, 255, 50));
                paint.rect_stroke(r, 0.0, Stroke::new(3.5, Color32::from_black_alpha(150)), egui::StrokeKind::Middle);
                paint.rect_stroke(r, 0.0, Stroke::new(2.0, BLOCK), egui::StrokeKind::Middle);
            }
            if let (Some(i), Some(list)) = (d.wire, &d.nets) {
                let ring: Vec<Pos2> = list.shapes[i].pts.iter().map(|q| to_screen((q[0], q[1]))).collect();
                paint.add(egui::Shape::closed_line(ring.clone(), Stroke::new(3.0, Color32::from_black_alpha(160))));
                paint.add(egui::Shape::closed_line(ring, Stroke::new(1.5, Color32::WHITE)));
            }
            if d.picked.is_empty() {
                block_tag(&paint, rect, p, &d.wire_lines(d.wire), &d.hover, dbu);
            }
        }
        scale_bar(&paint, rect, 14.0, scale / dbu);
        if let Some(p) = resp.hover_pos() {
            let w = to_world(p, center, scale);
            tag(&paint, rect.right_bottom() - Vec2::new(8.0, 8.0), Align2::RIGHT_BOTTOM, &format!("{:.3}, {:.3} µm", w.0 * dbu, w.1 * dbu));
        }
        if !d.picked.is_empty() {
            tag(&paint, rect.left_top() + Vec2::new(8.0, 28.0), Align2::LEFT_TOP, &format!("{}\nEsc to close", d.picked.join("\n")));
        } else if let Some(t) = d.net_info() {
            tag(&paint, rect.left_top() + Vec2::new(8.0, 28.0), Align2::LEFT_TOP, &t);
        } else if resp.hovered() && d.grab.is_none() {
            tag(
                &paint,
                rect.left_bottom() + Vec2::new(8.0, -8.0),
                Align2::LEFT_BOTTOM,
                "Drag: pan or move the cut · Shift-drag: new cut · click: net or shapes · double-click: open block",
            );
        }
        tag(&paint, rect.left_top() + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, "Top");
        if let Some(up) = d.trail.last() {
            let r = egui::Rect::from_min_size(rect.left_top() + Vec2::new(44.0, 3.0), Vec2::new(400.0, 22.0));
            let up = format!("Up to {up}");
            let mut go = false;
            ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
                go = ui.small_button(up).on_hover_text("Back to the cell this block was opened from (Backspace)").clicked();
            });
            if go {
                self.go_up();
                return;
            }
        }
        if let Some(n) = open {
            self.open_block(n);
        }
    }

    fn section_view(&mut self, ui: &mut egui::Ui) {
        let Some(d) = &mut self.doc else { return };
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        if rect.width() < 8.0 || rect.height() < 8.0 {
            return;
        }
        let paint = ui.painter_at(rect);
        let len = d.length();
        let dbu = d.s.scene.dbu();
        let w = rect.width() as f64;
        let span = d.window.1 - d.window.0;
        // The uncut line always shows the whole stack. Zooming in first removes the vertical
        // exaggeration and then magnifies both directions equally.
        let full = d.s.scene.z_range(d.s.scene.visible_mask(false));
        let full = (full.0, full.1 + (full.1 - full.0) * 0.05);
        let heights = |span: f64, mid: f64| {
            let all = full.1 - full.0;
            let h = (rect.height() as f64 * span / w).max(all * span / len.max(1e-9)).min(all);
            // Not `clamp`: rounding can put the lower bound just above the upper one.
            let m = mid.min(full.1 - h / 2.0).max(full.0 + h / 2.0);
            (m - h / 2.0, m + h / 2.0)
        };
        if resp.dragged() {
            let (a, b) = heights(span, d.zmid);
            d.zmid = (a + b) / 2.0 + resp.drag_delta().y as f64 / rect.height() as f64 * (b - a);
            let m = -resp.drag_delta().x as f64 / w * span;
            let m = m.clamp(-d.window.0.max(0.0), (len - d.window.1).max(0.0));
            d.window = (d.window.0 + m, d.window.1 + m);
        }
        if let Some(p) = resp.hover_pos() {
            let z = ui.input(|i| i.smooth_scroll_delta().y as f64 * 0.004 + (i.zoom_delta() as f64).ln());
            if z != 0.0 {
                let f = (p.x - rect.left()) as f64 / w;
                let at = d.window.0 + f * span;
                let s = (span * (-z).exp()).clamp(0.01, len.max(0.011));
                let a = (at - f * s).clamp(0.0, (len - s).max(0.0));
                // Keep the height under the cursor in place as well.
                let g = (rect.bottom() - p.y) as f64 / rect.height() as f64;
                let (z0, z1) = heights(span, d.zmid);
                let h = heights(s, 0.0);
                d.zmid = z0 + g * (z1 - z0) + (0.5 - g) * (h.1 - h.0);
                d.window = (a, a + s);
            }
        }
        if resp.double_clicked() {
            d.window = (0.0, len.max(1e-6));
        }
        let (a, b) = sub_line(d.cut, d.window, dbu);
        let mask = d.s.scene.visible_mask(false);
        let ppp = ui.ctx().pixels_per_point() as f64;
        let key = format!("{} {a:?} {b:?} {w}", d.style_key());
        if key != d.section_key && len > 0.0 {
            let px = w * ppp / ((b.0 - a.0).hypot(b.1 - a.1)).max(1e-9);
            d.section = section::cut(&d.s.scene, a, b, mask, Some(px));
            d.section_key = key;
        }
        let sc = &d.s.scene;
        let (lo, hi) = heights(d.window.1 - d.window.0, d.zmid);
        let s = &d.section;
        let y = |z: f64| rect.bottom() - ((z - lo) / (hi - lo) * rect.height() as f64) as f32;
        paint_section(&paint, rect, sc, s, (lo, hi), |l| sc.rgb3(l));
        // Height ticks
        let step = nice((hi - lo) / 5.0);
        let mut z = (lo / step).ceil() * step;
        while z < hi {
            paint.line_segment([Pos2::new(rect.left(), y(z)), Pos2::new(rect.left() + 6.0, y(z))], Stroke::new(1.0, Color32::WHITE));
            paint.text(
                Pos2::new(rect.left() + 9.0, y(z)),
                Align2::LEFT_CENTER,
                format!("{:.2}", if z.abs() < step * 0.01 { 0.0 } else { z }),
                FontId::proportional(11.0),
                Color32::from_gray(225),
            );
            z += step;
        }
        scale_bar(&paint, rect, 48.0, w / s.length.max(1e-9));
        let exag = (rect.height() as f64 / (hi - lo)) / (w / s.length.max(1e-9));
        tag(&paint, rect.left_top() + Vec2::new(44.0, 6.0), Align2::LEFT_TOP, &format!("Section A–B, vertical ×{exag:.2}"));
        if let Some(p) = resp.hover_pos() {
            let t = (p.x - rect.left()) as f64 / w * s.length;
            let z = lo + (rect.bottom() - p.y) as f64 / rect.height() as f64 * (hi - lo);
            let name = s.name_at(&sc.tech, t, z);
            tag(&paint, rect.right_top() + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP, &format!("{name}   x {:.3}  z {z:.3} µm", d.window.0 + t));
        }
    }

    fn view3(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let (Some(d), Some(rs)) = (&mut self.doc, frame.wgpu_render_state()) else {
            return;
        };
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        if rect.width() < 8.0 || rect.height() < 8.0 {
            return;
        }
        if d.realistic {
            // The GPU pane is not drawn; the die shot is pending while its maps are made.
            real_view(d, ui, rect, &resp, rs);
            self.p3.pending = d.real_job.is_some();
            return;
        }
        let dbu = d.s.scene.dbu();
        if !d.fitted3 {
            let c = d.cam;
            let aspect = (rect.width() / rect.height()) as f64;
            d.cam = cpu3d::default_camera(&d.s.scene, d.s.scene.visible_mask(false), None, c.azimuth, c.elevation, c.z_scale, aspect);
            d.fitted3 = true;
        }
        let mask = d.s.scene.visible_mask(false);
        {
            let m = Mover {
                sc: &d.s.scene,
                mask,
                size: (rect.width() as f64, rect.height() as f64),
                cut: d.plane.map(|p| (p, &d.section3)),
                look: d.look,
            };
            let at = |p: Pos2| ((p.x - rect.center().x) as f64, (p.y - rect.center().y) as f64);
            let cam = &mut d.cam;
            let shift = ui.input(|i| i.modifiers.shift);
            if resp.drag_started() {
                // Orbit around what is in the middle of the view; pan what is under the cursor.
                m.settle(cam);
                d.held = ui.input(|i| i.pointer.press_origin()).map(|p| m.anchor(cam, at(p)));
            }
            let delta = resp.drag_delta();
            if resp.dragged_by(egui::PointerButton::Primary) && !shift {
                m.orbit(cam, delta.x as f64, delta.y as f64);
            } else if resp.dragged() {
                let p = d.held.unwrap_or(cam.target);
                m.pan(cam, p, delta.x as f64, delta.y as f64);
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            }
            if let Some(p) = resp.hover_pos() {
                let z = ui.input(|i| i.smooth_scroll_delta().y as f64 * 0.004 + (i.zoom_delta() as f64).ln());
                if z != 0.0 {
                    let now = ui.input(|i| i.time);
                    // Faded layers are passed on the way, so there the aim moves on in time.
                    let same = d.grip.filter(|g| g.0.distance(p) < 2.0 && now - g.3 < 0.4 && !(d.look.fade && (g.1 - cam.eye()).length() < g.2 * 0.5));
                    let (p, to, far, _) = same.unwrap_or_else(|| {
                        let to = m.grip(cam, at(p));
                        (p, to, (to - cam.eye()).length(), now)
                    });
                    d.grip = Some((p, to, far, now));
                    m.zoom_to(cam, to, (-z).exp());
                }
            }
            if resp.dragged() {
                d.grip = None;
            }
            if resp.hovered() && !ui.ctx().egui_wants_keyboard_input() {
                // WASD or arrows move over the wafer, E and Q move closer and away.
                let dt = ui.input(|i| i.stable_dt.min(0.05)) as f64;
                let key = |k: [egui::Key; 2]| ui.input(|i| i.modifiers.is_none() && (i.key_down(k[0]) || i.key_down(k[1])));
                use egui::Key::*;
                let speed = rect.height() as f64 * 0.9 * dt;
                for (k, x, y) in [([W, ArrowUp], 0.0, speed), ([S, ArrowDown], 0.0, -speed), ([D, ArrowRight], -speed, 0.0), ([A, ArrowLeft], speed, 0.0)] {
                    if key(k) {
                        let t = cam.target;
                        m.pan(cam, t, x, y);
                        ui.ctx().request_repaint();
                    }
                }
                for (k, s) in [([E, PageUp], -1.5), ([Q, PageDown], 1.5)] {
                    if key(k) {
                        m.zoom(cam, (0.0, 0.0), (s * dt).exp());
                        ui.ctx().request_repaint();
                    }
                }
            }
            if resp.double_clicked() {
                if let Some(p) = resp.interact_pointer_pos() {
                    cam.target = m.anchor(cam, at(p));
                    m.limit(cam);
                }
            }
            m.limit(cam);
        }
        if resp.drag_stopped() {
            d.held = None;
        }
        let per_px = 2.0 * d.cam.distance * (d.cam.fov_y.to_radians() * 0.5).tan() / rect.height() as f64;

        let cut = (d.cut3d && d.length() > 0.0).then(|| {
            // Extend the line across the layout and cut away the viewer's side.
            let e = d.s.scene.extent();
            let [a, b] = d.cut;
            let l = (b.0 - a.0).hypot(b.1 - a.1);
            let (ux, uy) = ((b.0 - a.0) / l, (b.1 - a.1) / l);
            let reach = e.w() + e.h() + (a.0 - e.center().0).hypot(a.1 - e.center().1);
            let (p, q) = ((a.0 - ux * reach, a.1 - uy * reach), (a.0 + ux * reach, a.1 + uy * reach));
            // Keep the side the camera looks into, and keep the orbit centre on that side so
            // that there is always something in view. After a jump, its side is kept.
            let f = d.cam.azimuth.to_radians();
            let into = f.sin() * uy + f.cos() * ux;
            let t = (d.cam.target.x - a.0 * dbu) * -uy + (d.cam.target.y - a.1 * dbu) * ux;
            let near = d.cam.distance * 0.25;
            let mut side = match d.plane {
                Some([a, b]) => ((b.0 - a.0) * ux + (b.1 - a.1) * uy).signum(),
                None if d.jumped && t.abs() > near => t.signum(),
                None => into.signum(),
            };
            if !d.jumped && into * side < -0.05 && t * side < near {
                side = -side;
            }
            d.jumped = false;
            if t * side < 0.0 {
                d.cam.target.x += uy * t;
                d.cam.target.y -= ux * t;
            }
            if side > 0.0 {
                [p, q]
            } else {
                [q, p]
            }
        });
        if let Some([a, b]) = cut {
            let px = d.s.scene.dbu() / per_px;
            // Re-cut when the zoom level changes noticeably, not on every frame.
            let key = format!("{} {a:?} {b:?} {}", d.style_key(), (px.log2() * 1.5).round());
            if key != d.section3_key {
                d.section3 = section::cut(&d.s.scene, a, b, mask, Some(px * 2.0));
                d.section3_key = key;
            }
        }
        d.plane = cut;
        let ppp = ui.ctx().pixels_per_point();
        let size = ((rect.width() * ppp) as u32, (rect.height() * ppp) as u32);
        let f = Frame3 {
            camera: d.cam,
            substrate: d.substrate,
            look: d.look,
            trench: if d.s.scene.tech.translucent { d.trench } else { 0.9 },
            cut: cut.map(|c| (c, &d.section3)),
        };
        let id = self.gpu.draw3(rs, &mut self.p3, &d.s.scene, &f, mask, size, BG);
        let paint = ui.painter_at(rect);
        paint.image(id, rect, egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        tag(&paint, rect.left_top() + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, "3D");
        layer_planes(d, &paint, rect, mask);
        d.poll_nets(ui.ctx());
        {
            let (cam, sc) = (d.cam, &d.s.scene);
            let project = projector(&cam, rect);
            draw_net(&paint, rect, d, None, |w, solid| project(DVec3::new(w.0 * dbu, w.1 * dbu, sc.solids[solid as usize].z1 * cam.z_scale)));
        }
        if d.labels {
            let cam = d.cam;
            let (r3, u3, f3) = cam.basis();
            let eye = cam.eye();
            let focal = rect.height() as f64 * 0.5 / (cam.fov_y.to_radians() * 0.5).tan();
            let near = cam.distance * 1e-3;
            let pins = d.pins();
            let sc = &d.s.scene;
            draw_pins(
                &paint,
                rect,
                &pins,
                |p| {
                    let v = DVec3::new(p.at.0 * dbu, p.at.1 * dbu, p.z * cam.z_scale) - eye;
                    let z = v.dot(f3);
                    (z > near).then(|| rect.center() + Vec2::new((v.dot(r3) / z * focal) as f32, (-v.dot(u3) / z * focal) as f32))
                },
                |l| sc.rgb3(l),
            );
        }
        // Block under the pointer, found again only when the pointer or the camera moves.
        let mut open = None;
        match resp.hover_pos().filter(|_| !resp.dragged()) {
            Some(p) => {
                let key = format!("{p:?} {:?} {} {} {}", d.cam.target, d.cam.azimuth, d.cam.elevation, d.cam.distance);
                if d.hover3.0 != key {
                    let m = Mover {
                        sc: &d.s.scene,
                        mask,
                        size: (rect.width() as f64, rect.height() as f64),
                        cut: d.plane.map(|p| (p, &d.section3)),
                        look: d.look,
                    };
                    let hit = m.pick(&d.cam, ((p.x - rect.center().x) as f64, (p.y - rect.center().y) as f64));
                    let blocks = hit.map_or(vec![], |w| d.s.scene.blocks_at(w.x / dbu, w.y / dbu));
                    let wire = hit.and_then(|w| d.nets.as_ref()?.shape_at(&d.s.scene, w.x / dbu, w.y / dbu, Some(w.z / d.cam.z_scale), mask));
                    d.hover3 = (key, blocks, wire);
                }
                if let Some(b) = d.hover3.1.first().filter(|_| d.net.is_none()) {
                    let z = d.s.scene.z_range(mask);
                    block_box(&paint, rect, &d.cam, &b.rect.scale(dbu), (0.0f64.max(z.0), z.1));
                }
                block_tag(&paint, rect, p, &d.wire_lines(d.hover3.2), &d.hover3.1, dbu);
                if resp.double_clicked() {
                    open = d.hover3.1.first().map(|b| b.name.clone());
                } else if resp.clicked() {
                    let w = d.hover3.2;
                    d.select_net(w);
                }
            }
            None => (d.hover3.1, d.hover3.2) = (vec![], None),
        }
        if let Some(t) = d.net_info() {
            tag(&paint, rect.left_top() + Vec2::new(8.0, 34.0), Align2::LEFT_TOP, &t);
        }
        // The orbit centre is always the surface in the middle of the view.
        if resp.dragged() {
            let c = rect.center();
            for v in [Vec2::new(7.0, 0.0), Vec2::new(0.0, 7.0)] {
                paint.line_segment([c - v, c + v], Stroke::new(1.5, Color32::WHITE));
            }
        }
        if resp.hovered() {
            tag(
                &paint,
                rect.left_bottom() + Vec2::new(8.0, -8.0),
                Align2::LEFT_BOTTOM,
                "Drag to orbit · right- or Shift-drag to pan · wheel to zoom · double-click to centre · Ctrl+double-click opens a block",
            );
        }
        if let Some(n) = open.filter(|_| ui.input(|i| i.modifiers.command)) {
            self.open_block(n);
            return;
        }
        // Exploded view, top left next to the pane title.
        let r = egui::Rect::from_min_size(rect.left_top() + Vec2::new(36.0, 4.0), Vec2::new(300.0, 24.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
            if ui.button("Realistic").on_hover_text("Die shot: the whole chip with thin-film colours and diffraction, as under a camera").clicked() {
                d.realistic = true;
            }
            ui.spacing_mut().slider_width = 90.0;
            let explode = egui::Slider::new(&mut d.s.scene.explode, 0.0..=1.5).text("Explode").custom_formatter(|v, _| if v == 0.0 { "off".into() } else { format!("{v:.2}") });
            if ui.add(explode).on_hover_text("Pull the layers above the silicon apart. 1 spreads them over a height equal to the width of the layout.").changed() {
                let was = d.s.scene.z_range(mask);
                d.s.scene.restack();
                d.grip = None;
                // Keep the stack in view. Unless the camera was moved in between, start from
                // the view before, so that pushing the layers together brings it back.
                let same = |a: &Camera, b: &Camera| (a.eye() - b.eye()).length() < 1e-6 * a.distance && a.azimuth == b.azimuth && a.elevation == b.elevation && a.z_scale == b.z_scale;
                let (start, was) = d.unexploded.filter(|u| same(&u.2, &d.cam)).map_or((d.cam, was), |u| (u.0, u.1));
                let m = Mover {
                    sc: &d.s.scene,
                    mask,
                    size: (rect.width() as f64, rect.height() as f64),
                    cut: d.plane.map(|p| (p, &d.section3)),
                    look: d.look,
                };
                d.cam = m.follow_stack(&start, was);
                d.unexploded = Some((start, was, d.cam));
            }
        });
        let r = egui::Rect::from_min_size(rect.right_top() + Vec2::new(-232.0, 4.0), Vec2::new(228.0, 24.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(r).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
            for (t, az, el) in [("Side", 90.0, 10.0), ("Front", 0.0, 10.0), ("Top", 0.0, 89.9), ("Iso", 30.0, 35.0)] {
                if ui.small_button(t).clicked() {
                    (d.cam.azimuth, d.cam.elevation) = (az, el);
                }
            }
            if ui.small_button("Go to top view").on_hover_text("Look at the area shown in the top view").clicked() {
                let (hw, hh) = (300.0 / d.scale, 200.0 / d.scale);
                let q = Rect::new(d.center.0 - hw, d.center.1 - hh, d.center.0 + hw, d.center.1 + hh).scale(dbu);
                let z = d.s.scene.z_range(mask);
                d.cam = Camera::fit(&q, (-sti(d), z.1), d.cam.azimuth, d.cam.elevation, d.cam.z_scale, (rect.width() / rect.height()) as f64);
            }
        });
    }
}

/// The 3D pane as a realistic die shot. Drag turns the die about the screen axes, the
/// wheel zooms; the image is rendered on the CPU, coarsely while it moves.
fn real_view(d: &mut Doc, ui: &mut egui::Ui, rect: egui::Rect, resp: &egui::Response, rs: &egui_wgpu::RenderState) {
    use litho_core::shot::ShotOpts;
    // Made in the background, so the window stays responsive, and again when another cell is
    // opened or the stack changes.
    if let Some(rx) = &d.real_job {
        match rx.try_recv() {
            Ok(mut r) => {
                if let Some(old) = &d.real {
                    (r.spin, r.tilt, r.turn, r.zoom, r.vivid, r.turning) = (old.spin, old.tilt, old.turn, old.zoom, old.vivid, old.turning);
                }
                (d.real, d.real_job) = (Some(r), None);
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(_) => (d.real_job, d.real_failed) = (None, true),
        }
    }
    let sc = &d.s.scene;
    let stack = sc.tech.layers.iter().map(|l| format!("{} {:?} {} {:?} {:?} {}", l.id, l.kind, l.thickness, l.formula, l.place, l.gds.join(","))).collect::<String>();
    let key = (d.s.top, stack);
    if d.real_key.0 != key.0 {
        d.real = None;
    }
    if d.real_key != key && d.real_job.is_none() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (sc, ctx) = (sc.clone(), ui.ctx().clone());
        std::thread::spawn(move || {
            // Wakes the window also when this fails.
            struct Wake(egui::Context);
            impl Drop for Wake {
                fn drop(&mut self) {
                    self.0.request_repaint();
                }
            }
            let wake = Wake(ctx);
            let r = Real::new(&sc);
            let _ = tx.send(r);
            drop(tx);
            drop(wake);
        });
        (d.real_job, d.real_key, d.real_failed) = (Some(rx), key, false);
    }
    if d.real.is_none() {
        let paint = ui.painter_at(rect);
        paint.rect_filled(rect, 0.0, Color32::from_rgb(12, 13, 18));
        let text = if d.real_failed { "The die shot could not be made" } else { "Preparing the die shot…" };
        paint.text(rect.center(), Align2::CENTER_CENTER, text, FontId::proportional(15.0), Color32::from_gray(200));
        let bar = egui::Rect::from_min_size(rect.left_top() + Vec2::new(36.0, 4.0), Vec2::new(rect.width() - 40.0, 24.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(bar).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
            d.realistic &= !ui.button("Model").on_hover_text("Back to the layer model").clicked();
        });
        return;
    }
    let r = d.real.as_mut().unwrap();
    let mut moving = false;
    let dt = ui.input(|i| i.stable_dt.clamp(1e-3, 0.05)) as f64;
    // Sideways turns the die about the vertical, up and down tilts it; let go while
    // moving and it keeps spinning, then eases back to the idle speed: slow with the front
    // towards the viewer, fast round the back.
    if resp.drag_started() {
        r.vel = 0.0;
    }
    if resp.dragged() {
        let v = resp.drag_delta();
        r.turn += v.x as f64 * 0.45;
        for _ in 0..4 {
            r.tilt = tilt_by(r.tilt, v.y as f64 * 0.3 / 4.0);
        }
        r.vel = r.vel * 0.6 + v.x as f64 * 0.45 / dt * 0.4;
        moving = true;
    } else if r.turning || r.extra != 0.0 {
        // The idle curve (or a stop with Turn off), plus what is left of a flick.
        r.extra *= (-dt * litho_core::shot::SPIN_RETURN).exp();
        if r.extra.abs() < 0.5 {
            r.extra = 0.0;
        }
        r.turn += (r.idle() + r.extra) * dt;
        moving = true;
        ui.ctx().request_repaint();
    }
    if resp.drag_stopped() {
        // Held still before letting go: no spin.
        if resp.drag_delta().length() < 0.5 && r.vel.abs() < 30.0 {
            r.vel = 0.0;
        }
        r.extra = r.vel.clamp(-1500.0, 1500.0) - r.idle();
    }
    if resp.hovered() {
        let s = ui.input(|i| i.smooth_scroll_delta.y);
        if s != 0.0 {
            r.zoom = (r.zoom * (s as f64 * 0.003).exp()).clamp(0.3, 20.0);
            moving = true;
        }
    }
    if resp.double_clicked() {
        let o = ShotOpts::default();
        r.pose(o.spin, o.tilt, o.turn);
        r.zoom = 1.0;
    }
    if moving {
        ui.ctx().request_repaint();
    }
    // Shaded on the GPU from material maps made once, at the pane's full resolution.
    let ppp = ui.ctx().pixels_per_point();
    let size = ((rect.width() * ppp) as u32, (rect.height() * ppp) as u32);
    let rot = r.rot();
    if r.gpu.is_none() {
        if let Some(m) = r.maps.take() {
            r.gpu = Some(shotgpu::ShotGpu::new(rs, &r.shot, &m));
        }
    }
    let Some(g) = r.gpu.as_mut() else { return };
    let id = g.draw(rs, size, &shotgpu::View { rot, zoom: r.zoom, vivid: r.vivid, bg: ShotOpts::default().background });
    let paint = ui.painter_at(rect);
    paint.image(id, rect, egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
    tag(&paint, rect.left_top() + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, "3D");
    if resp.hovered() {
        tag(&paint, rect.left_bottom() + Vec2::new(8.0, -8.0), Align2::LEFT_BOTTOM, "Drag to turn the die, wheel to zoom, double-click to reset");
    }
    let bar = egui::Rect::from_min_size(rect.left_top() + Vec2::new(36.0, 4.0), Vec2::new(rect.width() - 40.0, 24.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(bar).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        if ui.button("Model").on_hover_text("Back to the layer model").clicked() {
            d.realistic = false;
            return;
        }
        let r = d.real.as_mut().unwrap();
        for (t, spin, tilt, turn) in [("Angled", 0.0, -13.0, -17.0), ("Front", 0.0, 0.0, 0.0), ("Back", 0.0, 0.0, 180.0)] {
            if ui.small_button(t).clicked() {
                r.pose(spin, tilt, turn);
                r.turning = false;
            }
        }
        ui.toggle_value(&mut r.turning, "Turn").on_hover_text("Turn the die about the vertical");
        ui.spacing_mut().slider_width = 80.0;
        ui.add(egui::Slider::new(&mut r.vivid, 1.0..=3.0).text("Colour")).on_hover_text("Saturation of the film colours: 1 is physical");
    });
}

/// Opacity of one layer.
fn percent(ui: &mut egui::Ui, v: &mut f32) {
    let mut p = *v * 100.0;
    ui.spacing_mut().slider_width = 60.0;
    if ui.add(egui::Slider::new(&mut p, 5.0..=100.0).fixed_decimals(0).suffix(" %")).changed() {
        *v = p / 100.0;
    }
}

fn sti(d: &Doc) -> f64 {
    d.s.scene.tech.sti()
}

/// Part of the cut line between two distances (um) from its start.
fn sub_line(cut: [(f64, f64); 2], w: (f64, f64), dbu: f64) -> ((f64, f64), (f64, f64)) {
    let [a, b] = cut;
    let l = (b.0 - a.0).hypot(b.1 - a.1) * dbu;
    let at = |t: f64| (a.0 + (b.0 - a.0) * t / l.max(1e-12), a.1 + (b.1 - a.1) * t / l.max(1e-12));
    (at(w.0), at(w.1.min(l)))
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_sq().max(1e-6)).clamp(0.0, 1.0);
    p.distance(a + d * t)
}

fn tag(p: &egui::Painter, at: Pos2, align: Align2, text: &str) {
    let g = p.layout_no_wrap(text.into(), FontId::proportional(12.5), Color32::from_gray(235));
    let r = align.anchor_size(at, g.size()).expand2(Vec2::new(6.0, 3.0));
    p.rect_filled(r, 4.0, Color32::from_rgba_unmultiplied(20, 23, 28, 215));
    p.galley(r.min + Vec2::new(6.0, 3.0), g, Color32::WHITE);
}

fn scale_bar(p: &egui::Painter, r: egui::Rect, left: f32, px_per_um: f64) {
    let um = nice(r.width() as f64 * 0.2 / px_per_um);
    let w = (um * px_per_um) as f32;
    let a = r.left_bottom() + Vec2::new(left, -14.0);
    let s = Stroke::new(2.0, Color32::WHITE);
    p.line_segment([a, a + Vec2::new(w, 0.0)], s);
    p.line_segment([a + Vec2::new(0.0, -5.0), a], s);
    p.line_segment([a + Vec2::new(w, -5.0), a + Vec2::new(w, 0.0)], s);
    p.text(a + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, length_label(um), FontId::proportional(12.0), Color32::WHITE);
}

/// Scripted input for tests: steps separated by `;`, one per frame. `move x y`, `down`,
/// `up`, `rdown`, `rup`, `shift`, `unshift`, `scroll dy`, `wait n`. Positions are window points.
struct Play {
    steps: std::collections::VecDeque<String>,
    at: Pos2,
    shift: bool,
    times: Vec<f32>,
    last: std::time::Instant,
}

impl Play {
    fn parse(s: &str) -> Play {
        let mut steps = std::collections::VecDeque::new();
        for t in s.split(';').map(str::trim).filter(|t| !t.is_empty()) {
            match t.strip_prefix("wait ").and_then(|n| n.parse::<usize>().ok()) {
                Some(n) => steps.extend(std::iter::repeat_n("idle".to_string(), n)),
                None => steps.push_back(t.to_string()),
            }
        }
        Play {
            steps,
            at: Pos2::ZERO,
            shift: false,
            times: vec![],
            last: std::time::Instant::now(),
        }
    }
    fn next(&mut self, input: &mut egui::RawInput) {
        let Some(s) = self.steps.pop_front() else {
            return;
        };
        self.times.push(self.last.elapsed().as_secs_f32() * 1000.0);
        self.last = std::time::Instant::now();
        let w: Vec<&str> = s.split_whitespace().collect();
        let num = |i: usize| w.get(i).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        match w[0] {
            "shift" => self.shift = true,
            "unshift" => self.shift = false,
            _ => {}
        }
        let modifiers = egui::Modifiers { shift: self.shift, ..Default::default() };
        // The real pointer would fight with the script.
        input
            .events
            .retain(|e| !matches!(e, egui::Event::PointerMoved(_) | egui::Event::PointerGone | egui::Event::PointerButton { .. } | egui::Event::ModifiersChanged(_)));
        input.events.push(egui::Event::ModifiersChanged(modifiers));
        match w[0] {
            "move" => {
                self.at = Pos2::new(num(1), num(2));
                input.events.push(egui::Event::PointerMoved(self.at));
            }
            "down" | "up" | "rdown" | "rup" => input.events.push(egui::Event::PointerButton {
                pos: self.at,
                button: if w[0].starts_with('r') { egui::PointerButton::Secondary } else { egui::PointerButton::Primary },
                pressed: w[0].ends_with("down"),
                modifiers,
            }),
            "scroll" => input.events.push(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(0.0, num(1)),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Wheel,
                modifiers,
            }),
            _ => {}
        }
        if self.steps.is_empty() {
            let mut t = self.times.split_off(1.min(self.times.len()));
            t.sort_by(f32::total_cmp);
            if let (Some(m), Some(x)) = (t.get(t.len() / 2), t.last()) {
                println!("{{\"frames\":{},\"median_ms\":{m:.2},\"max_ms\":{x:.2}}}", t.len());
            }
        }
    }
}

impl eframe::App for App {
    fn raw_input_hook(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        // Scripts wait while a file is loading, and also run on the start screen.
        if self.applying.is_none() && (self.doc.is_some() || self.job.is_none()) {
            if let Some(p) = &mut self.play {
                p.next(input);
                ctx.request_repaint();
            }
        }
    }
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.gpu_errors();
        self.poll();
        self.poll_applied();
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if !dropped.is_empty() {
            self.dropped(dropped, &ctx);
        }
        self.shortcuts(&ctx);
        self.map_window(&ctx);
        egui::Panel::top("menu").show(ui, |ui| self.menu(ui));
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                if self.job.is_some() {
                    ui.spinner();
                }
                if let Some(d) = &self.doc {
                    ui.label(format!(
                        "{}   {} polygons stored, {} flattened   drawing {} triangles",
                        file_name(&d.s.path),
                        count(d.s.lib.stored_polys() as f64),
                        count(d.flat),
                        count((self.p2.tris + self.p3.tris) as f64)
                    ));
                    if let Some(why) = &d.nets_off {
                        ui.separator();
                        ui.weak("Nets off").on_hover_text(format!("Nets cannot be highlighted: {why}"));
                    }
                    ui.separator();
                }
                ui.add(egui::Label::new(&self.status).truncate());
            });
        });
        if self.doc.is_some() {
            egui::Panel::left("layers").default_size(300.0).show(ui, |ui| {
                egui::Panel::bottom("minimap").resizable(false).show(ui, |ui| {
                    ui.add_space(4.0);
                    self.minimap(ui);
                });
                self.layers(ui);
            });
        }
        egui::CentralPanel::no_frame().show(ui, |ui| {
            if self.doc.is_none() {
                let ctx = ui.ctx().clone();
                let busy = self.job.is_some();
                ui.vertical_centered(|ui| {
                    ui.add_space((ui.available_height() * 0.5 - if busy { 12.0 } else { 110.0 }).max(0.0));
                    ui.label(egui::RichText::new(&self.status).size(18.0).color(Color32::from_gray(220)));
                    if !busy {
                        ui.add_space(34.0);
                        ui.label(egui::RichText::new("OR TRY OUT AN EXAMPLE").size(11.5).color(Color32::from_gray(120)));
                        ui.add_space(10.0);
                        for (i, (title, what, kind, ..)) in EXAMPLES.iter().enumerate() {
                            if example_card(ui, title, what, kind) {
                                self.load_example(i, &ctx);
                            }
                            ui.add_space(10.0);
                        }
                    }
                });
                return;
            }
            match self.layout {
                Layout::Top => self.top_view(ui, frame),
                Layout::Cut => self.section_view(ui),
                Layout::Three => self.view3(ui, frame),
                Layout::All => {
                    let h = ui.available_height();
                    egui::Panel::bottom("section")
                        .resizable(true)
                        .default_size(h * 0.32)
                        .size_range(80.0..=h * 0.7)
                        .frame(egui::Frame::NONE)
                        .show(ui, |ui| self.section_view(ui));
                    let w = ui.available_width();
                    egui::Panel::left("top")
                        .resizable(true)
                        .default_size(w * 0.46)
                        .size_range(120.0..=w * 0.8)
                        .frame(egui::Frame::NONE)
                        .show(ui, |ui| self.top_view(ui, frame));
                    egui::CentralPanel::no_frame().show(ui, |ui| self.view3(ui, frame));
                }
            }
        });
        if let Some(e) = self.error.clone() {
            egui::Window::new("Something went wrong").collapsible(false).resizable(false).anchor(Align2::CENTER_CENTER, [0.0, 0.0]).show(&ctx, |ui| {
                ui.set_max_width(460.0);
                ui.label(e);
                if ui.button("Close").clicked() {
                    self.error = None;
                }
            });
        }
        if self.p2.pending || self.p3.pending {
            ctx.request_repaint();
        }
        self.screenshot(&ctx);
    }
}

impl App {
    /// After an error of the graphics card, goes on with less detail and says so.
    fn gpu_errors(&mut self) {
        let e = GPU_ERRORS.lock().map(|mut l| std::mem::take(&mut *l)).unwrap_or_default();
        let Some(first) = e.first() else { return };
        report(&format!("Graphics errors, not fatal:\n{}", e.join("\n")));
        self.gpu.recover([&mut self.p2, &mut self.p3]);
        if let Some(d) = &mut self.doc {
            (d.real, d.real_job, d.realistic) = (None, None, false);
            d.real_key = (usize::MAX, String::new());
            d.mini = None;
        }
        self.error = Some(format!("The graphics card reported an error, probably because its memory is full. The views were restarted with less detail.\n\n{}", first.chars().take(400).collect::<String>()));
    }
    /// Files dropped on the window: a layout, a stack, a layer map, or several at once.
    fn dropped(&mut self, files: Vec<PathBuf>, ctx: &egui::Context) {
        let (mut gds, mut o) = (None, None::<OpenOpts>);
        for p in files {
            let ext = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            match ext.as_str() {
                "gds" | "gds2" | "gdsii" | "gz" => gds = Some(p),
                "json" => o.get_or_insert_default().tech = Some(p.display().to_string()),
                _ => o.get_or_insert_default().layermap = Some(p),
            }
        }
        match (gds, o) {
            (Some(p), Some(o)) => self.load(p, o, ctx),
            (Some(p), None) => self.open(p, ctx),
            (None, Some(o)) if self.doc.is_some() => self.reread(o, ctx),
            (None, Some(o)) => {
                let f = o.layermap.clone().or(o.tech.clone().map(PathBuf::from)).unwrap_or_default();
                self.status = format!("{} is ready. Now open the GDSII file it belongs to, or drop it here", file_name(&f));
                self.waiting = Some(o);
            }
            (None, None) => {}
        }
    }
    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        use egui::Key;
        let hit = |k| ctx.input(|i| i.key_pressed(k) && i.modifiers.is_none());
        if let Some(d) = &mut self.doc {
            if hit(Key::Escape) {
                d.picked.clear();
                d.net = None;
            }
            if hit(Key::F) {
                d.reset_view();
            }
            if hit(Key::T) {
                d.s.scene.tech.translucent = !d.s.scene.tech.translucent;
            }
            if hit(Key::X) {
                d.cut3d = !d.cut3d;
            }
            if hit(Key::L) {
                d.labels = !d.labels;
            }
        }
        if hit(Key::Backspace) {
            self.go_up();
        }
    }
    fn screenshot(&mut self, ctx: &egui::Context) {
        let Some(path) = self.shot.clone() else {
            return;
        };
        ctx.request_repaint();
        let idle = self.play.as_ref().is_none_or(|p| p.steps.is_empty());
        let ready = self.doc.is_some() || self.job.is_none();
        let ready = ready && self.map.as_ref().is_none_or(|m| !m.busy());
        if (idle && ready && !self.p2.pending && !self.p3.pending) || self.error.is_some() {
            self.frames += 1;
            if self.frames == 20 {
                let c = ctx.clone();
                let save = egui::ScreenshotCallback::new(move |img| {
                    let mut out = litho_core::image::Image::new(img.resolution()[0], img.resolution()[1], [0; 3]);
                    for (o, p) in out.px.iter_mut().zip(img.pixels()) {
                        *o = [p.r(), p.g(), p.b()];
                    }
                    if let Err(e) = out.png().and_then(|b| Ok(std::fs::write(&path, b)?)) {
                        eprintln!("cannot save screenshot: {e:#}");
                    }
                    c.send_viewport_cmd(egui::ViewportCommand::Close);
                });
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(save));
            }
        }
    }
}

/// Name of the block under the pointer, its size and the blocks inside it there.
fn block_tag(paint: &egui::Painter, rect: egui::Rect, p: Pos2, extra: &[String], hover: &[Block], dbu: f64) {
    let mut t = extra.join("\n");
    let Some(b) = hover.first() else {
        if !t.is_empty() {
            tag(paint, p + Vec2::new(16.0, 18.0), Align2::LEFT_TOP, &t);
        }
        return;
    };
    if !t.is_empty() {
        t += "\n";
    }
    t += &b.name;
    if let Some((i, j)) = b.index {
        t += &format!("  [{i}, {j}]");
    }
    t += &format!("\n{:.2} × {:.2} µm", b.rect.w() * dbu, b.rect.h() * dbu);
    for (k, x) in hover.iter().enumerate().skip(1).take(3) {
        t += &format!("\n{}in {}", "  ".repeat(k), x.name);
    }
    if hover.len() > 4 {
        t += "\n  …";
    }
    let at = p + Vec2::new(16.0, 18.0);
    let align = match (at.x > rect.right() - 260.0, at.y > rect.bottom() - 90.0) {
        (false, false) => Align2::LEFT_TOP,
        (true, false) => Align2::RIGHT_TOP,
        (false, true) => Align2::LEFT_BOTTOM,
        (true, true) => Align2::RIGHT_BOTTOM,
    };
    let at = Pos2::new(if align.x() == egui::Align::Max { p.x - 12.0 } else { at.x }, if align.y() == egui::Align::Max { p.y - 12.0 } else { at.y });
    tag(paint, at, align, &t);
}

/// Screen position of a point in camera space (um, z exaggerated), if it is in front.
fn projector(cam: &Camera, rect: egui::Rect) -> impl Fn(DVec3) -> Option<Pos2> {
    let (ri, up, f) = cam.basis();
    let eye = cam.eye();
    let focal = rect.height() as f64 * 0.5 / (cam.fov_y.to_radians() * 0.5).tan();
    let near = cam.distance * 1e-3;
    move |p: DVec3| {
        let v = p - eye;
        let d = v.dot(f);
        (d > near).then(|| rect.center() + Vec2::new((v.dot(ri) / d * focal) as f32, (-v.dot(up) / d * focal) as f32))
    }
}

/// The selected net over a dimmed view: its shapes in their layers' colours. `to_screen`
/// maps a point (dbu) on a solid to the screen; `view` (dbu) skips shapes outside it.
fn draw_net(paint: &egui::Painter, rect: egui::Rect, d: &Doc, view: Option<Rect>, to_screen: impl Fn((f64, f64), u16) -> Option<Pos2>) {
    let (Some((_, tris)), Some(list)) = (&d.net, &d.nets) else { return };
    let sc = &d.s.scene;
    let shown = sc.visible_mask(false) | sc.visible_mask(true);
    paint.rect_filled(rect, 0.0, Color32::from_black_alpha(165));
    let mut mesh = egui::Mesh::default();
    for (solid, k, t) in tris {
        if shown >> solid & 1 == 0 || view.is_some_and(|v| !v.touches(&list.shapes[*k as usize].bbox)) {
            continue;
        }
        let [r, g, b] = sc.rgb3(sc.solids[*solid as usize].layer);
        let c = Color32::from_rgb(r / 2 + 128, g / 2 + 128, b / 2 + 128);
        for v in t.chunks_exact(3) {
            let (Some(a), Some(b), Some(e)) = (to_screen((v[0][0], v[0][1]), *solid), to_screen((v[1][0], v[1][1]), *solid), to_screen((v[2][0], v[2][1]), *solid)) else {
                continue;
            };
            let i = mesh.vertices.len() as u32;
            for q in [a, b, e] {
                mesh.colored_vertex(q, c);
            }
            mesh.add_triangle(i, i + 1, i + 2);
        }
    }
    paint.add(mesh);
}

/// Wire box around `r` (um) from `z.0` to `z.1` (um, unscaled) in the 3D view.
fn block_box(paint: &egui::Painter, rect: egui::Rect, cam: &Camera, r: &Rect, z: (f64, f64)) {
    let (ri, up, f) = cam.basis();
    let eye = cam.eye();
    let focal = rect.height() as f64 * 0.5 / (cam.fov_y.to_radians() * 0.5).tan();
    let near = cam.distance * 1e-3;
    let to_screen = |p: DVec3| {
        let v = p - eye;
        let d = v.dot(f);
        (d > near).then(|| rect.center() + Vec2::new((v.dot(ri) / d * focal) as f32, (-v.dot(up) / d * focal) as f32))
    };
    let corner = |k: usize, z: f64| {
        let (x, y) = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)][k];
        to_screen(DVec3::new(x, y, z * cam.z_scale))
    };
    let line = Stroke::new(1.5, BLOCK);
    for k in 0..4 {
        for (a, b) in [(corner(k, z.0), corner((k + 1) % 4, z.0)), (corner(k, z.1), corner((k + 1) % 4, z.1)), (corner(k, z.0), corner(k, z.1))] {
            if let (Some(a), Some(b)) = (a, b) {
                paint.line_segment([a, b], line);
            }
        }
    }
}

fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(String::new, |n| n.to_string_lossy().into())
}
fn count(n: f64) -> String {
    match n {
        n if n >= 1e9 => format!("{:.1} G", n / 1e9),
        n if n >= 1e6 => format!("{:.1} M", n / 1e6),
        n if n >= 1e4 => format!("{:.0} k", n / 1e3),
        _ => format!("{n}"),
    }
}

/// Exploded view: outlines of the layer planes and their names, on top of the 3D image.
/// Draws labels where `at` puts them on screen: a dot in the layer's colour and the text
/// on a dark backdrop. Labels that would overlap one already drawn are left out.
fn draw_pins(
    paint: &egui::Painter,
    rect: egui::Rect,
    pins: &[litho_core::labels::Pin],
    at: impl Fn(&litho_core::labels::Pin) -> Option<Pos2>,
    color: impl Fn(usize) -> [u8; 3],
) {
    let font = FontId::proportional(12.0);
    let mut taken: Vec<egui::Rect> = vec![];
    for p in pins {
        let Some(s) = at(p).filter(|s| rect.contains(*s)) else { continue };
        let g = paint.layout_no_wrap(p.text.clone(), font.clone(), Color32::WHITE);
        let size = g.size() + Vec2::new(8.0, 4.0);
        let mut r = egui::Rect::from_min_size(s + Vec2::new(6.0, -size.y / 2.0), size);
        // Near the right edge the text goes left of the dot.
        if r.right() > rect.right() - 2.0 {
            r = r.translate(Vec2::new(-size.x - 12.0, 0.0));
        }
        if taken.iter().any(|t| t.intersects(r)) {
            continue;
        }
        taken.push(r);
        let c = p.layer.map_or([235, 235, 235], &color);
        let c = Color32::from_rgb(c[0], c[1], c[2]);
        paint.circle(s, 3.0, c, Stroke::new(1.0, Color32::from_black_alpha(200)));
        paint.rect_filled(r, 3.0, Color32::from_rgba_unmultiplied(16, 18, 22, 200));
        paint.rect_stroke(r, 3.0, Stroke::new(1.0, c.gamma_multiply(0.7)), egui::StrokeKind::Inside);
        paint.galley(r.min + Vec2::new(4.0, 2.0), g, Color32::WHITE);
    }
}

fn layer_planes(d: &Doc, paint: &egui::Painter, rect: egui::Rect, mask: u64) {
    {
        let planes = d.s.scene.layer_planes(mask);
        if planes.is_empty() {
            return;
        }
        let cam = d.cam;
        let (r, u, f) = cam.basis();
        let eye = cam.eye();
        let focal = rect.height() as f64 * 0.5 / (cam.fov_y.to_radians() * 0.5).tan();
        let near = cam.distance * 1e-3;
        let to_screen = |p: DVec3| {
            let v = p - eye;
            let z = v.dot(f);
            (z > near).then(|| rect.center() + Vec2::new((v.dot(r) / z * focal) as f32, (-v.dot(u) / z * focal) as f32))
        };
        let e = d.s.scene.extent().scale(d.s.scene.dbu());
        let m = gpu::PLANE_MARGIN * e.w().max(e.h());
        let [pr, pg, pb] = gpu::PLANE;
        let line = Stroke::new(1.0, Color32::from_rgba_unmultiplied(pr, pg, pb, 70));
        let text = Color32::from_rgba_unmultiplied(220, 225, 235, 200);
        let font = egui::FontId::proportional(12.0);
        // Outlines, and each plane's right corner on screen.
        let mut corners = vec![];
        for (k, z) in planes.iter().map(|p| p.z).enumerate().rev() {
            let z = z * cam.z_scale;
            let pts: Vec<Pos2> = [(e.x0 - m, e.y0 - m), (e.x1 + m, e.y0 - m), (e.x1 + m, e.y1 + m), (e.x0 - m, e.y1 + m)]
                .iter()
                .filter_map(|&(x, y)| to_screen(DVec3::new(x, y, z)))
                .collect();
            if pts.len() < 4 {
                continue;
            }
            let mut ring = pts.clone();
            ring.push(pts[0]);
            paint.add(egui::Shape::line(ring, line));
            corners.push((k, pts.iter().copied().max_by(|a, b| a.x.total_cmp(&b.x)).unwrap()));
        }
        if corners.is_empty() {
            return;
        }
        // Names in one column right of the planes, joined to the corners by leader lines,
        // so that they never sit on the layout. Short names when the full ones do not fit.
        let width = |short: bool| {
            corners.iter().map(|(k, _)| paint.layout_no_wrap(if short { planes[*k].short.clone() } else { planes[*k].name.clone() }, font.clone(), text).size().x).fold(0.0, f32::max)
        };
        let mut col = corners.iter().map(|c| c.1.x).fold(f32::MIN, f32::max) + 16.0;
        let short = col + width(false) > rect.right() - 6.0;
        if short {
            col = col.min(rect.right() - 6.0 - width(true));
        }
        // Top layer first, so that where names would collide the upper one wins.
        let mut taken: Vec<f32> = vec![];
        for (k, c) in corners {
            if !rect.y_range().contains(c.y) || taken.iter().any(|y| (y - c.y).abs() < 15.0) {
                continue;
            }
            taken.push(c.y);
            let name = if short { planes[k].short.clone() } else { planes[k].name.clone() };
            let g = paint.layout_no_wrap(name, font.clone(), text);
            if col - 4.0 > c.x + 2.0 {
                paint.line_segment([c + Vec2::new(2.0, 0.0), Pos2::new(col - 4.0, c.y)], line);
            }
            let at = Pos2::new(col, c.y - g.size().y / 2.0);
            // A backdrop keeps the name readable where the planes reach the edge of the pane.
            paint.rect_filled(egui::Rect::from_min_size(at, g.size()).expand2(Vec2::new(3.0, 1.0)), 3.0, Color32::from_black_alpha(150));
            paint.galley(at, g, text);
        }
    }
}

/// Fills `rect` with a section between two heights: silicon, isolation, dielectric and layers.
fn paint_section(paint: &egui::Painter, rect: egui::Rect, sc: &litho_core::scene::Scene, s: &Section, (lo, hi): (f64, f64), color: impl Fn(usize) -> [u8; 3]) {
    let x = |t: f64| rect.left() + (t / s.length.max(1e-9) * rect.width() as f64) as f32;
    let y = |z: f64| rect.bottom() - ((z - lo) / (hi - lo) * rect.height() as f64) as f32;
    let fill = |z1: f64, c: Color32| {
        paint.rect_filled(egui::Rect::from_min_max(Pos2::new(rect.left(), y(z1)), rect.right_bottom()), 0.0, c);
    };
    paint.rect_filled(rect, 0.0, rgb(litho_core::image::mix(BG, OXIDE, 0.22)));
    fill(0.0f64.min(hi), rgb(STI));
    fill((-sc.tech.sti()).min(hi), rgb(litho_core::image::mix(BG, SILICON, 0.6)));
    for b in &s.slabs {
        paint.add(egui::Shape::convex_polygon(
            vec![
                Pos2::new(x(b.t0), y(b.z0)),
                Pos2::new(x(b.t1).max(x(b.t0) + 0.5), y(b.z0)),
                Pos2::new(x(b.t1_top).max(x(b.t0_top) + 0.5), y(b.z1)),
                Pos2::new(x(b.t0_top), y(b.z1)),
            ],
            rgb(color(sc.solids[b.solid].layer)),
            egui::Stroke::NONE,
        ));
    }
}

/// Sidewall angle and etch depth of one layer, behind a small menu so that the layer list
/// stays one line per layer. The button shows the angle when it is not vertical.
/// Returns whether anything changed.
fn sidewall_menu(ui: &mut egui::Ui, l: &mut litho_core::tech::Layer) -> bool {
    let mut changed = false;
    let label = if l.sidewall_deg != 0.0 || l.etch_depth_um.is_some() { format!("{:.0}°", l.sidewall_deg) } else { "…".into() };
    let b = egui::Button::new(egui::RichText::new(label).small()).min_size(Vec2::new(26.0, 18.0));
    egui::containers::menu::MenuButton::from_button(b).ui(ui, |ui| {
        ui.label(egui::RichText::new(&l.name).strong());
        egui::Grid::new("sidewall").num_columns(2).show(ui, |ui| {
            ui.label("Sidewall angle");
            let sw = egui::DragValue::new(&mut l.sidewall_deg).range(-79.9..=79.9).speed(0.1).max_decimals(2).suffix("°");
            changed |= ui
                .add(sw)
                .on_hover_text("From vertical. 0 is vertical. A positive angle insets the top; the drawn polygon is the bottom face.")
                .changed();
            ui.end_row();
            ui.label("Etch depth");
            let mut depth = l.etch_depth_um.unwrap_or(l.thickness);
            let dv = egui::DragValue::new(&mut depth).range(0.001..=l.thickness.max(0.001)).speed(0.001).max_decimals(4).suffix(" µm");
            if ui
                .add(dv)
                .on_hover_text("Depth of the sloped step from the top. The rest of the thickness stays a vertical foot. Full thickness slopes the whole body.")
                .changed()
            {
                l.etch_depth_um = if depth < l.thickness - 1e-6 { Some(depth) } else { None };
                changed = true;
            }
            ui.end_row();
        });
        if ui.button("Vertical walls").clicked() {
            l.sidewall_deg = 0.0;
            l.etch_depth_um = None;
            changed = true;
        }
    })
    .0
    .on_hover_text("Sidewall angle and etch depth");
    changed
}

/// What a press at `p` takes hold of, given the cut line's ends on screen.
fn grab_at(p: Pos2, a: Pos2, b: Pos2) -> Grab {
    if p.distance(a) < 12.0 {
        Grab::Start
    } else if p.distance(b) < 12.0 {
        Grab::End
    } else if seg_dist(p, a, b) < 7.0 {
        Grab::Whole
    } else {
        Grab::New
    }
}

/// Moves the cut line: the whole line by `delta`, or one end to `w`. A new line moves its
/// end. Ends snap to horizontal or vertical when close, if `snap`.
fn drag_cut(d: &mut Doc, g: Grab, mut w: (f64, f64), delta: (f64, f64), snap: bool) {
    if let Grab::Whole = g {
        d.cut = d.cut.map(|p| (p.0 + delta.0, p.1 + delta.1));
        return;
    }
    let fixed = if matches!(g, Grab::Start) { d.cut[1] } else { d.cut[0] };
    if snap {
        let (dx, dy) = ((w.0 - fixed.0).abs(), (w.1 - fixed.1).abs());
        if dy < dx * 0.04 {
            w.1 = fixed.1;
        } else if dx < dy * 0.04 {
            w.0 = fixed.0;
        }
    }
    if matches!(g, Grab::Start) {
        d.set_cut(w, fixed);
    } else {
        d.set_cut(fixed, w);
    }
}
