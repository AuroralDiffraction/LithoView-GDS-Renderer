//! The layer mapper: what each GDS layer stands for, layers added by the user, and a live
//! preview of the result.

use crate::{count, paint_section, rgb, BG, CUT};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Sense, Stroke, Vec2};
use litho_core::crop::Cropper;
use litho_core::devices::QUICK;
use litho_core::custom::{Formula, Place, Side, OPS, SILICON};
use litho_core::gds::{LayerKey, Library};
use litho_core::geom::Rect;
use litho_core::identify::{disagrees, key_name, Evidence, Guess, Sure};
use litho_core::image::{length_label, mix, nice};
use litho_core::palette::{distinct, hex, swatches};
use litho_core::scene::Scene;
use litho_core::section::{self, Section};
use litho_core::session::{Origin, Session};
use litho_core::tech::{parse_color, parse_key, Kind, Layer, MapEntry, Tech};
use litho_core::cpu2d;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;

const GOOD: Color32 = Color32::from_rgb(120, 200, 130);
const FAIR: Color32 = Color32::from_rgb(222, 200, 100);
const POOR: Color32 = Color32::from_rgb(240, 150, 80);
const MINE: Color32 = Color32::from_rgb(120, 180, 250);

/// Who decided what a layer is.
#[derive(Clone, Copy, PartialEq)]
enum By {
    /// It was so when the window opened, or was filled in.
    Start,
    User,
    /// Guessed again after the user had set this other layer.
    Follows(LayerKey),
}

struct Row {
    key: LayerKey,
    name: String,
    shapes: usize,
    id: Option<String>,
    /// What it was when the window opened.
    was: Option<String>,
    by: By,
    guess: Option<usize>,
}

#[derive(Clone, PartialEq)]
enum Sel {
    Gds(LayerKey),
    Added(String),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Tab {
    Gds,
    Added,
}

/// What the window asks the app to do.
pub enum Ask {
    Nothing,
    Close,
    LoadMap,
    Apply(Box<Tech>),
}

/// Finished preview. The scene is kept to draw other places without building it again.
struct Shown {
    scene: Arc<Scene>,
    /// The part of the layout that the scene holds.
    window: Rect,
    /// Heights shown in the cut, um.
    z: (f64, f64),
    built: String,
    layer: Option<usize>,
    /// Whether the selected layer has any shapes.
    any: bool,
    region: Rect,
    image: egui::ColorImage,
    section: Section,
    places: Vec<(f64, f64)>,
}

pub struct Mapper {
    rows: Vec<Row>,
    added: Vec<Layer>,
    base: Tech,
    colors: HashMap<String, String>,
    choices: Vec<(String, String)>,
    guesses: Vec<Guess>,
    /// The guesses without any help from the user, and what they were made from.
    first: Vec<Guess>,
    evidence: Arc<Evidence>,
    origin: Origin,
    names: Vec<MapEntry>,
    lib: Arc<Library>,
    top: usize,
    pub tab: Tab,
    filter: String,
    by_number: bool,
    sel: Option<Sel>,
    /// Looked-at place: which of the suggested ones, its centre (dbu) and width (dbu).
    place: usize,
    center: Option<(f64, f64)>,
    width: f64,
    asked: String,
    crop: Option<Arc<Cropper>>,
    job: Option<Receiver<Result<Option<Shown>, String>>>,
    /// Ends the running job, and what that job works on.
    stop: Arc<AtomicBool>,
    doing: String,
    shown: Option<(Shown, egui::TextureHandle)>,
    error: Option<String>,
}

impl Drop for Mapper {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
    }
}

impl Mapper {
    pub fn new(s: &Session) -> Mapper {
        let t = &s.scene.tech;
        let mut base = t.portable();
        let added: Vec<Layer> = base.layers.iter().filter(|l| l.formula.is_some()).cloned().collect();
        base.layers.retain(|l| l.formula.is_none());
        let rows = s
            .lib
            .layer_counts()
            .into_iter()
            .map(|(k, n)| {
                let id = base.lookup(k).map(|i| base.layers[i].id.clone());
                Row {
                    key: k,
                    name: s.names.iter().find(|e| e.key == k).map(|e| e.label()).unwrap_or_default(),
                    shapes: n,
                    was: id.clone(),
                    id,
                    by: By::Start,
                    guess: s.guesses.iter().position(|g| g.key == k),
                }
            })
            .collect();
        let mut choices: Vec<(String, String)> = base.layers.iter().filter(|l| !l.kind.derived()).map(|l| (l.id.clone(), l.name.clone())).collect();
        let metals = base.layers.iter().filter(|l| l.kind == Kind::Metal).count();
        for l in Tech::generic((metals + 3).max(12), true, true).layers.iter().filter(|l| !l.kind.derived()) {
            if !choices.iter().any(|c| c.0 == l.id) {
                choices.push((l.id.clone(), l.name.clone()));
            }
        }
        for g in s.guesses.iter().flat_map(|g| &g.picks).filter_map(|p| p.id.as_ref()) {
            if !choices.iter().any(|c| c.0 == *g) {
                choices.push((g.clone(), title(g)));
            }
        }
        let mut m = Mapper {
            rows,
            added,
            base,
            colors: HashMap::new(),
            choices,
            guesses: s.guesses.to_vec(),
            first: vec![],
            evidence: s.evidence.clone(),
            origin: s.origin,
            names: s.names.clone(),
            lib: s.lib.clone(),
            top: s.top,
            tab: Tab::Gds,
            filter: String::new(),
            by_number: false,
            sel: None,
            place: 0,
            center: None,
            width: 8.0 / s.lib.dbu_um,
            asked: String::new(),
            crop: None,
            job: None,
            stop: Default::default(),
            doing: String::new(),
            shown: None,
            error: None,
        };
        if s.top != s.guess_top {
            // The suggested places belong to another cell.
            m.guesses.iter_mut().for_each(|g| g.places.clear());
        }
        m.first = m.guesses.clone();
        m.sort();
        // Start with the row that needs a look the most.
        let first = m.rows.iter().find(|r| m.doubt(r)).or(m.rows.iter().find(|r| r.id.as_deref() == Some("poly"))).or(m.rows.first()).map(|r| r.key);
        if let Some(k) = first {
            m.select(Sel::Gds(k));
        }
        m
    }

    /// Opens the editor on an added layer.
    pub fn edit(&mut self, id: &str) {
        self.tab = Tab::Added;
        self.select(Sel::Added(id.into()));
    }

    /// Adds a layer with default settings and selects it.
    pub fn add(&mut self) {
        self.tab = Tab::Added;
        match self.candidate() {
            Ok(t) => {
                let l = t.new_custom();
                let id = l.id.clone();
                self.added.push(l);
                self.select(Sel::Added(id));
            }
            Err(e) => self.error = Some(format!("{e:#}")),
        }
    }

    fn guess(&self, r: &Row) -> Option<&Guess> {
        r.guess.map(|g| &self.guesses[g])
    }
    /// The user says what a layer is. The layers that were only guessed are guessed again
    /// with that in mind.
    fn set(&mut self, row: usize, id: Option<String>) {
        let cause = self.rows[row].key;
        (self.rows[row].id, self.rows[row].by) = (id, By::User);
        // Without shapes to go by, only what the user says counts; otherwise names and numbers
        // are facts, too, unless the shapes contradict them.
        let guessed = matches!(self.origin, Origin::Shapes | Origin::Unknown);
        let sound = |r: &Row| r.id.is_some() && !self.guess(r).zip(r.id.as_ref().and_then(|i| self.base.index(i))).is_some_and(|(g, k)| disagrees(g, self.base.layers[k].kind));
        let known = self.rows.iter().filter(|r| r.by == By::User || (!guessed && sound(r))).map(|r| (r.key, r.id.clone())).collect();
        let wire = |id: &Option<String>| id.as_ref().is_some_and(|i| i == "li" || i == "mcon" || [("met"), ("via")].iter().any(|p| i.strip_prefix(p).is_some_and(|n| n.parse::<u32>().is_ok())));
        for new in self.evidence.guess(&known) {
            let Some(g) = self.guesses.iter().position(|g| g.key == new.key) else { continue };
            let Some(r) = self.rows.iter_mut().find(|r| r.guess == Some(g)) else { continue };
            let (old, best) = (self.guesses[g].best(), new.best());
            // A layer that was sure stays, except that metals and vias are counted again.
            if r.by == By::User || (old.sure == Sure::High && !(wire(&old.id) && wire(&best.id))) {
                continue;
            }
            // Only assignments that come from the guess follow it.
            if guessed && r.id == old.id && r.id != best.id {
                (r.id, r.by) = (best.id.clone(), By::Follows(cause));
            }
            let places = std::mem::take(&mut self.guesses[g].places);
            self.guesses[g] = Guess { places, ..new };
        }
    }
    /// Other GDS layers with the same place in the stack.
    fn twins(&self, r: &Row) -> Vec<String> {
        self.rows.iter().filter(|o| r.id.is_some() && o.id == r.id && o.key != r.key).map(|o| key_name(o.key)).collect()
    }
    fn select(&mut self, s: Sel) {
        if self.sel.as_ref() == Some(&s) {
            return;
        }
        let k = 1.0 / self.lib.dbu_um;
        self.place = 0;
        self.center = None;
        if let Sel::Gds(key) = s {
            if let Some(g) = self.guesses.iter().find(|g| g.key == key) {
                self.center = g.places.first().copied();
                self.width = (g.width * 14.0).clamp(3.0, 400.0) * k;
            }
        }
        self.sel = Some(s);
    }
    /// Stack order from the top, or by GDS number. Layers outside the stack come last.
    fn sort(&mut self) {
        let t = self.candidate().unwrap_or(self.base.clone());
        let z = |r: &Row| r.id.as_ref().and_then(|i| t.index(i)).map_or(1, |i| -(i as i64));
        if self.by_number {
            self.rows.sort_by_key(|r| r.key);
        } else {
            self.rows.sort_by_key(|r| (z(r), r.key));
        }
    }

    /// The stack as set in this window.
    fn candidate(&self) -> anyhow::Result<Tech> {
        let rows: Vec<_> = self.rows.iter().map(|r| (r.key, r.id.clone())).collect();
        let mut t = self.base.assigned(&rows)?;
        t.layers.extend(self.added.iter().cloned());
        for l in &mut t.layers {
            if let Some(c) = self.colors.get(&l.id) {
                l.color = c.clone();
            }
        }
        t.sort_customs();
        t.validate()?;
        Ok(t)
    }

    /// Short verdict on a row, its colour and the reason.
    fn verdict(&self, r: &Row) -> (String, Color32, String) {
        let g = self.guess(r);
        let why = |id: &Option<String>| g.and_then(|g| g.picks.iter().find(|p| p.id == *id)).map(|p| p.why.clone()).unwrap_or_default();
        let look = g.map(|g| g.look.clone()).unwrap_or_default();
        if r.by == By::User {
            return ("set by you".into(), MINE, "You chose this".into());
        }
        if let (By::Follows(k), Some(b)) = (r.by, g.map(|g| g.best())) {
            let (text, tint) = if b.sure == Sure::Low { ("updated, unsure", POOR) } else { ("updated", MINE) };
            return (text.into(), tint, format!("Changed after you set {}: {}", key_name(k), b.why));
        }
        if r.id != r.was {
            return ("changed".into(), MINE, "Set by you in this window".into());
        }
        if let (Some(g), Some(k)) = (g, r.id.as_ref().and_then(|i| self.base.index(i))) {
            if disagrees(g, self.base.layers[k].kind) {
                let b = g.best();
                return (format!("looks like {}", self.short(&b.id)), POOR, format!("{look}: {}", b.why));
            }
        }
        let weak = Color32::from_gray(130);
        match (self.origin, &r.id) {
            (Origin::Shapes | Origin::Unknown, id) => match g.map(|g| (g.best(), g.places.is_empty())) {
                Some((_, true)) if id.is_none() && look.starts_with("Not used") => ("not used".into(), weak, "It has no shapes in this cell".into()),
                Some((b, _)) if b.id == *id => match b.sure {
                    Sure::High => ("sure".into(), GOOD, b.why.clone()),
                    Sure::Medium => ("likely".into(), FAIR, b.why.clone()),
                    Sure::Low => ("unsure".into(), POOR, b.why.clone()),
                },
                _ => (String::new(), weak, why(id)),
            },
            (Origin::Names, Some(_)) => ("by name".into(), GOOD, format!("The layer map calls it {}", r.name)),
            (Origin::Names, None) if r.name.is_empty() => match g.map(|g| g.best()).filter(|b| b.id.is_some()) {
                Some(b) => (format!("maybe {}", self.short(&b.id)), POOR, format!("The layer map has no name for it. Going by its shapes: {}", b.why)),
                None => ("not in the map".into(), weak, "The layer map has no name for it".into()),
            },
            (Origin::Names, None) => ("no match".into(), weak, format!("{} is not a layer of the stack, or it is a pin, label or marker", r.name)),
            (Origin::Numbers, Some(_)) => ("by number".into(), GOOD, format!("The number matches {}", self.base.name)),
            _ => (String::new(), weak, why(&r.id)),
        }
    }
    /// Should the user look at this row?
    fn doubt(&self, r: &Row) -> bool {
        self.verdict(r).1 == POOR
    }

    fn color(&self, t: &Tech, i: usize) -> [u8; 3] {
        parse_color(&t.layers[i].color).unwrap_or([128; 3])
    }

    /// Shows the window and returns what to do next.
    /// `applying`: the main views are being made anew.
    pub fn show(&mut self, applying: bool, ctx: &egui::Context) -> Ask {
        let tech = self.candidate();
        let screen = ctx.content_rect().size();
        let size = Vec2::new((screen.x - 60.0).min(1240.0), (screen.y - 90.0).min(800.0));
        let mut open = true;
        let mut ask = Ask::Nothing;
        let shown = tech.as_ref().map(|t| t.clone()).unwrap_or(self.base.clone());
        egui::Window::new("Layer mapper").open(&mut open).collapsible(false).default_size(size).default_pos(((screen - size) * 0.5).to_pos2()).show(ctx, |ui| {
            egui::Panel::bottom("mapper_end").show(ui, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let b = egui::Button::new(egui::RichText::new("Apply").strong()).min_size(Vec2::new(90.0, 26.0));
                    if ui.add_enabled(tech.is_ok() && !applying, b).clicked() {
                        if let Ok(t) = &tech {
                            ask = Ask::Apply(Box::new(t.clone()));
                        }
                    }
                    if ui.add(egui::Button::new("Cancel").min_size(Vec2::new(70.0, 26.0))).clicked() {
                        ask = Ask::Close;
                    }
                    if applying {
                        ui.spinner();
                        ui.weak("Applying to the whole cell…");
                    }
                    if let Some(e) = tech.as_ref().err().map(|e| format!("{e:#}")).or(self.error.clone()) {
                        ui.colored_label(POOR, e);
                    }
                });
            });
            egui::Panel::right("mapper_view").resizable(true).default_size(size.x * 0.5).size_range(300.0..=size.x * 0.65).show(ui, |ui| self.preview(ui, tech.as_ref().ok()));
            egui::CentralPanel::no_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.tab, Tab::Gds, format!("GDS layers ({})", self.rows.len()));
                    ui.selectable_value(&mut self.tab, Tab::Added, format!("Added layers ({})", self.added.len()));
                });
                ui.separator();
                match self.tab {
                    Tab::Gds => {
                        if self.table(ui, &shown) {
                            ask = Ask::LoadMap;
                        }
                    }
                    Tab::Added => self.editor(ui, &shown),
                }
            });
        });
        if !open {
            ask = Ask::Close;
        }
        ask
    }

    /// All GDS layers. True when the user wants to load a layer map.
    fn table(&mut self, ui: &mut egui::Ui, t: &Tech) -> bool {
        let mut load = false;
        let odd = self.rows.iter().filter(|r| self.doubt(r)).count();
        let what = match self.origin {
            Origin::Shapes => "These layers were identified from their shapes.".to_string(),
            Origin::Names => "These layers were identified from the names in the layer map.".into(),
            Origin::Numbers => format!("The layer numbers match {}.", self.base.name),
            Origin::Given => format!("Process stack {}.", self.base.name),
            Origin::Unknown => "Nothing is known about these layers.".into(),
        };
        ui.label(format!("{what} {}", if odd > 0 { format!("{odd} {} a look, marked in orange.", if odd == 1 { "needs" } else { "need" }) } else { "Select one to see it in the preview.".into() }));
        let twice = self.rows.iter().filter(|r| !self.twins(r).is_empty()).count();
        if twice > 0 {
            ui.colored_label(FAIR, format!("{twice} GDS layers share a layer of the stack, marked as duplicate. That is allowed; they are drawn together."));
        }
        ui.horizontal(|ui| {
            if ui.button("Load layer map…").on_hover_text("Cadence Virtuoso stream map or technology file, Innovus map, or KLayout .lyp").clicked() {
                load = true;
            }
            ui.menu_button("Fill in", |ui| {
                let mut fill = |ui: &mut egui::Ui, text: &str, tip: &str, f: &dyn Fn(&Row, &Guess) -> Option<Option<String>>| {
                    if ui.button(text).on_hover_text(tip).clicked() {
                        for r in &mut self.rows {
                            if let Some(id) = r.guess.and_then(|g| f(r, &self.guesses[g])) {
                                (r.id, r.by) = (id, By::Start);
                            }
                        }
                        ui.close();
                    }
                };
                fill(ui, "Unassigned layers from their shapes", "Keeps every layer that is already in the stack", &|r, g| r.id.is_none().then(|| g.best().id.clone()));
                fill(ui, "All layers from their shapes", "Replaces the whole assignment by the best guesses", &|_, g| Some(g.best().id.clone()));
                if ui.button("Undo all changes").on_hover_text("Back to what it was when this window opened").clicked() {
                    self.rows.iter_mut().for_each(|r| (r.id, r.by) = (r.was.clone(), By::Start));
                    self.guesses = self.first.clone();
                    ui.close();
                }
            });
            ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("Filter").desired_width(110.0));
            if ui.checkbox(&mut self.by_number, "By number").on_hover_text("Sort by GDS number instead of stack order").changed() {
                self.sort();
            }
        });
        ui.separator();
        let mut pick = None;
        let mut paint: Option<(String, String)> = None;
        let used = used_colors(t);
        let named = self.rows.iter().any(|r| !r.name.is_empty());
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            egui::Grid::new("map").num_columns(if named { 6 } else { 5 }).striped(true).spacing([12.0, 5.0]).show(ui, |ui| {
                for h in ["", "GDS", "Name", "Shapes", "Layer in the stack", "Check"].iter().filter(|h| named || **h != "Name") {
                    ui.strong(*h);
                }
                ui.end_row();
                let f = self.filter.to_lowercase();
                for i in 0..self.rows.len() {
                    let r = &self.rows[i];
                    if !format!("{} {} {}", key_name(r.key), r.name, r.id.as_deref().unwrap_or("")).to_lowercase().contains(&f) {
                        continue;
                    }
                    let (tag, tint, why) = self.verdict(r);
                    let twins = self.twins(r);
                    let look = self.guess(r).map(|g| g.look.clone()).unwrap_or_default();
                    match r.id.as_ref().and_then(|id| t.index(id)) {
                        Some(k) => {
                            let mut c = self.color(t, k);
                            if swatch(ui, r.key, &mut c, &used) {
                                paint = Some((t.layers[k].id.clone(), hex(c)));
                            }
                        }
                        None => {
                            let (q, _) = ui.allocate_exact_size(Vec2::new(24.0, 18.0), Sense::hover());
                            ui.painter().rect_stroke(q.shrink(2.0), 3.0, Stroke::new(1.0, Color32::from_gray(80)), egui::StrokeKind::Inside);
                        }
                    }
                    let on = self.sel == Some(Sel::Gds(r.key));
                    if ui.selectable_label(on, egui::RichText::new(key_name(r.key)).monospace()).on_hover_text(&look).clicked() {
                        pick = Some(r.key);
                    }
                    if named && ui.add(egui::Label::new(&r.name).truncate().sense(Sense::click())).clicked() {
                        pick = Some(r.key);
                    }
                    ui.label(count(r.shapes as f64));
                    let mut id = r.id.clone();
                    let key = r.key;
                    if self.choose(ui, i, &mut id) {
                        self.set(i, id);
                        pick = Some(key);
                    }
                    ui.horizontal(|ui| {
                        ui.colored_label(tint, tag).on_hover_text(why);
                        if !twins.is_empty() {
                            ui.colored_label(FAIR, "duplicate").on_hover_text(format!("{} is also given to {}. Both are drawn as one layer.", self.label(&self.rows[i].id), twins.join(", ")));
                        }
                    });
                    ui.end_row();
                }
            });
        });
        if let Some(k) = pick {
            self.select(Sel::Gds(k));
        }
        if let Some((id, c)) = paint {
            self.colors.insert(id, c);
        }
        load
    }

    /// The label without remarks.
    fn short(&self, id: &Option<String>) -> String {
        let l = self.label(id);
        l.split(" (").next().unwrap_or(&l).trim_end_matches(" mask").to_string()
    }
    fn label(&self, id: &Option<String>) -> String {
        match id {
            None => "Not in the stack".into(),
            Some(i) => self.choices.iter().find(|c| c.0 == *i).map_or_else(|| title(i), |c| c.1.clone()),
        }
    }

    /// The list of layers for one row, best guesses first.
    fn choose(&self, ui: &mut egui::Ui, row: usize, id: &mut Option<String>) -> bool {
        let r = &self.rows[row];
        let before = id.clone();
        egui::ComboBox::from_id_salt(("layer", r.key)).width(190.0).height(420.0).selected_text(self.label(id)).show_ui(ui, |ui| {
            ui.set_min_width(300.0);
            if let Some(g) = self.guess(r) {
                ui.weak("Going by the shapes");
                for (i, p) in g.picks.iter().enumerate() {
                    let text = format!("{}. {}", i + 1, self.label(&p.id));
                    ui.selectable_value(id, p.id.clone(), text).on_hover_text(&p.why);
                }
                ui.separator();
                ui.weak("All layers");
            }
            ui.selectable_value(id, None, "Not in the stack");
            for (i, n) in &self.choices {
                ui.selectable_value(id, Some(i.clone()), n);
            }
        });
        *id != before
    }

    /// Settings of the added layers.
    fn editor(&mut self, ui: &mut egui::Ui, t: &Tech) {
        ui.label("An added layer is computed from other layers. It can lie anywhere in the stack, or only be drawn in the top view.");
        ui.horizontal(|ui| {
            if ui.button("+ Add layer").clicked() {
                self.add();
            }
        });
        let mut pick = None;
        ui.horizontal_wrapped(|ui| {
            for l in &self.added {
                let on = self.sel == Some(Sel::Added(l.id.clone()));
                let (q, _) = ui.allocate_exact_size(Vec2::new(12.0, 18.0), Sense::hover());
                ui.painter().rect_filled(q.shrink2(Vec2::new(0.0, 3.0)), 3.0, rgb(parse_color(&l.color).unwrap_or([128; 3])));
                if ui.selectable_label(on, &l.name).clicked() {
                    pick = Some(l.id.clone());
                }
                ui.add_space(8.0);
            }
        });
        if let Some(id) = pick {
            self.select(Sel::Added(id));
        }
        let at = self.added.iter().position(|l| self.sel == Some(Sel::Added(l.id.clone())));
        let Some(k) = at else {
            ui.separator();
            ui.weak(if self.added.is_empty() { "No layers added yet." } else { "Select one to change it." });
            return;
        };
        ui.separator();
        // Layers for the formula: those of the stack, device regions included, and the rest by number.
        let me = self.added[k].id.clone();
        let mut from: Vec<(String, String)> = t.layers.iter().filter(|l| l.id != me && l.kind != Kind::Marker || (l.formula.is_some() && l.id != me)).map(|l| (l.id.clone(), l.name.clone())).collect();
        from.reverse();
        from.extend(self.rows.iter().filter(|r| r.id.is_none()).map(|r| (key_name(r.key), format!("GDS {} {}", key_name(r.key), r.name))));
        let mut anchors: Vec<(String, String)> = t.layers.iter().filter(|l| l.id != me && !l.kind.flat()).map(|l| (l.id.clone(), l.name.clone())).collect();
        anchors.reverse();
        anchors.push((SILICON.into(), "Silicon surface".into()));
        let drawn: Vec<String> = self.rows.iter().filter_map(|r| r.id.clone()).collect();
        let used = used_colors(t);
        let (mut delete, mut reset) = (false, false);
        let l = &mut self.added[k];
        let mut moved = false;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            egui::Grid::new("added").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
                ui.label("Name");
                ui.add(egui::TextEdit::singleline(&mut l.name).desired_width(220.0));
                ui.end_row();

                ui.label("Shapes").on_hover_text("Read from top to bottom: each line works on the result so far");
                ui.vertical(|ui| {
                    let f = l.formula.get_or_insert_with(|| Formula::of(""));
                    ui.horizontal(|ui| {
                        if !f.steps.is_empty() {
                            ui.add_space(78.0);
                        }
                        moved |= combo(ui, "first", &mut f.first, &from);
                    });
                    let mut drop = None;
                    for (i, (op, of)) in f.steps.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt(("op", i)).width(70.0).selected_text(op.word().to_uppercase()).show_ui(ui, |ui| {
                                for (o, _, text) in OPS {
                                    moved |= ui.selectable_value(op, o, text).changed();
                                }
                            });
                            moved |= combo(ui, ("of", i), of, &from);
                            if ui.small_button("×").on_hover_text("Remove this step").clicked() {
                                drop = Some(i);
                            }
                        });
                    }
                    if let Some(i) = drop {
                        f.steps.remove(i);
                        moved = true;
                    }
                    ui.horizontal(|ui| {
                        for (o, w, text) in OPS {
                            if ui.small_button(format!("+ {}", w.to_uppercase())).on_hover_text(text).clicked() {
                                let free = |x: &&(String, String)| !f.operands().any(|o| *o == x.0);
                                let free = from.iter().filter(|x| drawn.contains(&x.0)).find(free).or(from.iter().find(free)).or(from.first());
                                if let Some(x) = free {
                                    f.steps.push((o, x.0.clone()));
                                    moved = true;
                                }
                            }
                        }
                    });
                    ui.weak(f.to_string());
                });
                ui.end_row();

                ui.label("Drawn in");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut l.kind, Kind::Custom, "All views");
                    ui.selectable_value(&mut l.kind, Kind::Marker, "Top view only");
                });
                ui.end_row();

                if l.kind == Kind::Custom {
                    ui.label("Position");
                    ui.horizontal(|ui| {
                        let p = l.place.get_or_insert(Place { side: Side::Above, of: SILICON.into() });
                        let word = |s| match s {
                            Side::Above => "On top of",
                            Side::Level => "Level with",
                            Side::Below => "Under",
                        };
                        egui::ComboBox::from_id_salt("side").width(90.0).selected_text(word(p.side)).show_ui(ui, |ui| {
                            for s in [Side::Above, Side::Level, Side::Below] {
                                ui.selectable_value(&mut p.side, s, word(s));
                            }
                        });
                        combo(ui, "anchor", &mut p.of, &anchors);
                    });
                    ui.end_row();
                    ui.label("Thickness");
                    ui.add(egui::DragValue::new(&mut l.thickness).range(0.001..=100.0).speed(0.005).max_decimals(4).suffix(" µm"));
                    ui.end_row();
                }

                ui.label("Colour");
                ui.horizontal(|ui| {
                    let mut c = parse_color(&l.color).unwrap_or([128; 3]);
                    if swatch(ui, "added", &mut c, &used) {
                        l.color = hex(c);
                    }
                    if ui.small_button("Next free colour").on_hover_text("The one that differs most from all colours in use").clicked() {
                        let taken: Vec<[u8; 3]> = used.iter().map(|u| u.0).collect();
                        l.color = hex(distinct(&taken));
                    }
                });
                ui.end_row();
                ui.label("Opacity").on_hover_text("In the 3D view with Translucent switched on, and of a layer that is only drawn in the top view");
                let v = if l.kind == Kind::Marker { &mut l.opacity } else { l.glass.get_or_insert(Kind::Custom.glass()) };
                ui.add(egui::Slider::new(v, 0.05..=1.0).custom_formatter(|v, _| format!("{:.0} %", v * 100.0)));
                ui.end_row();
            });
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                reset = ui.button("Default settings").clicked();
                delete = ui.button("Delete layer").clicked();
            });
        });
        if moved {
            // Look where the new shapes are.
            (self.center, self.place) = (None, 0);
        }
        if delete || reset {
            let old = self.added.remove(k);
            if reset {
                if let Ok(t) = self.candidate() {
                    self.added.insert(k, Layer { id: old.id, name: old.name, ..t.new_custom() });
                }
            }
            (self.center, self.place) = (None, 0);
        }
    }

    /// The selected layer in the top view and in a cut, with its other possible meanings.
    fn preview(&mut self, ui: &mut egui::Ui, tech: Option<&Tech>) {
        self.poll(ui.ctx());
        let whole = self.cropper().extent();
        let t = tech.unwrap_or(&self.base).clone();
        let row = match &self.sel {
            Some(Sel::Gds(k)) => self.rows.iter().position(|r| r.key == *k),
            _ => None,
        };
        let name = match (&self.sel, row) {
            (_, Some(r)) => format!("{}  {}", key_name(self.rows[r].key), self.label(&self.rows[r].id)),
            (Some(Sel::Added(i)), _) => t.index(i).map(|i| t.layers[i].name.clone()).unwrap_or_default(),
            _ => "Nothing selected".into(),
        };
        let places = row.and_then(|r| self.guess(&self.rows[r])).map(|g| g.places.clone()).filter(|p| !p.is_empty()).or(self.shown.as_ref().map(|s| s.0.places.clone())).unwrap_or_default();
        ui.horizontal(|ui| {
            ui.strong(name);
            if self.job.is_some() {
                ui.spinner();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Whole cell").clicked() {
                    let e = whole;
                    self.center = Some(e.center());
                    self.width = e.w().max(e.h()) * 1.05;
                }
                // How much of the layout is shown, and has to be worked out.
                let dbu = self.lib.dbu_um;
                let max = whole.w().max(whole.h()).max(1.0 / dbu) * 2.0 * dbu;
                ui.menu_button(format!("{} wide", length_label(sig(self.width * dbu))), |ui| {
                    ui.weak("Only this area is processed,\nso a small one is fast");
                    for um in [2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0] {
                        if um < max && ui.button(length_label(um)).clicked() {
                            self.width = um / dbu;
                            ui.close();
                        }
                    }
                    let mut um = self.width * dbu;
                    if ui.add(egui::DragValue::new(&mut um).range(0.2..=max).speed(self.width * dbu * 0.02).max_decimals(2).suffix(" µm")).changed() {
                        self.width = um / dbu;
                    }
                })
                .response
                .on_hover_text("Size of the previewed area. The wheel over the picture changes it, too");
                if ui.add_enabled(places.len() > 1, egui::Button::new("Next place").small()).on_hover_text("Another place where this layer has shapes").clicked() {
                    self.place = (self.place + 1) % places.len();
                    self.center = Some(places[self.place]);
                }
            });
        });
        // Room for the candidates below the pictures.
        let list = match row.and_then(|r| self.guess(&self.rows[r])) {
            Some(g) => 34.0 + 40.0 * g.picks.len() as f32,
            None => 24.0,
        };
        let h = (ui.available_height() - list).max(240.0);
        let w = ui.available_width();
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h * 0.62), Sense::click_and_drag());
        let (cut, over) = ui.allocate_exact_size(Vec2::new(w, h * 0.38 - 12.0), Sense::hover());
        if let Some(t) = tech {
            self.request(ui.ctx(), t, rect);
        }
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 0.0, rgb(BG));
        if let Some((s, tex)) = &self.shown {
            let dbu = s.scene.dbu();
            let c = self.center.unwrap_or(s.region.center());
            let scale = rect.width() as f64 / self.width;
            let at = |x: f64, y: f64| Pos2::new(rect.center().x + ((x - c.0) * scale) as f32, rect.center().y - ((y - c.1) * scale) as f32);
            let r = s.region;
            p.image(tex.id(), egui::Rect::from_two_pos(at(r.x0, r.y0), at(r.x1, r.y1)), egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
            let y = at(0.0, r.center().1).y;
            p.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(1.0, CUT.gamma_multiply(0.7)));
            let um = nice(self.width * dbu * 0.2);
            let l = (um / dbu * scale) as f32;
            let q = rect.left_bottom() + Vec2::new(10.0, -10.0);
            p.line_segment([q, q + Vec2::new(l, 0.0)], Stroke::new(2.0, Color32::WHITE));
            p.text(q + Vec2::new(l + 6.0, 0.0), Align2::LEFT_CENTER, length_label(um), FontId::proportional(11.0), Color32::WHITE);
            if !s.any && self.job.is_none() && s.layer.is_some() {
                p.text(rect.center_top() + Vec2::new(0.0, 14.0), Align2::CENTER_TOP, "No shapes in this cell", FontId::proportional(13.0), POOR);
            }
            if let Some(n) = s.scene.notes.iter().find(|n| n.contains("ransistors")) {
                p.text(rect.left_top() + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, format!("{n} Zoom in to see them."), FontId::proportional(11.0), FAIR);
            }
            // The cut, in the colours of the stack.
            let q = ui.painter_at(cut);
            let sc = &s.scene;
            let z = (s.z.0, s.z.1 + (s.z.1 - s.z.0) * 0.05);
            let solo = s.layer.filter(|&l| !sc.tech.layers[l].kind.flat());
            paint_section(&q, cut, sc, &s.section, z, |l| {
                let c = sc.rgb3(l);
                if solo.is_some_and(|s| s != l) { mix(BG, c, 0.4) } else { c }
            });
            if let Some(m) = over.hover_pos() {
                let u = (m.x - cut.left()) as f64 / cut.width() as f64 * s.section.length;
                let v = z.0 + (cut.bottom() - m.y) as f64 / cut.height() as f64 * (z.1 - z.0);
                crate::tag(&q, cut.right_top() + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP, s.section.name_at(&sc.tech, u, v));
            }
            if resp.dragged() {
                let m = resp.drag_delta();
                self.center = Some((c.0 - m.x as f64 / scale, c.1 + m.y as f64 / scale));
            }
            if let Some(m) = resp.hover_pos() {
                let z = ui.input(|i| i.smooth_scroll_delta().y as f64 * 0.004 + (i.zoom_delta() as f64).ln());
                if z != 0.0 {
                    let e = whole;
                    let w = (self.width * (-z).exp()).clamp(0.2 / dbu, e.w().max(e.h()).max(1.0 / dbu) * 2.0);
                    // The point under the pointer stays where it is.
                    let (dx, dy) = ((m.x - rect.center().x) as f64, (rect.center().y - m.y) as f64);
                    let k = 1.0 / scale - w / rect.width() as f64;
                    self.center = Some((c.0 + dx * k, c.1 + dy * k));
                    self.width = w;
                }
            }
        }
        // What else this layer could be.
        if let Some(r) = row {
            let Some(g) = self.rows[r].guess.map(|g| self.guesses[g].clone()) else { return };
            ui.add_space(4.0);
            ui.weak(format!("{}. Going by the shapes it could be:", g.look));
            egui::ScrollArea::vertical().id_salt("picks").auto_shrink([false, true]).show(ui, |ui| {
                for p in &g.picks {
                    ui.horizontal(|ui| {
                        if ui.radio(self.rows[r].id == p.id, self.label(&p.id)).on_hover_text("Set or confirm this. The layers that are only guessed are then guessed again").clicked() {
                            self.set(r, p.id.clone());
                        }
                        let (t, c) = match p.sure {
                            Sure::High => ("sure", GOOD),
                            Sure::Medium => ("likely", FAIR),
                            Sure::Low => ("possible", Color32::from_gray(140)),
                        };
                        ui.colored_label(c, egui::RichText::new(t).small());
                    });
                    ui.horizontal(|ui| {
                        ui.add_space(22.0);
                        ui.add(egui::Label::new(egui::RichText::new(&p.why).small().weak()).truncate());
                    });
                }
            });
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.job else { return };
        match rx.try_recv() {
            Ok(Ok(None)) => (self.asked, self.job) = (String::new(), None),
            Ok(Ok(Some(s))) => {
                self.center.get_or_insert(s.region.center());
                let tex = ctx.load_texture("mapper", s.image.clone(), egui::TextureOptions::LINEAR);
                (self.shown, self.job, self.error) = (Some((s, tex)), None, None);
            }
            Ok(Err(e)) => (self.error, self.job) = (Some(e), None),
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(_) => (self.error, self.job) = (Some("the preview stopped unexpectedly".into()), None),
        }
    }

    /// Finds the shapes in a window; made once.
    fn cropper(&mut self) -> Arc<Cropper> {
        self.crop.get_or_insert_with(|| Arc::new(Cropper::new(self.lib.clone(), self.top))).clone()
    }

    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    /// Draws the preview again in the background when something changed.
    fn request(&mut self, ctx: &egui::Context, t: &Tech, rect: egui::Rect) {
        let mut t = t.clone();
        t.add_markers(&self.lib, false, &self.names);
        let px = (rect.width().round() as usize, rect.height().round() as usize);
        if px.0 < 16 || px.1 < 16 {
            return;
        }
        let layer = match &self.sel {
            Some(Sel::Gds(k)) => t.lookup(*k),
            Some(Sel::Added(i)) => t.index(i),
            None => None,
        };
        // The scene depends on which layers there are and where their shapes come from.
        let built = t.layers.iter().map(|l| format!("{} {:?} {} {}", l.id, l.kind, l.gds.join(","), l.formula.as_ref().map(|f| f.to_string()).unwrap_or_default())).collect::<Vec<_>>().join(";");
        let style = t.layers.iter().map(|l| format!("{}{}{:?}{}", l.color, l.thickness, l.place, l.opacity)).collect::<String>();
        let asked = format!("{built}{style}{:?}{:?}{}{px:?}", layer, self.center, self.width);
        let doing = format!("{built}{layer:?}");
        if self.job.is_some() {
            // Another choice makes the running work useless.
            if doing != self.doing {
                self.stop.store(true, Relaxed);
            }
            return;
        }
        if asked == self.asked {
            return;
        }
        (self.asked, self.doing, self.stop) = (asked, doing, Default::default());
        let (tx, rx) = channel();
        let old = self.shown.as_ref().filter(|s| s.0.built == built).map(|s| (s.0.scene.clone(), s.0.window, s.0.places.clone(), s.0.layer));
        let (crop, ctx) = (self.cropper(), ctx.clone());
        let job = Job { crop, tech: t, built, old, layer, center: self.center, width: self.width, px, stop: self.stop.clone() };
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.draw()));
            let _ = tx.send(r.map_err(|_| "the preview could not be drawn".to_string()));
            ctx.request_repaint();
        });
        self.job = Some(rx);
    }
}

/// What to draw.
struct Job {
    crop: Arc<Cropper>,
    tech: Tech,
    built: String,
    /// The last preview, if its shapes still hold.
    old: Option<(Arc<Scene>, Rect, Vec<(f64, f64)>, Option<usize>)>,
    layer: Option<usize>,
    center: Option<(f64, f64)>,
    width: f64,
    px: (usize, usize),
    stop: Arc<AtomicBool>,
}

/// Points in a window that is cut out. Wider views use the whole layout.
const WINDOW: usize = 600_000;

impl Job {
    /// The part of the layout around `r`, as a scene, and where it is valid.
    fn scene(&self, r: &Rect) -> Option<(Scene, Rect)> {
        let want = |k: LayerKey| self.tech.lookup(k).is_some();
        // With some space around it, so that small moves need no new scene.
        for m in [1.0, 0.1] {
            let w = Rect::new(r.x0 - m * r.w(), r.y0 - m * r.h(), r.x1 + m * r.w(), r.y1 + m * r.h());
            if let Some(lib) = self.crop.cut(&w, &want, WINDOW) {
                return Some((self.crop.build(&lib, &self.tech, &w, &self.stop, QUICK)?, w));
            }
        }
        let all = 1e12;
        Some((Scene::build_until(&self.crop.lib, self.tech.clone(), self.crop.top, &self.stop, QUICK, None)?, Rect::new(-all, -all, all, all)))
    }

    /// `None` after `stop` was set.
    fn draw(self) -> Option<Shown> {
        let (px, layer, t) = (self.px, self.layer, &self.tech);
        let h = self.width * px.1 as f64 / px.0 as f64;
        let around = |c: (f64, f64)| Rect::new(c.0 - self.width / 2.0, c.1 - h / 2.0, c.0 + self.width / 2.0, c.1 + h / 2.0);
        let has = |sc: &Scene| layer.is_some_and(|l| sc.solids.iter().enumerate().any(|(i, s)| s.layer == l && sc.top_cell().mask >> i & 1 == 1));
        let keys = |l: &Layer| l.gds.iter().filter_map(|g| parse_key(g)).collect::<Vec<LayerKey>>();
        let mut made = None;
        let places = match (&self.old, layer) {
            (Some(o), l) if o.3 == l => o.2.clone(),
            (_, None) => vec![],
            (_, Some(l)) => match &t.layers[l].formula {
                None => self.crop.places(&keys(&t.layers[l]), 12),
                // Where the formula leaves something shows only when it is worked out.
                Some(f) => {
                    let of = |id: &String| t.index(id).map_or(parse_key(id).into_iter().collect(), |i| keys(&t.layers[i]));
                    let mut k: Vec<LayerKey> = f.operands().flat_map(of).collect();
                    if k.is_empty() {
                        k = t.layers.iter().filter(|l| matches!(l.kind, Kind::Active | Kind::Poly)).flat_map(keys).collect();
                    }
                    let mut v = vec![];
                    for c in self.crop.places(&k, 12) {
                        let s = self.scene(&around(c))?;
                        if has(&s.0) {
                            v.push(c);
                            made.get_or_insert(s);
                        }
                    }
                    v
                }
            },
        };
        let region = around(self.center.or(places.first().copied()).unwrap_or(self.crop.extent().center()));
        let holds = |w: &Rect| w.x0 <= region.x0 && w.y0 <= region.y0 && w.x1 >= region.x1 && w.y1 >= region.y1;
        let (scene, window) = match (made.filter(|m| holds(&m.1)), &self.old) {
            (Some(m), _) => m,
            (None, Some(o)) if holds(&o.1) => {
                let mut s = (*o.0).clone();
                let bare = s.tech.bare_active.take();
                s.tech = Tech { bare_active: bare, ..t.clone() };
                s.restack();
                (s, o.1)
            }
            _ => self.scene(&region)?,
        };
        let any = !places.is_empty() || has(&scene);
        let solid = layer.and_then(|l| scene.solids.iter().position(|s| s.layer == l));
        // Everything faint, then the selected layer over it.
        let bit = solid.map_or(0, |s| 1u64 << s);
        let o = cpu2d::Opts2d { width: px.0, height: px.1, region: Some(region), background: BG, mask: scene.visible_mask(true) & !bit, min_px: 1.0, decorations: false, pins: false };
        let mut img = cpu2d::render(&scene, &o);
        if let (Some(l), true) = (layer, bit != 0) {
            let view = cpu2d::frame(&region, px.0, px.1, 0.0);
            let cov = cpu2d::coverage(&scene, &view, px.0, px.1, bit, 1.0);
            let c = scene.tech.rgb(l);
            for (p, a) in img.px.iter_mut().zip(cov) {
                *p = mix(mix(BG, *p, 0.45), c, a.clamp(0.0, 1.0) * 0.92);
            }
        }
        let y = region.center().1;
        let mask = scene.visible_mask(false);
        let section = section::cut(&scene, (region.x0, y), (region.x1, y), mask, Some(px.0 as f64 / self.width));
        // Heights of the whole stack, so that the scale stays when the view moves.
        let used = self.crop.lib.layer_counts();
        let mut z = (-scene.tech.sti(), 0.1f64);
        for (_, s) in scene.solids.iter().enumerate().filter(|(i, s)| mask >> i & 1 == 1 && s.z1 > s.z0) {
            let l = &scene.tech.layers[s.layer];
            if l.formula.is_some() || keys(l).iter().any(|k| used.contains_key(k)) {
                z = (z.0.min(s.z0), z.1.max(s.z1));
            }
        }
        z.0 -= scene.tech.substrate;
        let image = egui::ColorImage::from_rgb(px_size(px), &img.px.iter().flatten().copied().collect::<Vec<u8>>());
        Some(Shown { scene: Arc::new(scene), window, z, built: self.built, layer, any, region, image, section, places })
    }
}
fn px_size(px: (usize, usize)) -> [usize; 2] {
    [px.0, px.1]
}

/// Two significant digits.
fn sig(v: f64) -> f64 {
    let k = 10f64.powf(v.max(1e-9).log10().floor() - 1.0);
    (v / k).round() * k
}

/// A readable name for a generic id that no stack at hand has.
fn title(id: &str) -> String {
    for (p, n) in [("met", "Metal"), ("via", "Via"), ("mim", "MiM plate")] {
        if let Some(k) = id.strip_prefix(p).filter(|k| k.parse::<u32>().is_ok()) {
            return format!("{n} {k}");
        }
    }
    id.into()
}

fn combo(ui: &mut egui::Ui, salt: impl std::hash::Hash + std::fmt::Debug, id: &mut String, list: &[(String, String)]) -> bool {
    let before = id.clone();
    let now = list.iter().find(|c| c.0 == *id).map_or(id.as_str(), |c| &c.1).to_string();
    egui::ComboBox::from_id_salt(salt).width(200.0).height(420.0).selected_text(now).show_ui(ui, |ui| {
        for (i, n) in list {
            ui.selectable_value(id, i.clone(), n);
        }
    });
    *id != before
}

/// Colours in use and by which layer.
pub fn used_colors(t: &Tech) -> Vec<([u8; 3], String)> {
    let own = |l: &&Layer| l.kind != Kind::Marker || l.formula.is_some();
    t.layers.iter().filter(own).filter_map(|l| Some((parse_color(&l.color)?, l.name.clone()))).collect()
}

/// A colour button that opens a chart of colours. Those in use carry a dot.
pub fn swatch(ui: &mut egui::Ui, salt: impl std::hash::Hash + std::fmt::Debug, c: &mut [u8; 3], used: &[([u8; 3], String)]) -> bool {
    let before = *c;
    ui.push_id(salt, |ui| {
        let b = egui::Button::new("").fill(rgb(*c)).min_size(Vec2::new(24.0, 18.0)).stroke(Stroke::new(1.0, Color32::from_gray(90)));
        let menu = egui::containers::menu::MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        egui::containers::menu::MenuButton::from_button(b).config(menu).ui(ui, |ui| {
            ui.spacing_mut().item_spacing = Vec2::splat(3.0);
            let all = swatches();
            // Every colour in use marks the swatch closest to it.
            let far = |a: &[u8; 3], b: &[u8; 3]| (0..3).map(|k| (a[k] as i32 - b[k] as i32).pow(2)).sum::<i32>();
            let mut marks: HashMap<[u8; 3], Vec<&str>> = HashMap::new();
            for u in used {
                marks.entry(*all.iter().min_by_key(|s| far(s, &u.0)).unwrap()).or_default().push(&u.1);
            }
            // One column per hue, greys first.
            for tone in 0..8 {
                ui.horizontal(|ui| {
                    for s in all.iter().skip(tone).step_by(8) {
                        let (r, resp) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::click());
                        ui.painter().rect_filled(r, 3.0, rgb(*s));
                        if let Some(u) = marks.get(s) {
                            let ink = if s.iter().map(|v| *v as u32).sum::<u32>() > 380 { Color32::BLACK } else { Color32::WHITE };
                            ui.painter().circle_filled(r.center(), 3.0, ink);
                            resp.clone().on_hover_text(format!("Used by {}, or close to it", u.join(", ")));
                        }
                        if *s == *c || resp.hovered() {
                            ui.painter().rect_stroke(r, 3.0, Stroke::new(2.0, Color32::WHITE), egui::StrokeKind::Inside);
                        }
                        if resp.clicked() {
                            *c = *s;
                            ui.close();
                        }
                    }
                });
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Next free colour").clicked() {
                    *c = distinct(&used.iter().map(|u| u.0).collect::<Vec<_>>());
                    ui.close();
                }
                ui.label("Any colour");
                ui.color_edit_button_srgb(c);
            });
        });
    });
    *c != before
}

#[cfg(test)]
mod tests {
    use super::*;
    use litho_core::session::OpenOpts;

    fn mapper() -> Mapper {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/examples/uart_top.gds");
        let s = Session::open(std::path::Path::new(file), &OpenOpts::default()).unwrap();
        Mapper::new(&s)
    }
    fn row(m: &Mapper, key: LayerKey) -> usize {
        m.rows.iter().position(|r| r.key == key).unwrap()
    }
    fn id(m: &Mapper, key: LayerKey) -> &str {
        m.rows[row(m, key)].id.as_deref().unwrap_or("-")
    }

    #[test]
    fn guessed_rows_follow_a_choice() {
        let mut m = mapper();
        // As if the file came from an unknown process.
        m.origin = Origin::Shapes;
        for i in 0..m.rows.len() {
            m.rows[i].id = m.guess(&m.rows[i]).and_then(|g| g.best().id.clone());
        }
        assert_eq!((id(&m, (67, 20)), id(&m, (68, 20)), id(&m, (68, 44))), ("met1", "met2", "via2"));
        // A choice that was made by hand stays, also when later ones say otherwise.
        let (poly, li) = (row(&m, (66, 20)), row(&m, (67, 20)));
        m.set(poly, Some("poly".into()));
        m.set(li, Some("li".into()));
        assert_eq!((id(&m, (67, 44)), id(&m, (68, 20)), id(&m, (68, 44)), id(&m, (72, 20))), ("mcon", "met1", "via1", "met5"));
        let met1 = row(&m, (68, 20));
        assert!(m.rows[met1].by == By::Follows((67, 20)) && m.rows[poly].by == By::User);
        assert_eq!(m.verdict(&m.rows[met1]).0, "updated");
        assert!(m.twins(&m.rows[met1]).is_empty());
        // Two layers may share a place; both are marked.
        let top = row(&m, (72, 20));
        m.set(top, Some("met1".into()));
        m.set(met1, Some("met1".into()));
        assert_eq!((m.twins(&m.rows[met1]), m.twins(&m.rows[top])), (vec!["72/20".to_string()], vec!["68/20".to_string()]));
    }

    /// The preview handles the shapes around the viewed area only, whatever is chosen.
    #[test]
    fn previews_are_small() {
        let mut m = mapper();
        let crop = m.cropper();
        let total: f64 = Scene::build(&m.lib, m.base.clone(), m.top).top_cell().flat;
        for i in 0..m.rows.len() {
            for id in ["active", "poly", "met1"] {
                let was = m.rows[i].id.replace(id.into());
                let Ok(tech) = m.candidate() else { panic!("{id}") };
                m.rows[i].id = was;
                let layer = tech.lookup(m.rows[i].key);
                let job = Job { crop: crop.clone(), tech, built: String::new(), old: None, layer, center: None, width: m.width, px: (300, 200), stop: Default::default() };
                let s = job.draw().unwrap();
                assert!(s.any && !s.places.is_empty(), "{}", key_name(m.rows[i].key));
                assert!(s.scene.top_cell().flat < total / 20.0);
                assert!(s.image.pixels().iter().any(|p| *p != s.image.pixels()[0]));
            }
        }
        // A stopped job returns nothing.
        let job = Job { crop, tech: m.base.clone(), built: String::new(), old: None, layer: None, center: None, width: m.width, px: (300, 200), stop: Arc::new(AtomicBool::new(true)) };
        assert!(job.draw().is_none());
    }

    #[test]
    fn known_rows_stay() {
        let mut m = mapper();
        let before: Vec<_> = m.rows.iter().map(|r| r.id.clone()).collect();
        let r = row(&m, (69, 20));
        m.set(r, Some("met4".into()));
        for (i, b) in before.iter().enumerate().filter(|b| b.0 != r) {
            assert_eq!(&m.rows[i].id, b, "{}", key_name(m.rows[i].key));
        }
    }
}
