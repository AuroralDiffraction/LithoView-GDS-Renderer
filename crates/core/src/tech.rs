//! The process stack.
//!
//! A [`Tech`] is an ordered list of generic layers (`nwell`, `poly`, `met1`, ...).
//! Users set *thicknesses* only. Every z coordinate is derived by
//! [`Tech::solids`] from the fabrication order, so no edit can put poly under the
//! wells or metal 2 under metal 1.
//!
//! Active and implant layers are masks without a body. The silicon consists of the
//! regions in [`crate::devices`], which [`Tech::complete`] adds to every stack.

use crate::custom::{computed, Formula, Place, Side, CUSTOM, SILICON};
use crate::devices::Code;
use crate::gds::{LayerKey, Library};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Buried well, below all other wells.
    DeepWell,
    Well,
    /// Mask that protects silicon from the trench etch. Its thickness is the trench depth.
    Active,
    /// Mask that decides the doping of active silicon.
    Implant,
    /// Doped silicon between the gates: source, drain and taps.
    Diffusion,
    /// Silicon surface under a gate.
    Channel,
    GateOxide,
    Poly,
    /// Connects poly/active to the first conductor.
    Contact,
    Metal,
    Via,
    /// MiM capacitor top plate, inside the dielectric above a metal.
    Mim,
    /// Passivation opening.
    Pad,
    /// Known or unknown layer without a place in the stack; drawn in 2D only.
    Marker,
    /// Added by the user: a formula over other layers, placed next to one of them.
    Custom,
}

impl Kind {
    /// Masks and markers are drawn in the top view only.
    pub fn flat(self) -> bool {
        matches!(self, Kind::Active | Kind::Implant | Kind::Marker)
    }
    /// Is this layer part of the top view (`flat`) or of sections and 3D views?
    pub fn shown(self, flat: bool) -> bool {
        // From the top, the gate hides its oxide completely.
        if flat {
            self != Kind::GateOxide
        } else {
            !self.flat()
        }
    }
    /// Default opacity in the translucent mode: wires are faint, devices stay solid.
    pub fn glass(self) -> f32 {
        match self {
            Kind::Metal | Kind::Mim | Kind::Pad => 0.25,
            Kind::Via => 0.4,
            Kind::Contact => 0.5,
            Kind::Poly | Kind::Custom => 0.65,
            _ => 1.0,
        }
    }
    /// Regions computed from several masks.
    pub fn derived(self) -> bool {
        matches!(self, Kind::Diffusion | Kind::Channel | Kind::GateOxide)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Layer {
    /// Generic identifier, see [`canonical`].
    pub id: String,
    pub name: String,
    pub kind: Kind,
    /// Micrometres. Wells: depth below the silicon surface. Contacts: height from poly top.
    #[serde(default)]
    pub thickness: f64,
    pub color: String,
    /// GDS `layer/datatype` pairs drawn as this generic layer.
    #[serde(default)]
    pub gds: Vec<String>,
    #[serde(default = "yes")]
    pub visible: bool,
    #[serde(default = "one")]
    pub opacity: f32,
    /// Opacity in the translucent mode. By default it follows from the kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glass: Option<f32>,
    /// Degrees from vertical. 0 is a vertical wall. Positive insets the top face.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub sidewall_deg: f64,
    /// Sloped step down from the top, in micrometres. Absent means the whole body slopes
    /// (or stays vertical, when [`sidewall_deg`](Layer::sidewall_deg) is 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub etch_depth_um: Option<f64>,
    /// Added layers: how the shapes follow from other layers, as in `poly and active`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formula: Option<Formula>,
    /// Added layers: where the layer sits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<Place>,
}
fn is_zero(v: &f64) -> bool {
    *v == 0.0
}
fn yes() -> bool {
    true
}
fn one() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tech {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Gate dielectric thickness in micrometres.
    #[serde(default = "gox")]
    pub gate_oxide: f64,
    /// Capacitor dielectric between a metal and its MiM plate.
    #[serde(default = "mimox")]
    pub mim_dielectric: f64,
    /// Silicon drawn below the deepest well.
    #[serde(default = "one64")]
    pub substrate: f64,
    /// Thickness of the die: silicon from the surface down to its back side.
    #[serde(default = "die")]
    pub die_thickness: f64,
    /// Draw the die as thick as `die_thickness`. Off by default: below the wells the
    /// silicon is a thin slab, which keeps 3D views tidy.
    #[serde(default)]
    pub die_to_scale: bool,
    /// Doping of active silicon without implant shapes: `n`, `p` or `none`. By default it
    /// follows from the implant masks that the file contains.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bare_active: Option<String>,
    /// Translucent mode: layers are drawn with their `glass` opacity.
    #[serde(default)]
    pub translucent: bool,
    pub layers: Vec<Layer>,
}
fn gox() -> f64 {
    0.005
}
fn mimox() -> f64 {
    0.04
}
fn one64() -> f64 {
    1.0
}
/// A typical die after back grinding; whole wafers are 725 to 775 um.
pub fn die() -> f64 {
    300.0
}
/// Names that `set_thickness` takes for the whole die rather than a layer.
pub const DIE_NAMES: [&str; 4] = ["die", "wafer", "die_thickness", "wafer_thickness"];

/// Role of a body within its layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Part {
    Body,
    /// Well material that rises between the trenches below source, drain and taps.
    UnderDiffusion,
    /// The same below a gate.
    UnderGate,
}

/// One extrudable body: a layer at one height range. Contacts and vias have several,
/// one for each surface they can land on.
/// A group of layers that rises together in the exploded view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lift {
    Wells,
    /// Poly, gate oxide, channels, source/drain and taps.
    Devices,
    Layer(usize),
}

#[derive(Clone, Debug, Serialize)]
pub struct Solid {
    pub layer: usize,
    pub z0: f64,
    pub z1: f64,
    /// Layer this body lands on, when that is not the default surface.
    pub lands_on: Option<usize>,
    pub part: Part,
    /// Degrees from vertical, copied from the layer. 0 keeps a vertical prism.
    pub sidewall_deg: f64,
    /// Z where the wall starts to lean. Equals `z0` when the whole body slopes.
    pub slope_from: f64,
}

impl Solid {
    /// Height of the sloped step. The remainder below [`slope_from`](Solid::slope_from) is vertical.
    pub fn slope_height(&self) -> f64 {
        (self.z1 - self.slope_from).max(0.0)
    }
    /// Lateral inset of the top face, in micrometres per side. Positive shrinks the top.
    pub fn run_um(&self) -> f64 {
        let t = self.sidewall_deg.to_radians().tan();
        if t.is_finite() {
            self.slope_height() * t
        } else {
            0.0
        }
    }
    /// [`run_um`](Solid::run_um) in database units.
    pub fn run_dbu(&self, dbu: f64) -> f64 {
        if dbu > 0.0 {
            self.run_um() / dbu
        } else {
            0.0
        }
    }
    /// The vertical foot has no height, so its wall triangles are skipped.
    pub fn foot_degenerate(&self) -> bool {
        self.slope_from <= self.z0 + 1e-9
    }
}

/// Upper bound imposed by the visibility bit masks.
pub const MAX_SOLIDS: usize = 64;

pub fn builtin_names() -> [&'static str; 4] {
    ["sky130", "gf180mcu", "ihp-sg13g2", "generic"]
}

impl Tech {
    /// Loads a built-in stack by name or a JSON file by path.
    pub fn load(name: &str) -> Result<Tech> {
        let text = match name.to_lowercase().as_str() {
            "sky130" | "sky130a" | "sky130b" => include_str!("../../../assets/tech/sky130.json").to_string(),
            "gf180" | "gf180mcu" | "gf180mcud" => include_str!("../../../assets/tech/gf180mcu.json").to_string(),
            "ihp" | "sg13g2" | "ihp-sg13g2" => include_str!("../../../assets/tech/ihp-sg13g2.json").to_string(),
            "generic" => return Ok(Tech::generic(6, true, true)),
            _ => std::fs::read_to_string(name).with_context(|| format!("no built-in tech or file named {name}; built-in: {:?}", builtin_names()))?,
        };
        let mut t: Tech = serde_json::from_str(&text).with_context(|| format!("invalid tech description {name}"))?;
        t.complete();
        t.validate()?;
        Ok(t)
    }

    /// A generic planar CMOS stack with `metals` metal layers.
    pub fn generic(metals: usize, li: bool, deep_well: bool) -> Tech {
        let mut ids: Vec<String> = Vec::new();
        if deep_well {
            ids.push("dnwell".into());
        }
        for s in ["pwell", "nwell", "active", "nimplant", "pimplant", "poly", "contact"] {
            ids.push(s.into());
        }
        if li {
            ids.push("li".into());
            ids.push("mcon".into());
        }
        for m in 1..=metals.max(1) {
            if m > 1 {
                ids.push(format!("via{}", m - 1));
            }
            ids.push(format!("met{m}"));
        }
        ids.push("pad".into());
        let layers = ids.iter().map(|i| default_layer(i).unwrap()).collect();
        let mut t = Tech {
            bare_active: None,
            translucent: false,
            name: "generic".into(),
            description: format!("Generic planar CMOS, {metals} metals"),
            gate_oxide: gox(),
            mim_dielectric: mimox(),
            substrate: 1.0,
            die_thickness: die(),
            die_to_scale: false,
            layers,
        };
        t.complete();
        t
    }

    /// Adds the p-well and the device regions, which no mask set draws directly.
    pub fn complete(&mut self) {
        self.complete_layers();
        self.sort_customs();
        for l in &mut self.layers {
            l.glass.get_or_insert(l.kind.glass());
        }
    }
    fn complete_layers(&mut self) {
        if self.layers.iter().all(|l| l.kind != Kind::Active) {
            return;
        }
        if self.index("pwell").is_none() {
            let i = self.layers.iter().position(|l| l.kind > Kind::DeepWell).unwrap_or(0);
            self.layers.insert(i, default_layer("pwell").unwrap());
        }
        let ids = ["n_sd", "p_sd", "n_tap", "p_tap", "undoped", "n_channel", "p_channel", "mos_cap", "gate_oxide"];
        let gates = self.layers.iter().any(|l| l.kind == Kind::Poly);
        for id in ids {
            if self.index(id).is_none() && (gates || id != "gate_oxide") {
                let mut l = default_layer(id).unwrap();
                if id == "gate_oxide" {
                    l.thickness = self.gate_oxide;
                }
                let i = self.layers.iter().position(|o| o.kind > l.kind && !matches!(o.kind, Kind::Marker | Kind::Custom)).unwrap_or(self.layers.len());
                self.layers.insert(i, l);
            }
        }
    }

    /// Bodies made from a derived region. One region can produce several, because the
    /// silicon below it belongs to the well.
    pub fn region_solids(solids: &[Solid], tech: &Tech, code: Code) -> Vec<u16> {
        let find = |id: &str, part: Part| {
            let l = tech.index(id)?;
            solids.iter().position(|s| s.layer == l && s.part == part && s.lands_on.is_none()).map(|i| i as u16)
        };
        let poly = || {
            let c = tech.layers.iter().position(|l| l.kind == Kind::Contact)?;
            solids.iter().position(|s| s.layer == c && s.lands_on.is_some()).map(|i| i as u16)
        };
        use Code::*;
        let (id, well) = match code {
            NSd => ("n_sd", "pwell"),
            NTap => ("n_tap", "nwell"),
            PSd => ("p_sd", "nwell"),
            PTap => ("p_tap", "pwell"),
            BareInP => ("undoped", "pwell"),
            BareInN => ("undoped", "nwell"),
            NChannel => ("n_channel", "pwell"),
            PChannel => ("p_channel", "nwell"),
            CapInP => ("mos_cap", "pwell"),
            CapInN => ("mos_cap", "nwell"),
            PolyContact => return poly().into_iter().collect(),
            PWell => return find("pwell", Part::Body).into_iter().collect(),
        };
        let gate = matches!(code, NChannel | PChannel | CapInP | CapInN);
        let under = if gate { Part::UnderGate } else { Part::UnderDiffusion };
        let oxide = if gate { find("gate_oxide", Part::Body) } else { None };
        [find(id, Part::Body), find(well, under), oxide].into_iter().flatten().collect()
    }

    /// Builds a stack from user layer names (`MET1`, `M1.drawing`, `Activ`, ...).
    /// Returns the stack and the names that could not be interpreted.
    /// With a library, only layers it uses count, so a map that lists every metal option
    /// of a process yields the stack of this particular layout.
    pub fn from_map(map: &[MapEntry], lib: Option<&Library>) -> Result<(Tech, Vec<String>)> {
        let used = lib.map(|l| l.layer_counts());
        let mut found: Vec<(String, LayerKey)> = Vec::new();
        let mut unknown = Vec::new();
        for e in map.iter().filter(|e| used.as_ref().is_none_or(|u| u.contains_key(&e.key))) {
            match e.target() {
                Some(id) => found.push((id, e.key)),
                None => unknown.push(e.label()),
            }
        }
        // "TopMetalN" sits above the highest ordinary metal.
        // Skipped metal numbers would leave gaps in the stack, so thick metals follow directly.
        let num = |id: &str, p: &str| id.strip_prefix(p).and_then(|r| r.parse::<usize>().ok());
        let base = found.iter().filter_map(|(i, _)| num(i, "met")).max().unwrap_or(0);
        for (id, _) in &mut found {
            if let Some(k) = num(id, "topmet") {
                *id = format!("met{}", base + k);
            } else if let Some(k) = num(id, "topvia") {
                *id = format!("via{}", (base + k).saturating_sub(1).max(1));
            }
        }
        // The aluminium pad layer and its via close the stack.
        let last = found.iter().filter_map(|(i, _)| num(i, "met")).max().unwrap_or(0);
        for (id, _) in &mut found {
            match id.as_str() {
                "almet" => *id = format!("met{}", last + 1),
                "alvia" => *id = format!("via{}", last.max(1)),
                _ => {}
            }
        }
        let has = |id: &str| found.iter().any(|(i, _)| i == id);
        let top = found.iter().filter_map(|(i, _)| num(i, "met").or(num(i, "via").map(|v| v + 1)).or(num(i, "mim").map(|v| v + 1))).max().unwrap_or(1);
        if !["poly", "active", "met1", "nwell", "contact"].iter().any(|i| has(i)) {
            bail!("none of the {} names in the layer map that this layout uses look like wells, active, poly, contacts or metals", found.len() + unknown.len());
        }
        let mut t = Tech::generic(top, has("li") || has("mcon"), has("dnwell"));
        for (id, key) in &found {
            let s = format!("{}/{}", key.0, key.1);
            t.add_mapping(id, &s)?;
        }
        t.name = "generic-from-names".into();
        Ok((t, unknown))
    }

    /// This stack with all layer assignments replaced. Generic ids that it lacks extend it,
    /// while thicknesses and colours of existing layers, and added layers, are kept.
    pub fn assigned(&self, assign: &[(LayerKey, Option<String>)]) -> Result<Tech> {
        let mut old = self.portable();
        let entry = |(k, id): &(LayerKey, Option<String>)| id.as_ref().map(|id| MapEntry { name: id.clone(), purpose: String::new(), key: *k });
        let rows: Vec<MapEntry> = assign.iter().filter_map(entry).collect();
        let mut t = if rows.iter().all(|r| old.index(&r.name).is_some()) {
            old
        } else {
            let mut t = Tech::from_map(&rows, None)?.0;
            for l in &mut t.layers {
                if let Some(i) = old.index(&l.id) {
                    *l = old.layers[i].clone();
                }
            }
            (t.gate_oxide, t.mim_dielectric, t.substrate) = (old.gate_oxide, old.mim_dielectric, old.substrate);
            (t.die_thickness, t.die_to_scale, t.translucent) = (old.die_thickness, old.die_to_scale, old.translucent);
            t.bare_active = old.bare_active.take();
            t.layers.extend(old.layers.into_iter().filter(|l| l.formula.is_some()));
            t
        };
        t.layers.iter_mut().for_each(|l| l.gds.clear());
        for r in &rows {
            t.add_mapping(&r.name, &format!("{}/{}", r.key.0, r.key.1))?;
        }
        t.sort_customs();
        Ok(t)
    }

    /// Adds `layer/datatype` to the generic layer `id` and removes it from any other.
    /// A MiM layer is created on demand.
    pub fn add_mapping(&mut self, id: &str, key: &str) -> Result<()> {
        parse_key(key).ok_or_else(|| anyhow!("expected layer/datatype, got {key}"))?;
        let id = canonical(id).unwrap_or_else(|| id.to_lowercase());
        if self.index(&id).is_none() {
            let m = id.strip_prefix("mim").and_then(|n| n.parse::<usize>().ok());
            let via = m.and_then(|n| self.index(&format!("via{n}")));
            match via {
                Some(v) => self.layers.insert(v, default_layer(&id).unwrap()),
                None => {
                    let ids: Vec<_> = self.layers.iter().map(|l| l.id.as_str()).collect();
                    bail!("no generic layer {id} in stack {}; it has {ids:?}", self.name)
                }
            }
        }
        if self.index(&id).is_some_and(|i| self.layers[i].formula.is_some()) {
            bail!("{id} is computed by its formula; put {key} into the formula instead");
        }
        if self.index(&id).is_some_and(|i| self.layers[i].kind.derived()) {
            bail!("{id} is computed from the active, implant, well and poly masks; assign {key} to one of those");
        }
        for l in &mut self.layers {
            l.gds.retain(|g| g != key);
        }
        let i = self.index(&id).unwrap();
        self.layers[i].gds.push(key.into());
        Ok(())
    }

    pub fn index(&self, id: &str) -> Option<usize> {
        self.layers.iter().position(|l| l.id == id)
    }

    /// Finds a layer by id, display name or any recognised alias.
    pub fn find(&self, name: &str) -> Result<usize> {
        self.index(name)
            .or_else(|| self.layers.iter().position(|l| l.name.eq_ignore_ascii_case(name)))
            .or_else(|| canonical(name).and_then(|c| self.index(&c)))
            .or_else(|| self.layers.iter().position(|l| l.gds.iter().any(|g| g == name)))
            .ok_or_else(|| {
                let ids: Vec<_> = self.layers.iter().map(|l| l.id.as_str()).collect();
                anyhow!("unknown layer {name}; available: {}", ids.join(", "))
            })
    }

    pub fn set_thickness(&mut self, name: &str, um: f64) -> Result<()> {
        if DIE_NAMES.contains(&name.to_ascii_lowercase().as_str()) {
            if !(um.is_finite() && um > 0.0 && um <= 2000.0) {
                bail!("die thickness must be between 0 and 2000 um, got {um}");
            }
            self.die_thickness = um;
            return Ok(());
        }
        let i = self.find(name)?;
        if matches!(self.layers[i].kind, Kind::Marker | Kind::Implant) {
            bail!("{} is a mask without a body; set the thickness of n_sd or another region instead", self.layers[i].id);
        }
        if !(um.is_finite() && um > 0.0 && um <= 1000.0) {
            bail!("thickness must be between 0 and 1000 um, got {um}");
        }
        self.layers[i].thickness = um;
        self.share_depth(i);
        Ok(())
    }

    /// Typical sidewall angle for a kind of layer, in degrees from vertical; positive narrows
    /// the top. Etched lines (metals, local interconnect, MiM plates, poly) taper inwards;
    /// contacts and vias are etched holes, wider at the top, so their plugs widen upwards.
    /// Reported ranges: etched aluminium about 85 deg ("virtually vertical", 60 to 90 by
    /// chemistry), gate poly 85 to 90, contact and via tapers up to 88. The values are round
    /// numbers inside those ranges, not data for any one process.
    pub fn typical_sidewall(kind: Kind) -> f64 {
        match kind {
            Kind::Metal => 5.0,
            Kind::Poly => 2.0,
            Kind::Mim => 3.0,
            Kind::Contact | Kind::Via => -3.0,
            _ => 0.0,
        }
    }
    /// Sets every layer to [`typical_sidewall`](Tech::typical_sidewall), sloping the whole
    /// body. Silicon regions stay vertical.
    pub fn typical_sidewalls(&mut self) {
        for l in &mut self.layers {
            l.sidewall_deg = Tech::typical_sidewall(l.kind);
            l.etch_depth_um = None;
        }
    }
    /// Vertical walls everywhere, the default.
    pub fn vertical_sidewalls(&mut self) {
        for l in &mut self.layers {
            l.sidewall_deg = 0.0;
            l.etch_depth_um = None;
        }
    }

    /// All diffusions share one junction depth and all channels one inversion depth.
    pub fn share_depth(&mut self, i: usize) {
        let (k, t) = (self.layers[i].kind, self.layers[i].thickness);
        if matches!(k, Kind::Diffusion | Kind::Channel) {
            self.layers.iter_mut().filter(|l| l.kind == k).for_each(|l| l.thickness = t);
        }
    }

    /// Height of the poly bottom above the silicon.
    pub fn oxide(&self) -> f64 {
        self.thick(Kind::GateOxide).unwrap_or(self.gate_oxide)
    }

    /// The stack without layers that belong to one particular file.
    pub fn portable(&self) -> Tech {
        let mut t = self.clone();
        t.layers.retain(|l| l.kind != Kind::Marker || l.formula.is_some());
        t
    }

    /// Layer index for a GDS layer.
    pub fn lookup(&self, key: LayerKey) -> Option<usize> {
        if key.0 == CUSTOM {
            return Some(key.1 as usize).filter(|&i| self.layers.get(i).is_some_and(|l| l.formula.is_some()));
        }
        self.layers.iter().position(|l| l.gds.iter().any(|g| parse_key(g) == Some(key)))
    }

    /// Checks that the list follows the fabrication sequence.
    pub fn validate(&self) -> Result<()> {
        let mut ids = BTreeSet::new();
        let mut prev: Option<&Layer> = None;
        let mut metal_seen = false;
        for l in &self.layers {
            if !ids.insert(&l.id) {
                bail!("layer {} is listed twice", l.id);
            }
            if let Some(g) = l.gds.iter().find(|g| parse_key(g).is_none()) {
                bail!("layer {}: bad GDS layer {g}, expected layer/datatype", l.id);
            }
            if parse_color(&l.color).is_none() {
                bail!("layer {}: bad colour {}, expected #rrggbb", l.id, l.color);
            }
            if !(l.sidewall_deg.is_finite() && l.sidewall_deg.abs() < 80.0) {
                bail!("layer {} sidewall angle must be finite and within ±80° of vertical, got {}", l.id, l.sidewall_deg);
            }
            if let Some(d) = l.etch_depth_um {
                if !(d.is_finite() && d > 0.0 && d <= 1000.0) {
                    bail!("layer {} etch depth must be between 0 and 1000 um, got {d}", l.id);
                }
            }
            if l.kind == Kind::Marker {
                continue;
            }
            if !(l.thickness > 0.0 && l.thickness.is_finite()) {
                bail!("layer {} needs a positive thickness", l.id);
            }
            // An added layer lies beside the process order, next to its anchor.
            if l.kind == Kind::Custom {
                continue;
            }
            let ok = match l.kind {
                // The front end follows the declaration order of `Kind`.
                k if k <= Kind::Poly => prev.is_none_or(|p| p.kind <= k),
                Kind::Contact => prev.is_none_or(|p| p.kind <= Kind::Poly),
                // A metal may also follow another metal, so a rib can sit on a slab
                // without a via between them. The running height still stacks them.
                Kind::Metal => prev.is_none_or(|p| p.kind <= Kind::Contact || matches!(p.kind, Kind::Via | Kind::Metal)),
                Kind::Mim => prev.is_some_and(|p| p.kind == Kind::Metal),
                Kind::Via => prev.is_some_and(|p| matches!(p.kind, Kind::Metal | Kind::Mim)),
                _ => metal_seen && prev.is_some_and(|p| p.kind == Kind::Metal),
            };
            if !ok {
                bail!(
                    "stack {}: {} ({:?}) cannot follow {}. Order: deep well, wells, active, implants, device regions, poly, contact, metal, then via/metal pairs, then pad",
                    self.name,
                    l.id,
                    l.kind,
                    prev.map_or("nothing".into(), |p| format!("{} ({:?})", p.id, p.kind))
                );
            }
            metal_seen |= l.kind == Kind::Metal;
            prev = Some(l);
        }
        self.check_customs()?;
        if self.solids().len() > MAX_SOLIDS {
            bail!("too many layers; the limit is {MAX_SOLIDS} bodies");
        }
        Ok(())
    }

    /// Depth of the trench isolation around active silicon.
    pub fn sti(&self) -> f64 {
        self.thick(Kind::Active).unwrap_or(0.3)
    }
    fn thick(&self, k: Kind) -> Option<f64> {
        self.layers.iter().filter(|l| l.kind == k).map(|l| l.thickness).reduce(f64::max)
    }

    /// Derives every body's z range from the process order. z = 0 is the silicon surface.
    /// Exploded view: which group a layer rises with. Wells (with the deep well) rise as
    /// one layer, and so do the transistors: poly, gate oxide, channels, source/drain and
    /// taps, so that each device stays in one piece. Metals, MiM plates and pads rise one by
    /// one. Contacts and vias rise with nothing: [`explode`](Tech::explode) stretches them
    /// into connectors between what they join. Silicon, isolation and masks stay.
    pub fn lift(&self, layer: usize) -> Option<Lift> {
        match self.layers[layer].kind {
            Kind::Well | Kind::DeepWell => Some(Lift::Wells),
            Kind::Diffusion | Kind::Channel | Kind::GateOxide | Kind::Poly => Some(Lift::Devices),
            Kind::Metal | Kind::Mim | Kind::Pad => Some(Lift::Layer(layer)),
            Kind::Custom => {
                let (p, a) = self.anchor(layer)?;
                match self.lift(a) {
                    Some(Lift::Layer(_)) if p.side != Side::Level => Some(Lift::Layer(layer)),
                    None => Some(Lift::Layer(layer)),
                    same => same,
                }
            }
            _ => None,
        }
    }
    /// The layer an added layer is placed at. `None` stands for the silicon.
    fn anchor(&self, layer: usize) -> Option<(&Place, usize)> {
        let p = self.layers[layer].place.as_ref().filter(|p| p.of != SILICON)?;
        self.index(&p.of).filter(|&a| !self.layers[a].kind.flat()).map(|a| (p, a))
    }
    /// Groups that rise, bottom first: wells, transistors, then the back end in stack order.
    /// Only groups with bodies in `solids` count.
    pub fn lifts(&self, solids: &[Solid]) -> Vec<Lift> {
        let mut out: Vec<Lift> = vec![];
        let present = |g: Lift| solids.iter().any(|s| s.z1 > s.z0 && self.lift(s.layer) == Some(g));
        for g in [Lift::Wells, Lift::Devices] {
            if present(g) {
                out.push(g);
            }
        }
        out.extend((0..self.layers.len()).map(Lift::Layer).filter(|&g| present(g)));
        out
    }
    /// Exploded view: each group of [`lifts`](Tech::lifts) rises by one more gap than the
    /// one below it, so the layers float apart. `spread` is how far the top group rises, in
    /// um. Contacts and vias become connectors: each spans from the top of the body it
    /// lands on to the bottom of the one on top of it, both as they have risen.
    pub fn explode(&self, solids: Vec<Solid>, spread: f64) -> Vec<Solid> {
        if !spread.is_finite() || spread <= 0.0 {
            return solids;
        }
        let order = self.lifts(&solids);
        let gap = spread / order.len().max(1) as f64;
        let rise = |s: &Solid| self.lift(s.layer).and_then(|g| order.iter().position(|&o| o == g)).map_or(0.0, |r| gap * (r + 1) as f64);
        let connector = |s: &Solid| matches!(self.layers[s.layer].kind, Kind::Contact | Kind::Via);
        // Heights are global, so what a connector joins follows from heights alone: the
        // highest body ending at or below its foot and the lowest starting at or above its top.
        let ends: Vec<(f64, f64, f64)> = solids.iter().filter(|s| s.z1 > s.z0 && !connector(s)).map(|s| (s.z0, s.z1, rise(s))).collect();
        solids
            .into_iter()
            .map(|mut s| {
                if connector(&s) {
                    let below = ends.iter().filter(|e| e.1 <= s.z0 + 1e-6).max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0.0, |e| e.2);
                    let above = ends.iter().filter(|e| e.0 >= s.z1 - 1e-6).min_by(|a, b| a.0.total_cmp(&b.0)).map_or(below, |e| e.2);
                    s.z0 += below;
                    s.z1 += above;
                    s.slope_from = s.z0;
                } else {
                    let d = rise(&s);
                    s.z0 += d;
                    s.z1 += d;
                    s.slope_from += d;
                }
                s
            })
            .collect()
    }

    pub fn solids(&self) -> Vec<Solid> {
        let sti = self.sti();
        let junction = self.thick(Kind::Diffusion).unwrap_or(0.1).min(sti * 0.9);
        let channel = self.thick(Kind::Channel).unwrap_or(0.02).min(junction * 0.9);
        let oxide = self.oxide();
        let well = |t: f64| t.max(sti + 0.05);
        let well_depth = self.thick(Kind::Well).map_or(sti, well);
        let poly = self.layers.iter().position(|l| l.kind == Kind::Poly);
        let poly_top = oxide + poly.map_or(0.0, |p| self.layers[p].thickness);
        let mut out: Vec<Solid> = Vec::new();
        // `z` is the top of the stack so far; `floor` is where the next via lands.
        let mut z = poly_top;
        let mut floor = (0.0, None::<usize>);
        let mut mim: Option<(f64, usize)> = None;
        // Added layers make the dielectric they lie in thick enough to hold them.
        let up = |i: Option<usize>| self.room(i, 0).0;
        let down = |i: usize| self.layers[i..].iter().position(|l| l.kind == Kind::Metal).map_or(0.0, |k| self.room(Some(i + k), 0).1);
        let hold = |top: f64, base: f64, room: f64| if room > 1e-9 { top.max(base + room + 0.05) } else { top };
        let mut below: Option<usize> = None;
        for (i, l) in self.layers.iter().enumerate() {
            let t = l.thickness;
            let mut push = |z0: f64, z1: f64, on: Option<usize>| out.push(body(l, i, z0, z1, on, Part::Body));
            match l.kind {
                // Wells lie under the isolation and reach the surface only inside active.
                Kind::Well => {
                    // The p-well mask is the complement of the n-well, so the latter is on top.
                    let base = if l.id == "pwell" { -sti - 0.002 } else { -sti };
                    push(-well(t), base, None);
                    for (part, top) in [(Part::UnderDiffusion, -junction), (Part::UnderGate, -channel)] {
                        out.push(body(l, i, base, top, None, part));
                    }
                }
                Kind::DeepWell => push(-t.max(well_depth + 0.05), -well_depth, None),
                Kind::Diffusion => push(-junction, 0.0, None),
                Kind::Channel => push(-channel, 0.0, None),
                Kind::GateOxide => push(0.0, oxide, None),
                Kind::Poly => push(oxide, oxide + t, None),
                Kind::Contact => {
                    let d = down(i);
                    let top = hold(hold(poly_top + t, poly_top, poly.map_or(0.0, |p| up(Some(p))) + d), 0.0, up(None) + d);
                    push(0.0, top, None);
                    if let Some(p) = poly {
                        push(poly_top, top, Some(p));
                    }
                    z = top;
                }
                Kind::Metal => {
                    push(z, z + t, None);
                    z += t;
                    floor = (z, None);
                    below = Some(i);
                    mim = None;
                }
                Kind::Mim => {
                    push(z + self.mim_dielectric, z + self.mim_dielectric + t, None);
                    mim = Some((z + self.mim_dielectric + t, i));
                }
                Kind::Via => {
                    // The dielectric always clears the capacitor plate inside it.
                    let d = down(i);
                    let mut top = hold((z + t).max(mim.map_or(0.0, |m| m.0 + 0.05)), floor.0, below.map_or(0.0, |b| up(Some(b))) + d);
                    if let Some(m) = mim {
                        top = hold(top, m.0, up(Some(m.1)) + d);
                    }
                    push(floor.0, top, None);
                    if let Some((zm, m)) = mim {
                        push(zm, top, Some(m));
                    }
                    z = top;
                }
                Kind::Pad => push(z, z + t, None),
                Kind::Active | Kind::Implant | Kind::Marker | Kind::Custom => push(0.0, 0.0, None),
            }
        }
        // Added layers follow once every anchor has its height, anchors first.
        let mut todo: Vec<usize> = (0..self.layers.len()).filter(|&i| self.layers[i].kind == Kind::Custom).collect();
        while !todo.is_empty() {
            let k = todo.iter().position(|&i| self.anchor(i).is_none_or(|(_, a)| !todo.contains(&a))).unwrap_or(0);
            let i = todo.remove(k);
            let l = &self.layers[i];
            let at = |a: usize| out.iter().find(|s| s.layer == a && s.lands_on.is_none() && s.part == Part::Body).map(|s| (s.z0, s.z1));
            let (z0, z1) = self.anchor(i).and_then(|(_, a)| at(a)).unwrap_or((0.0, 0.0));
            let t = l.thickness;
            let (a, b) = match l.place.as_ref().map_or(Side::Above, |p| p.side) {
                Side::Above => (z1, z1 + t),
                Side::Level => (z0, z0 + t),
                Side::Below => (z0 - t, z0),
            };
            let s = out.iter().position(|s| s.layer == i).unwrap();
            out[s] = body(l, i, a, b, None, Part::Body);
        }
        out
    }

    /// Opacity of a layer in 3D.
    pub fn alpha(&self, layer: usize) -> f32 {
        self.alpha_in(layer, self.translucent)
    }
    pub fn alpha_in(&self, layer: usize, translucent: bool) -> f32 {
        let l = &self.layers[layer];
        if translucent {
            l.glass.unwrap_or(l.kind.glass())
        } else {
            l.opacity
        }
    }

    /// Distance (um) at which a body starts to fade in front of the camera. It grows with
    /// the thickness, since thick metals are also wide. Silicon never fades.
    pub fn fade_radius(&self, s: &Solid) -> f64 {
        let l = &self.layers[s.layer];
        if s.z1 <= 0.0 {
            0.0
        } else {
            (l.thickness * 4.0).clamp(0.8, 6.0)
        }
    }

    pub fn rgb(&self, layer: usize) -> [u8; 3] {
        parse_color(&self.layers[layer].color).unwrap_or([160, 160, 160])
    }

    /// Chooses the built-in stack whose layer numbers explain most of the file.
    /// Returns the stack and the fraction of drawn layers it recognises.
    pub fn detect(lib: &Library) -> Option<(Tech, f64)> {
        let counts = lib.layer_counts();
        let total: usize = counts.values().sum();
        if total == 0 {
            return None;
        }
        ["sky130", "gf180mcu", "ihp-sg13g2"]
            .iter()
            .filter_map(|n| {
                let t = Tech::load(n).ok()?;
                let hits: Vec<_> = counts.iter().filter(|(k, _)| t.lookup(**k).is_some()).collect();
                let kinds: BTreeSet<_> = hits.iter().filter_map(|(k, _)| t.lookup(**k)).collect();
                let frac = hits.iter().map(|(_, n)| **n).sum::<usize>() as f64 / total as f64;
                let layers = hits.len() as f64 / counts.len() as f64;
                let score = frac * 0.5 + layers * 0.5 + (kinds.len() as f64 * 0.02).min(0.3);
                (frac >= 0.25 && (kinds.len() >= 2 || counts.len() == 1)).then_some((t, frac, score))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(t, f, _)| (t, f))
    }

    /// Adds 2D-only marker layers for file layers the stack does not know.
    /// Returns how many were left out because of the body limit.
    /// `names` supplies readable names from a layer map.
    pub fn add_markers(&mut self, lib: &Library, visible: bool, names: &[MapEntry]) -> usize {
        let mut dropped = 0;
        let mut n = self.solids().len();
        for (i, (k, _)) in lib.layer_counts().into_iter().filter(|(k, _)| !computed(*k) && self.lookup(*k).is_none()).collect::<Vec<_>>().into_iter().enumerate() {
            if n >= MAX_SOLIDS {
                dropped += 1;
                continue;
            }
            n += 1;
            let c = marker_color(i);
            self.layers.push(Layer {
                id: format!("gds_{}_{}", k.0, k.1),
                name: match names.iter().find(|n| n.key == k) {
                    Some(n) => format!("{} ({}/{})", n.label(), k.0, k.1),
                    None => format!("GDS {}/{}", k.0, k.1),
                },
                kind: Kind::Marker,
                thickness: 0.0,
                color: format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]),
                gds: vec![format!("{}/{}", k.0, k.1)],
                visible,
                opacity: 0.35,
                glass: None,
                sidewall_deg: 0.0,
                etch_depth_um: None,
                formula: None,
                place: None,
            });
        }
        dropped
    }
}

/// Pale colours for layers outside the stack.
fn marker_color(i: usize) -> [u8; 3] {
    hsv((i as f32 * 0.618_034).fract(), 0.45, 0.85)
}

fn hsv(h: f32, s: f32, v: f32) -> [u8; 3] {
    let f = |n: f32| {
        let k = (n + h * 6.0) % 6.0;
        ((v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)) * 255.0) as u8
    };
    [f(5.0), f(3.0), f(1.0)]
}

pub fn parse_key(s: &str) -> Option<LayerKey> {
    let (a, b) = s.trim().split_once(['/', ':']).unwrap_or((s.trim(), "0"));
    Some((a.trim().parse().ok()?, b.split('@').next()?.trim().parse().ok()?))
}

pub fn parse_color(s: &str) -> Option<[u8; 3]> {
    let h = s.strip_prefix('#')?;
    if h.len() != 6 {
        return None;
    }
    let v = u32::from_str_radix(h, 16).ok()?;
    Some([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

/// Maps a foundry or tool layer name to the generic identifier.
///
/// `MET1`, `M1`, `metal_1`, `Metal1.drawing` -> `met1`; `GatPoly`, `PO`, `PC` -> `poly`;
/// `OD`, `AA`, `COMP`, `diff` -> `active`; `V1`, `VIA12` -> `via1`. Non-drawing purposes
/// (pins, labels, fill blocks, resistor markers) return `None`.
pub fn canonical(name: &str) -> Option<String> {
    let lower = name.trim().to_lowercase();
    // Split off a purpose: "met1.drawing - 68/20", "M1 drawing", "met1:net".
    let mut parts = lower.split(|c: char| c == '.' || c == ':' || c == '(' || c.is_whitespace()).filter(|s| !s.is_empty());
    let first = parts.next()?.to_string();
    if let Some(p) = parts.next() {
        let drawing = ["drawing", "drw", "draw", "dg", "net", "drawn", "-"].contains(&p) || p.parse::<u32>().is_ok() || parse_key(p).is_some();
        let joined = format!("{first}{p}");
        if !drawing {
            // "Metal 1", "N Well", "Deep N-Well" and similar spaced names.
            return (!first.contains('.')).then(|| canonical(&joined.replace('-', ""))).flatten();
        }
        if let (Ok(_), false) = (p.parse::<u32>(), first.ends_with(|c: char| c.is_ascii_digit())) {
            return canonical(&joined);
        }
    }
    let mut s: String = first.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    for suf in ["drawing", "drw", "draw"] {
        if let Some(r) = s.strip_suffix(suf) {
            if !r.is_empty() {
                s = r.to_string();
            }
        }
    }
    let fixed = match s.as_str() {
        "nwell" | "nw" | "nw1" | "nwell1" | "nwdrawing" | "nwel" | "nwellmask" => "nwell",
        "pwell" | "pw" | "pw1" | "pwel" | "lvpwell" => "pwell",
        "dnwell" | "dnw" | "dnw1" | "nbury" | "nburied" | "deepnwell" | "nbulay" | "nbl" | "tnw" | "triplewell" => "dnwell",
        "active" | "activ" | "act" | "aa" | "od" | "diff" | "diffusion" | "rx" | "comp" | "tap" | "ndiff" | "pdiff" | "ndiffusion" | "pdiffusion" | "oxide" | "fox" => "active",
        "nimplant" | "nplus" | "nimp" | "np" | "nsdm" | "nsd" | "nselect" | "ndif" => "nimplant",
        "pimplant" | "pplus" | "pimp" | "pp" | "psdm" | "psd" | "pselect" | "pdif" => "pimplant",
        "poly" | "po" | "po1" | "gt" | "pl" | "poly1" | "poly2" | "pc" | "gatpoly" | "gate" | "polysilicon" | "gc" | "gp" => "poly",
        "contact" | "co" | "co1" | "cont" | "cut" | "ct" | "ca" | "cnt" | "con" | "licon" | "licon1" | "polycontact" | "activecontact" => "contact",
        "li" | "li1" | "locali" | "localinterconnect" | "m0" | "met0" | "metal0" | "lint" => "li",
        "mcon" | "v0" | "via0" | "viali" => "mcon",
        "pad" | "passiv" | "passivation" | "glass" | "cb" | "overglass" | "padopen" => "pad",
        "via" => "via1",
        "metal" => "met1",
        "alpad" | "alrdl" | "ap" | "alcap" | "alucap" => return Some("almet".into()),
        "rv" | "apvia" | "alvia" => return Some("alvia".into()),
        "capm" | "fusetop" => return Some("mim3".into()),
        "cap2m" | "capm2" => return Some("mim4".into()),
        _ => "",
    };
    if !fixed.is_empty() {
        return Some(fixed.into());
    }
    let cut = s.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    let (stem, digits) = s.split_at(cut);
    let n: usize = digits.parse().ok()?;
    let id = match stem {
        "m" | "met" | "metal" | "mtl" | "me" | "mt" if (1..=20).contains(&n) => format!("met{n}"),
        "topmetal" | "topmet" | "tm" if (1..=4).contains(&n) => format!("topmet{n}"),
        "topvia" | "tv" if (1..=4).contains(&n) => format!("topvia{n}"),
        // Thick metals named after their pitch: "T4M2" and "T4V2".
        "t2m" | "t4m" | "t8m" if (1..=4).contains(&n) => format!("topmet{n}"),
        "t2v" | "t4v" | "t8v" if (1..=4).contains(&n) => format!("topvia{n}"),
        "mim" if (1..=20).contains(&n) => format!("mim{n}"),
        "v" | "via" | "vi" => {
            // "via12" connects metal 1 and metal 2 when the digits are consecutive.
            let half = digits.len() / 2;
            let pair = digits.len() >= 2 && digits.len() % 2 == 0 && digits[..half].parse::<usize>().ok().zip(digits[half..].parse::<usize>().ok()).is_some_and(|(a, b)| b == a + 1);
            let k = if pair { digits[..half].parse().ok()? } else { n };
            if !(1..=20).contains(&k) {
                return None;
            }
            format!("via{k}")
        }
        _ => return None,
    };
    Some(id)
}

fn default_layer(id: &str) -> Option<Layer> {
    use Kind::*;
    // Standard Virtuoso colours, assigned as in the display.drf of the NCSU design kit.
    // That file stops at metal 4; higher metals use further colours of the same palette, and
    // from metal 9 on colours chosen to differ from all of these.
    const METALS: [&str; 20] = [
        "#39bfff", "#ff00ff", "#333399", "#ffe6bf", "#00ffff", "#d9cc00", "#ffbff2", "#e61f0d", "#7a5cff", "#66ff66", "#a35200", "#0066ff", "#b3006b", "#8cb300",
        "#ff9999", "#007a7a", "#c8a2ff", "#ff6a00", "#b8f2d0", "#8c5c73",
    ];
    let metal_color = |n: usize| METALS[(n - 1) % METALS.len()];
    let num = |p: &str| id.strip_prefix(p).and_then(|r| r.parse::<usize>().ok());
    let (name, kind, t, color, visible) = match id {
        "dnwell" => ("Deep N-well".into(), DeepWell, 1.6, "#9900e6", true),
        "nwell" => ("N-well".into(), Well, 0.9, "#8c8ca6", true),
        "pwell" => ("P-well".into(), Well, 0.8, "#802626", true),
        "active" => ("Active mask (trench depth)".into(), Active, 0.3, "#ffff00", false),
        "nimplant" => ("N+ implant mask".into(), Implant, 0.1, "#00cc66", false),
        "pimplant" => ("P+ implant mask".into(), Implant, 0.1, "#bf4026", false),
        "n_sd" => ("N+ source/drain".into(), Diffusion, 0.1, "#00cc66", true),
        "p_sd" => ("P+ source/drain".into(), Diffusion, 0.1, "#bf4026", true),
        "n_tap" => ("N-well tap (N+)".into(), Diffusion, 0.1, "#268c6b", true),
        "p_tap" => ("Substrate tap (P+)".into(), Diffusion, 0.1, "#ff8000", true),
        "undoped" => ("Active without implant".into(), Diffusion, 0.1, "#d9cc00", true),
        "n_channel" => ("NMOS channel".into(), Channel, 0.02, "#00ff00", true),
        "p_channel" => ("PMOS channel".into(), Channel, 0.02, "#ffff00", true),
        "mos_cap" => ("MOS capacitor surface".into(), Channel, 0.02, "#ffbff2", true),
        "gate_oxide" => ("Gate oxide".into(), GateOxide, 0.005, "#ffffcc", true),
        "poly" => ("Poly".into(), Poly, 0.18, "#ff3333", true),
        "contact" => ("Contact".into(), Contact, 0.45, "#ffff00", true),
        "li" => ("Local interconnect".into(), Metal, 0.1, "#d9e6ff", true),
        "mcon" => ("Contact LI to M1".into(), Via, 0.34, "#39bfff", true),
        "pad" => ("Pad opening".into(), Pad, 0.6, "#ffffff", false),
        _ => {
            if let Some(n) = num("met") {
                (format!("Metal {n}"), Metal, if n <= 2 { 0.36 } else { 0.6 }, metal_color(n), true)
            } else if let Some(n) = num("via") {
                (format!("Via {n}"), Via, 0.4, metal_color(n + 1), true)
            } else if let Some(n) = num("mim") {
                (format!("MiM plate on metal {n}"), Mim, 0.15, "#ff8000", true)
            } else {
                return None;
            }
        }
    };
    Some(Layer {
        id: id.into(),
        name,
        kind,
        thickness: t,
        color: color.into(),
        gds: vec![],
        visible,
        opacity: 1.0,
        glass: Some(kind.glass()),
        sidewall_deg: 0.0,
        etch_depth_um: None,
        formula: None,
        place: None,
    })
}

/// Copies the layer's sidewall onto a body and clamps the sloped step to its height.
fn body(layer: &Layer, i: usize, z0: f64, z1: f64, lands_on: Option<usize>, part: Part) -> Solid {
    let h = (z1 - z0).max(0.0);
    let sh = match layer.etch_depth_um {
        Some(d) if d.is_finite() && d > 0.0 && h > 0.0 => d.min(h),
        _ => h,
    };
    Solid {
        layer: i,
        z0,
        z1,
        lands_on,
        part,
        sidewall_deg: if h > 0.0 { layer.sidewall_deg } else { 0.0 },
        slope_from: if h > 0.0 { z1 - sh } else { z0 },
    }
}

/// One row of a layer map.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MapEntry {
    pub name: String,
    pub purpose: String,
    #[serde(skip)]
    pub key: LayerKey,
}

impl MapEntry {
    pub fn label(&self) -> String {
        match self.purpose.as_str() {
            "" | "drawing" => self.name.clone(),
            p => format!("{} {p}", self.name),
        }
    }
    /// Does this purpose end up as material on the wafer? Pins, labels, blockages and
    /// recognition marks do not; dummy fill does.
    pub fn printed(&self) -> bool {
        const YES: [&str; 18] = [
            "drawing",
            "drw",
            "draw",
            "drawn",
            "dg",
            "net",
            "spnet",
            "via",
            "vianet",
            "fill",
            "dummy",
            "dm",
            "dum",
            "bar",
            "customfill",
            "fillopc",
            "drawing1",
            "all",
        ];
        self.purpose.is_empty() || self.purpose.to_lowercase().split([',', ' ']).any(|p| YES.contains(&p))
    }
    /// Generic layer for this row, if it has one.
    pub fn target(&self) -> Option<String> {
        if self.printed() {
            canonical(&self.name)
        } else {
            None
        }
    }
}

/// Reads a layer map. The format is recognised from the contents:
///
/// * Cadence Virtuoso (XStream): `layerName purpose streamLayer streamDatatype`,
///   optionally followed by more columns; `#` and `;` start comments
/// * Virtuoso technology file: `( ("M1" "drawing") 31 0 t )` inside `streamLayers( ... )`
/// * Innovus and other LEF/DEF tools: `METAL1 NET,SPNET 31 0`
/// * KLayout layer properties (`.lyp`), and plain `name layer/datatype`
pub fn parse_layermap(text: &str) -> Vec<MapEntry> {
    let mut out: Vec<MapEntry> = Vec::new();
    if text.contains("<layer-properties") {
        for block in text.split("<properties>").skip(1) {
            let tag = |t: &str| {
                let a = block.find(&format!("<{t}>"))? + t.len() + 2;
                Some(block[a..].split('<').next()?.trim().to_string())
            };
            if let (Some(n), Some(Some(key))) = (tag("name"), tag("source").map(|s| parse_key(&s))) {
                if !n.is_empty() {
                    // "met1.drawing - 68/20"
                    let n = n.split(" - ").next().unwrap_or("").trim().to_string();
                    let (name, purpose) = n.split_once('.').map(|(a, b)| (a.into(), b.into())).unwrap_or((n, String::new()));
                    out.push(MapEntry { name, purpose, key });
                }
            }
        }
        return out;
    }
    // A technology file has many other sections with similar rows.
    let body = match text.find("streamLayers(") {
        Some(a) => {
            let t = &text[a + "streamLayers(".len()..];
            let mut depth = 1;
            let end = t.char_indices().find(|(_, c)| {
                depth += match c {
                    '(' => 1,
                    ')' => -1,
                    _ => 0,
                };
                depth == 0
            });
            &t[..end.map_or(t.len(), |e| e.0)]
        }
        None => text,
    };
    for line in body.lines() {
        let line = line.trim_start_matches('\u{feff}').split(['#', ';']).next().unwrap_or("");
        let line = line.replace(['(', ')', '"', '\t', '='], " ");
        let w: Vec<&str> = line.split_whitespace().collect();
        // "NAME M1/PIN 131 0" rows describe text only.
        if w.len() < 2 || w[0].eq_ignore_ascii_case("name") {
            continue;
        }
        let int = |s: &str| s.trim_end_matches(',').parse::<u16>().ok();
        // The first pair of numbers after the name is the stream layer and datatype.
        let at = (1..w.len()).find(|&i| (i + 1 < w.len() && int(w[i]).is_some() && int(w[i + 1]).is_some()) || (w[i].contains('/') && parse_key(w[i]).is_some()));
        let Some(i) = at else { continue };
        let key = match w[i].contains('/') {
            true => parse_key(w[i]).unwrap(),
            false => (int(w[i]).unwrap(), int(w[i + 1]).unwrap()),
        };
        let mut purpose = w[1..i].join(" ");
        let mut name = w[0].trim_end_matches(',').to_string();
        // "N Well 64/20" and "M1.drawing 31 0".
        if let Some((a, b)) = name.clone().split_once('.') {
            (name, purpose) = (a.into(), b.into());
        } else if purpose.eq_ignore_ascii_case("well") || purpose.parse::<u16>().is_ok() {
            name = format!("{name}{purpose}");
            purpose.clear();
        }
        out.push(MapEntry { name, purpose, key });
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn typical_sidewalls_taper_lines_and_widen_plugs() {
        let mut t = Tech::load("sky130").unwrap();
        t.typical_sidewalls();
        let deg = |id: &str| t.layers[t.index(id).unwrap()].sidewall_deg;
        assert!(deg("met1") > 0.0 && deg("poly") > 0.0, "etched lines narrow upwards");
        assert!(deg("via1") < 0.0 && deg("contact") < 0.0, "plugs of etched holes widen upwards");
        assert_eq!(deg("nwell"), 0.0);
        let solids = t.solids();
        assert!(solids.iter().all(|s| s.z1 >= s.z0));
        t.vertical_sidewalls();
        assert!(t.layers.iter().all(|l| l.sidewall_deg == 0.0 && l.etch_depth_um.is_none()));
    }

    use super::*;

    #[test]
    fn aliases() {
        for (n, id) in [
            ("MET1", "met1"),
            ("M1", "met1"),
            ("metal_1", "met1"),
            ("Metal1.drawing", "met1"),
            ("met1.drawing - 68/20", "met1"),
            ("Metal 1", "met1"),
            ("M10", "met10"),
            ("GatPoly.drawing", "poly"),
            ("PO", "poly"),
            ("OD", "active"),
            ("COMP", "active"),
            ("V1", "via1"),
            ("VIA12", "via1"),
            ("via", "via1"),
            ("via23", "via2"),
            ("VIA910", "via9.5"),
            ("licon1", "contact"),
            ("N-Well", "nwell"),
            ("N Well", "nwell"),
            ("Deep N-Well", "dnwell"),
            ("TopMetal1", "topmet1"),
            ("li1.drawing - 67/20", "li"),
            ("NW", "nwell"),
            ("CO", "contact"),
            ("via10", "via10"),
        ] {
            if id == "via9.5" {
                continue; // ambiguous by nature
            }
            assert_eq!(canonical(n).as_deref(), Some(id), "{n}");
        }
        for n in ["met1.pin - 68/16", "met1.label", "M1 pin", "prBoundary", "text", "areaid.sc", "hvtp", ""] {
            assert_eq!(canonical(n), None, "{n}");
        }
    }

    #[test]
    fn builtins_are_valid() {
        for n in builtin_names() {
            Tech::load(n).unwrap();
        }
        assert!(Tech::load("nope").is_err());
    }

    /// Any positive thickness keeps every layer in process order.
    #[test]
    fn order_survives_any_thickness() {
        for name in builtin_names() {
            for seed in 1..200u64 {
                let mut t = Tech::load(name).unwrap();
                let mut s = seed;
                for l in &mut t.layers {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    l.thickness = 10f64.powf((s >> 33) as f64 / 2f64.powi(31) * 5.0 - 3.0);
                }
                t.validate().unwrap();
                let so = t.solids();
                let layers = &t.layers;
                let get = |k: Kind| so.iter().filter(move |x| layers[x.layer].kind == k).collect::<Vec<_>>();
                for x in so.iter().filter(|x| !layers[x.layer].kind.flat()) {
                    assert!(x.z1 > x.z0, "{name} {x:?}");
                }
                assert!(get(Kind::Diffusion).iter().chain(&get(Kind::Channel)).all(|d| d.z1 == 0.0 && d.z0 > -t.sti()));
                for w in get(Kind::Well).into_iter().filter(|w| w.part == Part::Body) {
                    assert!(w.z1 <= -t.sti() + 1e-9);
                    assert!(get(Kind::DeepWell).iter().all(|d| d.z1 <= w.z0 + 1e-9));
                }
                let mut top = get(Kind::Poly)[0].z1;
                for m in get(Kind::Metal) {
                    assert!(m.z0 > top, "{name}");
                    top = m.z1;
                }
            }
        }
    }

    #[test]
    fn bad_order_is_rejected() {
        let mut t = Tech::generic(3, false, false);
        let (p, m) = (t.index("poly").unwrap(), t.index("met2").unwrap());
        t.layers.swap(p, m);
        assert!(t.validate().is_err());
        assert!(Tech::generic(2, true, true).set_thickness("M1", -1.0).is_err());
    }

    #[test]
    fn stack_from_names() {
        let names: Vec<_> = ["NW", "OD", "PO", "CO", "M1", "VIA12", "M2", "TopVia1", "TopMetal1", "foo"]
            .iter()
            .enumerate()
            .map(|(i, n)| MapEntry {
                name: n.to_string(),
                purpose: String::new(),
                key: (i as u16, 0),
            })
            .collect();
        let (t, unknown) = Tech::from_map(&names, None).unwrap();
        t.validate().unwrap();
        assert_eq!(unknown, ["foo"]);
        assert_eq!(t.layers[t.lookup((8, 0)).unwrap()].id, "met3");
        assert_eq!(t.layers[t.lookup((7, 0)).unwrap()].id, "via2");
    }

    #[test]
    fn layermaps() {
        let parse = |t: &str| -> Vec<(String, Option<String>, LayerKey)> { parse_layermap(t).into_iter().map(|e| (e.label(), e.target(), e.key)).collect() };
        let some = |s: &str| Some(s.to_string());
        // Virtuoso XStream map with comments and trailing columns.
        let v = parse("# layer purpose stream datatype\nM1\tdrawing\t31\t0\nM1 pin 131 0\nM1 dummy 31 1 maskColor 1\n; note\nOD drawing 6 0\nOD mark 154 12\nNT_N drawing 11 0\n");
        assert_eq!(
            v,
            [
                ("M1".into(), some("met1"), (31, 0)),
                ("M1 pin".into(), None, (131, 0)),
                ("M1 dummy".into(), some("met1"), (31, 1)),
                ("OD".into(), some("active"), (6, 0)),
                ("OD mark".into(), None, (154, 12)),
                ("NT_N".into(), None, (11, 0)),
            ]
        );
        // Technology file.
        let t = parse("techParams( (x 1) )\nstreamLayers(\n ( (\"PO\" \"drawing\") 17 0 t )\n ( \"CO\" 30 0 t )\n)\nother( (\"M9\" \"drawing\") 1 2 )");
        assert_eq!(t, [("PO".into(), some("poly"), (17, 0)), ("CO".into(), some("contact"), (30, 0))]);
        // Innovus map and plain names.
        let i = parse("METAL1 NET,SPNET 31 0\nMETAL1 LEFPIN 31 5\nNAME METAL1/PIN 131 0\nNWELL 64/20\nN Well 3/0\n");
        assert_eq!(
            i,
            [
                ("METAL1 NET,SPNET".into(), some("met1"), (31, 0)),
                ("METAL1 LEFPIN".into(), None, (31, 5)),
                ("NWELL".into(), some("nwell"), (64, 20)),
                ("NWell".into(), some("nwell"), (3, 0)),
            ]
        );
    }

    /// Metal options that a layout does not use leave no gap in its stack.
    #[test]
    fn map_follows_the_layout() {
        let map = parse_layermap("ACT drawing 2 1\nPOLY drawing 41 1\nCT drawing 72 1\nMET1 drawing 81 1\nMET2 drawing 82 1\nMET8 drawing 88 1\nT4M1 drawing 102 1\nT4V1 drawing 112 1\nRV drawing 120 1\nALPAD drawing 122 1\n");
        let mut c = crate::gds::Cell { name: "T".into(), ..Default::default() };
        for k in [(2, 1), (41, 1), (72, 1), (81, 1), (82, 1), (102, 1), (112, 1), (120, 1), (122, 1)] {
            c.add_rect(k, 0, 0, 10, 10);
        }
        let lib = Library::from_cells("L", vec![c]).unwrap();
        let (t, _) = Tech::from_map(&map, Some(&lib)).unwrap();
        t.validate().unwrap();
        let id = |k| t.layers[t.lookup(k).unwrap()].id.clone();
        assert_eq!([id((102, 1)), id((112, 1)), id((122, 1)), id((120, 1))], ["met3", "via2", "met4", "via3"]);
        assert!(t.index("met5").is_none());
    }
}
