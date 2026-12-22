//! Colour palettes that can replace the colours of a process stack. Each palette gives a
//! colour per role (well, diffusion type, poly, metal level, ...) rather than per GDS layer,
//! so the same palette works for every process. Layers a palette has no colour for keep
//! their own.
//!
//! Sources:
//! * KLayout: `sky130A.lyp` of the SkyWater open PDK (open_pdks), drawing purposes.
//! * Okabe-Ito: Okabe and Ito, "Color Universal Design", 2002; popularised by Wong,
//!   Nature Methods 8, 441 (2011). Safe for the common forms of colour blindness.
//! * Tol muted and vibrant: Paul Tol, "Colour Schemes", SRON/EPS/TN/09-002. Muted and
//!   vibrant are colour-blind safe.
//! * Viridis: van der Walt and Smith, matplotlib (2015). Perceptually uniform, and still
//!   ordered in grey and for colour-blind readers.

use crate::tech::{parse_color, Kind, Tech};
use anyhow::{bail, Result};

/// Short names for the command line, and titles for menus. The first is the stack's own.
pub const PALETTES: [(&str, &str); 6] = [
    ("pdk", "PDK default"),
    ("klayout", "KLayout (sky130 .lyp)"),
    ("okabe-ito", "Okabe-Ito (colour-blind safe)"),
    ("tol-muted", "Tol muted (colour-blind safe)"),
    ("tol-vibrant", "Tol vibrant"),
    ("viridis", "Metals by height (viridis)"),
];

/// Colours by role. `None` keeps the layer's own colour.
struct Set {
    deep_well: &'static str,
    nwell: &'static str,
    pwell: &'static str,
    n_diff: &'static str,
    p_diff: &'static str,
    n_tap: &'static str,
    p_tap: &'static str,
    undoped: &'static str,
    gate_oxide: &'static str,
    poly: &'static str,
    contact: &'static str,
    li: &'static str,
    /// Metal 1 up; repeats when a process has more metals.
    metals: &'static [&'static str],
    /// Via 1 up. Empty: each via takes the colour of the metal above it.
    vias: &'static [&'static str],
    /// Contact from local interconnect to metal 1 (sky130 mcon).
    li_via: Option<&'static str>,
    mim: &'static str,
    pad: &'static str,
}

const KLAYOUT: Set = Set {
    deep_well: "#c8ffc8",
    nwell: "#00cc66",
    pwell: "#00ffff",
    // KLayout draws all diffusion in the diff colour and taps in the tap colour.
    n_diff: "#00ff00",
    p_diff: "#00ff00",
    n_tap: "#d9cc00",
    p_tap: "#d9cc00",
    undoped: "#00ff00",
    gate_oxide: "#ffffcc",
    poly: "#ff0000",
    contact: "#ffffcc",
    li: "#ffe6bf",
    metals: &["#0000ff", "#ff00ff", "#00ffff", "#5e00e6", "#d9cc00"],
    vias: &["#5e00e6", "#ff8000", "#268c6b", "#ffff00"],
    li_via: Some("#ccccd9"),
    mim: "#c3ccd9",
    pad: "#ffffcc",
};

const OKABE_ITO: Set = Set {
    deep_well: "#cc79a7",
    nwell: "#56b4e9",
    pwell: "#999999",
    n_diff: "#009e73",
    p_diff: "#e69f00",
    n_tap: "#009e73",
    p_tap: "#e69f00",
    undoped: "#f0e442",
    gate_oxide: "#f0e442",
    poly: "#d55e00",
    contact: "#f0e442",
    li: "#bbbbbb",
    metals: &["#0072b2", "#cc79a7", "#009e73", "#e69f00", "#56b4e9", "#f0e442", "#d55e00"],
    vias: &[],
    li_via: None,
    mim: "#d55e00",
    pad: "#ffffff",
};

const TOL_MUTED: Set = Set {
    deep_well: "#882255",
    nwell: "#88ccee",
    pwell: "#dddddd",
    n_diff: "#117733",
    p_diff: "#cc6677",
    n_tap: "#117733",
    p_tap: "#cc6677",
    undoped: "#ddcc77",
    gate_oxide: "#ddcc77",
    poly: "#aa4499",
    contact: "#ddcc77",
    li: "#dddddd",
    metals: &["#44aa99", "#332288", "#999933", "#cc6677", "#88ccee", "#117733", "#882255"],
    vias: &[],
    li_via: None,
    mim: "#aa4499",
    pad: "#ffffff",
};

const TOL_VIBRANT: Set = Set {
    deep_well: "#ee3377",
    nwell: "#33bbee",
    pwell: "#bbbbbb",
    n_diff: "#009988",
    p_diff: "#ee7733",
    n_tap: "#009988",
    p_tap: "#ee7733",
    undoped: "#bbbbbb",
    gate_oxide: "#bbbbbb",
    poly: "#cc3311",
    contact: "#ee7733",
    li: "#bbbbbb",
    metals: &["#0077bb", "#ee3377", "#009988", "#ee7733", "#33bbee", "#cc3311"],
    vias: &[],
    li_via: None,
    mim: "#cc3311",
    pad: "#ffffff",
};

/// Viridis from dark violet to yellow.
const VIRIDIS: [[f64; 3]; 9] = [
    [68.0, 1.0, 84.0],
    [72.0, 40.0, 120.0],
    [62.0, 74.0, 137.0],
    [49.0, 104.0, 142.0],
    [38.0, 130.0, 142.0],
    [31.0, 158.0, 137.0],
    [53.0, 183.0, 121.0],
    [109.0, 205.0, 89.0],
    [253.0, 231.0, 37.0],
];

fn viridis(t: f64) -> String {
    let x = t.clamp(0.0, 1.0) * (VIRIDIS.len() - 1) as f64;
    let i = (x.floor() as usize).min(VIRIDIS.len() - 2);
    let f = x - i as f64;
    let c: Vec<u8> = (0..3).map(|k| (VIRIDIS[i][k] + (VIRIDIS[i + 1][k] - VIRIDIS[i][k]) * f).round() as u8).collect();
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

pub fn hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// Colours to pick from: eight greys, then eight steps of tone for each of twelve hues.
pub fn swatches() -> Vec<[u8; 3]> {
    let mut v: Vec<[u8; 3]> = (0..8).map(|i| [90 + i * 23; 3].map(|c: u32| c.min(255) as u8)).collect();
    for h in 0..12 {
        for (l, c) in [(0.45, 0.16), (0.55, 0.2), (0.63, 0.24), (0.7, 0.18), (0.76, 0.12), (0.82, 0.17), (0.88, 0.1), (0.94, 0.05)] {
            v.push(oklch(l, c, h as f64 * 30.0 + 15.0));
        }
    }
    v
}

/// The swatch that differs most from the colours already in use, as the eye sees it. Dark
/// ones are left out, since they vanish on the dark background.
pub fn distinct(taken: &[[u8; 3]]) -> [u8; 3] {
    let lab: Vec<[f64; 3]> = taken.iter().map(|c| oklab(*c)).collect();
    let far = |c: &[u8; 3]| {
        let a = oklab(*c);
        lab.iter().map(|b| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>()).fold(f64::INFINITY, f64::min)
    };
    swatches().into_iter().skip(8).filter(|c| oklab(*c)[0] > 0.5).max_by(|a, b| far(a).total_cmp(&far(b))).unwrap()
}

/// Oklab (Ottosson 2020): distances in it follow perceived differences.
fn oklab(c: [u8; 3]) -> [f64; 3] {
    let [r, g, b] = c.map(|v| {
        let v = v as f64 / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    });
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s]
}

/// The sRGB colour of a lightness, chroma and hue (degrees). Chroma shrinks to fit.
fn oklch(l: f64, chroma: f64, hue: f64) -> [u8; 3] {
    let mut c = chroma;
    loop {
        let (a, b) = (c * hue.to_radians().cos(), c * hue.to_radians().sin());
        let x = (l + 0.3963377774 * a + 0.2158037573 * b).powi(3);
        let y = (l - 0.1055613458 * a - 0.0638541728 * b).powi(3);
        let z = (l - 0.0894841775 * a - 1.291485548 * b).powi(3);
        let rgb = [4.0767416621 * x - 3.3077115913 * y + 0.2309699292 * z, -1.2684380046 * x + 2.6097574011 * y - 0.3413193965 * z, -0.0041960863 * x - 0.7034186147 * y + 1.707614701 * z];
        if c < 0.01 || rgb.iter().all(|v| (-1e-3..=1.001).contains(v)) {
            return rgb.map(|v| {
                let v = v.clamp(0.0, 1.0);
                let g = if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
                (g * 255.0).round() as u8
            });
        }
        c -= 0.005;
    }
}

/// Canonical short name for any accepted spelling, such as "Okabe-Ito" or "tol_muted".
pub fn find(name: &str) -> Result<&'static str> {
    let k: String = name.to_lowercase().chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    for (slug, title) in PALETTES {
        let s: String = slug.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        let t: String = title.to_lowercase().chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if k == s || t.starts_with(&k) && !k.is_empty() {
            return Ok(slug);
        }
    }
    bail!("unknown palette {name}; choose one of {}", PALETTES.map(|p| p.0).join(", "))
}

/// The colour of each layer under a palette, or `None` where the layer keeps its own.
/// "pdk" changes nothing.
pub fn colors(tech: &Tech, name: &str) -> Result<Vec<Option<String>>> {
    let set = match find(name)? {
        "pdk" => return Ok(vec![None; tech.layers.len()]),
        "klayout" => &KLAYOUT,
        "okabe-ito" => &OKABE_ITO,
        "tol-muted" => &TOL_MUTED,
        "tol-vibrant" => &TOL_VIBRANT,
        _ => &OKABE_ITO, // viridis: front end from Okabe-Ito, metals by height below
    };
    let by_height = find(name)? == "viridis";
    // Metal levels in stack order; local interconnect is not one of them.
    let metal: Vec<usize> = (0..tech.layers.len()).filter(|&i| tech.layers[i].kind == Kind::Metal && tech.layers[i].id != "li").collect();
    let level = |i: usize| metal.iter().position(|&m| m == i);
    let n = metal.len().max(1);
    let mut taken: Vec<[u8; 3]> = set.metals.iter().chain([&set.poly, &set.contact, &set.nwell, &set.n_diff, &set.p_diff]).filter_map(|c| parse_color(c)).collect();
    let more: Vec<String> = (set.metals.len()..metal.len())
        .map(|_| {
            let c = distinct(&taken);
            taken.push(c);
            hex(c)
        })
        .collect();
    let metal_color = |m: usize| -> String {
        if by_height {
            // The darkest fifth of viridis vanishes on a dark background.
            viridis(0.3 + 0.7 * if n > 1 { m as f64 / (n - 1) as f64 } else { 0.5 })
        } else {
            // Past the end of the palette: colours that differ from all of its own.
            set.metals.get(m).map_or_else(|| more[m - set.metals.len()].clone(), |c| c.to_string())
        }
    };
    let mut via_level = 0;
    let mut out = vec![None; tech.layers.len()];
    for (i, l) in tech.layers.iter().enumerate() {
        let c: Option<String> = match (l.kind, l.id.as_str()) {
            (Kind::DeepWell, _) => Some(set.deep_well.into()),
            (Kind::Well, "nwell") => Some(set.nwell.into()),
            (Kind::Well, _) => Some(set.pwell.into()),
            (Kind::Diffusion, "n_sd") | (Kind::Channel, "n_channel") | (Kind::Implant, "nimplant") => Some(set.n_diff.into()),
            (Kind::Diffusion, "p_sd") | (Kind::Channel, "p_channel") | (Kind::Implant, "pimplant") => Some(set.p_diff.into()),
            (Kind::Diffusion, "n_tap") => Some(set.n_tap.into()),
            (Kind::Diffusion, "p_tap") => Some(set.p_tap.into()),
            (Kind::Diffusion, _) | (Kind::Active, _) => Some(set.undoped.into()),
            (Kind::GateOxide, _) => Some(set.gate_oxide.into()),
            (Kind::Poly, _) => Some(set.poly.into()),
            (Kind::Contact, _) => Some(set.contact.into()),
            (Kind::Metal, "li") => Some(if by_height { viridis(0.2) } else { set.li.into() }),
            (Kind::Metal, _) => level(i).map(metal_color),
            (Kind::Via, "mcon") => Some(match set.li_via {
                Some(c) if !by_height => c.into(),
                _ => level(i + 1).or_else(|| metal.iter().position(|&m| m > i)).map(metal_color).unwrap_or_default(),
            }),
            (Kind::Via, _) => {
                via_level += 1;
                match set.vias.get(via_level - 1) {
                    Some(c) if !by_height => Some(c.to_string()),
                    // The metal above, as most layout tools colour vias.
                    _ => metal.iter().position(|&m| m > i).map(metal_color),
                }
            }
            (Kind::Mim, _) => Some(set.mim.into()),
            (Kind::Pad, _) => Some(set.pad.into()),
            _ => None,
        };
        out[i] = c.filter(|c| !c.is_empty());
    }
    Ok(out)
}

/// Recolours the stack. "pdk" leaves it as it is; callers that changed colours before keep
/// a copy of the originals to go back to.
pub fn apply(tech: &mut Tech, name: &str) -> Result<()> {
    let colors = colors(tech, name)?;
    for (l, c) in tech.layers.iter_mut().zip(colors) {
        if let Some(c) = c {
            l.color = c;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_palette_colours_the_main_layers() {
        let t = Tech::load("sky130").unwrap();
        let id = |s: &str| t.index(s).unwrap();
        for (slug, _) in PALETTES.iter().skip(1) {
            let c = colors(&t, slug).unwrap();
            for l in ["nwell", "pwell", "poly", "met1", "met2", "via1"] {
                let c = c[id(l)].as_deref().unwrap_or_else(|| panic!("{slug} has no colour for {l}"));
                crate::tech::parse_color(c).unwrap_or_else(|| panic!("{slug}: bad colour {c} for {l}"));
            }
            // Neighbouring metals must differ, or the stack reads as one layer.
            assert_ne!(c[id("met1")], c[id("met2")], "{slug}");
        }
        // Vias follow the metal above unless the palette lists them.
        let o = colors(&t, "okabe-ito").unwrap();
        assert_eq!(o[id("via1")], o[id("met2")]);
        let k = colors(&t, "klayout").unwrap();
        assert_eq!(k[id("met1")].as_deref(), Some("#0000ff"));
        assert_eq!(k[id("via1")].as_deref(), Some("#5e00e6"));
        assert!(colors(&t, "pdk").unwrap().iter().all(|c| c.is_none()));
    }

    /// Metals beyond the end of a palette, and layers added by hand, get colours of their own.
    #[test]
    fn there_are_enough_colours() {
        let near = |a: [u8; 3], b: [u8; 3]| (0..3).map(|k| (oklab(a)[k] - oklab(b)[k]).powi(2)).sum::<f64>().sqrt();
        let t = Tech::generic(16, false, false);
        for (slug, _) in PALETTES.iter().filter(|p| p.0 != "viridis") {
            let c = colors(&t, slug).unwrap();
            let m: Vec<[u8; 3]> = (1..=16).map(|n| t.index(&format!("met{n}")).unwrap()).map(|i| parse_color(c[i].as_deref().unwrap_or(&t.layers[i].color)).unwrap()).collect();
            for i in 0..16 {
                for j in 0..i {
                    assert!(near(m[i], m[j]) > 0.05, "{slug}: metals {} and {} look alike: {} {}", i + 1, j + 1, hex(m[i]), hex(m[j]));
                }
            }
        }
        let mut taken: Vec<[u8; 3]> = (0..t.layers.len()).map(|i| t.rgb(i)).collect();
        for _ in 0..8 {
            let c = distinct(&taken);
            assert!(taken.iter().all(|t| near(*t, c) > 0.04), "{}", hex(c));
            taken.push(c);
        }
        assert_eq!(swatches().len(), 104);
    }

    #[test]
    fn names_are_forgiving() {
        assert_eq!(find("Okabe-Ito").unwrap(), "okabe-ito");
        assert_eq!(find("tol_muted").unwrap(), "tol-muted");
        assert_eq!(find("KLayout").unwrap(), "klayout");
        assert!(find("rainbow").is_err());
    }

    #[test]
    fn viridis_rises_with_height() {
        let t = Tech::load("sky130").unwrap();
        let c = colors(&t, "viridis").unwrap();
        let g = |l: &str| crate::tech::parse_color(c[t.index(l).unwrap()].as_deref().unwrap()).unwrap()[1];
        assert!(g("met1") < g("met3") && g("met3") < g("met5"));
    }
}
