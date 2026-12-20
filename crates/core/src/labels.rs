//! Text labels (pins and notes) of the cell being viewed.
//!
//! GDSII text elements carry a layer and datatype, usually a label or pin purpose of a
//! drawn layer (SKY130: `li1` is drawn on 67/20 and labelled on 67/5). Each label is put
//! on the process layer with the same GDS layer number, so that it can be drawn at that
//! layer's height and in its colour. Labels on layers the stack does not know sit on the
//! surface.

use crate::scene::Scene;
use crate::tech::Kind;

#[derive(Clone, Debug, PartialEq)]
pub struct Pin {
    pub text: String,
    /// Position in the viewed cell, dbu.
    pub at: (f64, f64),
    /// Process layer it labels, if known.
    pub layer: Option<usize>,
    /// Top of that layer (or of the whole stack), um, before any Z exaggeration.
    pub z: f64,
}

impl Scene {
    /// Labels of the cell being viewed ([`Scene::top`]), not of the cells placed in it.
    pub fn pins(&self) -> Vec<Pin> {
        let Some(cell) = self.lib.cells.get(self.top) else { return vec![] };
        let surface = self.solids.iter().map(|s| s.z1).fold(0.0, f64::max);
        cell.labels
            .iter()
            .filter(|l| !l.text.trim().is_empty())
            .map(|l| {
                let layer = self.label_layer(l.key);
                let z = layer
                    .and_then(|i| self.solids.iter().filter(|s| s.layer == i).map(|s| s.z1).reduce(f64::max))
                    .unwrap_or(surface);
                Pin { text: l.text.trim().to_string(), at: (l.at[0] as f64, l.at[1] as f64), layer, z }
            })
            .collect()
    }

    /// The process layer a label on `key` belongs to: the layer drawn on exactly that
    /// key, else the first material layer drawn on the same GDS layer number.
    pub fn label_layer(&self, key: (u16, u16)) -> Option<usize> {
        let t = &self.tech;
        let material = |i: &usize| !matches!(t.layers[*i].kind, Kind::Marker | Kind::Implant);
        t.lookup(key).filter(material).or_else(|| {
            (0..t.layers.len())
                .filter(material)
                .find(|&i| t.layers[i].gds.iter().any(|g| crate::tech::parse_key(g).is_some_and(|k| k.0 == key.0)))
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::session::{OpenOpts, Session};
    use crate::Rect;

    #[test]
    fn the_uart_shows_its_top_level_pins_on_their_layers() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/examples/uart_top.gds");
        let s = Session::open(path, &OpenOpts::default()).unwrap();
        let pins = s.scene.pins();
        // The top cell's own labels only, not the standard cells' pin names.
        assert_eq!(pins.len(), 50, "{pins:?}");
        assert!(pins.iter().any(|p| p.text == "VPWR") && pins.iter().any(|p| p.text == "VGND"));
        assert!(!pins.iter().any(|p| p.text == "A1"), "no pins from inside the cells");
        // Each sits on a known layer, at its top, inside the layout.
        let e = s.scene.extent();
        for p in &pins {
            let l = p.layer.unwrap_or_else(|| panic!("{} has no layer", p.text));
            let top = s.scene.solids.iter().filter(|q| q.layer == l).map(|q| q.z1).fold(f64::MIN, f64::max);
            assert_eq!(p.z, top);
            assert!(e.touches(&Rect::new(p.at.0, p.at.1, p.at.0, p.at.1)), "{} at {:?}", p.text, p.at);
        }
    }
}
