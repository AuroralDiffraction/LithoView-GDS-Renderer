//! Checks every layout in `samples/` (not part of the repository). Passes when it is empty.

use litho_core::section::{cut, cut_polygons, Section};
use litho_core::session::{OpenOpts, Session};
use std::time::Instant;

/// The derived polygons must give the same cross sections as the masks, whatever the
/// hierarchy looks like.
#[test]
fn device_polygons_match_masks() {
    let Ok(dir) = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../samples")) else { return };
    let mut bad = 0;
    for f in dir.flatten().map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "gds")) {
        let map = f.file_stem().unwrap().to_string_lossy().starts_with("ics55").then(|| f.with_file_name("icsprout55.layermap"));
        let t = Instant::now();
        let s = Session::open(&f, &OpenOpts { layermap: map, ..Default::default() }).unwrap();
        let open = t.elapsed().as_secs_f64();
        let sc = &s.scene;
        let e = sc.extent();
        let (mut spans, mut diff, mut seed) = (0usize, 0.0f64, 7u64);
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / 2f64.powi(31)
        };
        for i in 0..60 {
            let (x, y) = (e.x0 + e.w() * rnd(), e.y0 + e.h() * rnd());
            let l = e.w().min(e.h()).min(2e5);
            let (p, q) = match i % 3 {
                0 => ((x - l, y), (x + l, y)),
                1 => ((x, y - l), (x, y + l)),
                _ => ((x - l, y - l), (x + l, y + l)),
            };
            let (a, b) = (cut(sc, p, q, u64::MAX, None), cut_polygons(sc, p, q, u64::MAX));
            // Total length of each body; contours of sloped shapes are rounded to the grid.
            let len = |s: &Section| {
                let mut v = vec![0.0; sc.solids.len()];
                s.slabs.iter().for_each(|b| v[b.solid] += b.t1 - b.t0);
                v
            };
            spans += a.slabs.len();
            for (k, (x, y)) in len(&a).iter().zip(len(&b)).enumerate() {
                if (x - y).abs() > 0.02 {
                    println!("  {} {:?}: {x:.4} vs {y:.4} at {p:?} {q:?}", sc.tech.layers[sc.solids[k].layer].id, sc.solids[k].part);
                }
                diff += (x - y).abs();
            }
        }
        println!(
            "{:40} {:12} open {open:6.2} s  cells {:6} of {:6}  spans {spans:7}  difference {diff:.4} um  {:?}",
            f.file_name().unwrap().to_string_lossy(), sc.tech.name, sc.cells.len(), s.lib.cells.len(), s.notes
        );
        bad += (diff > 0.2) as usize;
    }
    assert_eq!(bad, 0);
}
