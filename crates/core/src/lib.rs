//! `litho-core`: a hierarchical, process-aware GDSII engine.
//!
//! Pipeline: [`gds::Library`] (parsed file) + [`tech::Tech`] (process stack)
//! -> [`devices::derive`] (silicon regions from mask booleans)
//! -> [`scene::Scene`] (hierarchy with bounding volumes and per-node coverage)
//! -> [`walk`] (view-dependent traversal) -> renderers and exporters.
//! The hierarchy is never flattened in memory.

pub mod blocks;
pub mod cpu2d;
pub mod cpu3d;
pub mod crop;
pub mod custom;
pub mod devices;
pub mod export;
pub mod gds;
pub mod geom;
pub mod html;
pub mod identify;
pub mod image;
pub mod labels;
pub mod mesh;
pub mod nets;
pub mod palette;
pub mod pick;
pub mod region;
pub mod scene;
pub mod section;
pub mod session;
pub mod shot;
pub mod tech;
pub mod walk;

pub use gds::Library;
pub use geom::{Rect, Xf};
pub use scene::Scene;
pub use tech::Tech;
