//! `StudioState` FEA preparation, Sim workspace actions, and 3D glyph overlays.

mod glyphs;
mod setup;

pub(crate) use glyphs::collect_coplanar_extremal_faces;
#[cfg(test)]
pub(crate) use glyphs::{fea_orthonormal_tangent_basis, sample_face_grid_adaptive};
