//! Shared fixtures for state tests.

use cadr::brep::{
    BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, ProfileSegment2d,
    TessellationLod, extrude_profile,
};
use calibr::model::BodyId;
use calibr::view::DisplayMaterial;

use crate::error::AppError;
use crate::state::StudioState;

pub(super) fn sample_box_state() -> Result<StudioState, AppError> {
    let mut state = StudioState::default();
    let outer = ProfileLoop2d::from_segments(vec![
        ProfileSegment2d::Line {
            start: [0.0, 0.0],
            end: [40.0, 0.0],
        },
        ProfileSegment2d::Line {
            start: [40.0, 0.0],
            end: [40.0, 30.0],
        },
        ProfileSegment2d::Line {
            start: [40.0, 30.0],
            end: [0.0, 30.0],
        },
        ProfileSegment2d::Line {
            start: [0.0, 30.0],
            end: [0.0, 0.0],
        },
    ])?;
    let profile = Profile2d::xy(outer, Vec::new())?;
    let mut model = BrepModel::new();
    let (solid, _) = extrude_profile(
        &mut model,
        &profile,
        ExtrudeConfig::new(15.0, false, OriginFeature::new(1, 0)),
    )?;
    state.scene.add_solid(
        BodyId(1),
        "Block",
        &model,
        solid,
        TessellationLod::Fine,
        DisplayMaterial::aluminum(),
    )?;
    state.fit_all()?;
    Ok(state)
}
