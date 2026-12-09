//! Part B verification scenes B05 through B07: sketch operations, conflicts, and NURBS holes.

use cadr::brep::{EntityKind, LocalRole, OriginFeature, PersistentRef};
use cadr::nurbs::NurbsCurve2d;
use calibr::sketch::{
    IconCullConfig, PointHandle, ProjectedEdgeRef, RecomputeMode, Sketch2d, SketchConstraint,
    analyze_sketch, extend_segment, extract_profiles, fillet_corner, mirror_entities,
    offset_segments, trim_segment,
};
use calibr::view::{CadScene, ProjectionMode, StandardView, ThemeMode};

use super::ShotSpec;
use crate::components::icons::CadIcon;
use crate::error::AppError;
use crate::state::{FeatureTreeRow, InspectorPanel, StudioState, WorkspaceMode};

pub(super) fn shot_b05_sketch_ops() -> Result<ShotSpec, AppError> {
    let mut sk = Sketch2d::xy();
    let _b_bot = sk.add_line([0.0, 0.0], [54.0, 0.0], true, false)?;
    let _b_right = sk.add_line([54.0, 0.0], [54.0, 34.0], true, false)?;
    let b_top = sk.add_line([54.0, 34.0], [0.0, 34.0], true, false)?;
    let _b_left = sk.add_line([0.0, 34.0], [0.0, 0.0], true, false)?;

    // Separate non-overlapping regions for extend, trim, offset, cleanly trimmed fillet, and mirror
    let corner_rib = sk.add_line([12.0, 22.0], [12.0, 28.0], false, false)?;
    extend_segment(&mut sk, corner_rib, true)?;

    let cross_bar = sk.add_line([34.0, 24.0], [58.0, 24.0], false, false)?;
    trim_segment(&mut sk, cross_bar, [57.0, 24.0])?;

    let slot_edge = sk.add_line([6.0, 18.0], [20.0, 18.0], false, false)?;
    let _off_ids = offset_segments(&mut sk, &[slot_edge], 4.0)?;

    let c1 = sk.add_line([36.0, 6.0], [48.0, 6.0], false, false)?;
    let c2 = sk.add_line([48.0, 6.0], [48.0, 18.0], false, false)?;
    let _arc_fil = fillet_corner(&mut sk, c1, c2, 3.0)?;

    let sym_axis = sk.add_line([27.0, -4.0], [27.0, 38.0], true, true)?;
    let wing = sk.add_line([20.0, 4.0], [24.0, 10.0], false, false)?;
    let _mir = mirror_entities(&mut sk, &[wing], sym_axis, true)?;

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    scene.camera.projection = ProjectionMode::Orthographic;
    scene.camera.snap_view(
        StandardView::Top,
        Some(([-6.0, -6.0, -1.0], [60.0, 40.0, 1.0])),
    );

    let diag = analyze_sketch(&sk, 1e-9)?;
    let _ = b_top;

    let state = StudioState {
        doc_title: "sketch_2d_ops.calibr".to_string(),
        workspace: WorkspaceMode::Sketch,
        active_tool: Some(CadIcon::Fillet2d),
        theme: ThemeMode::Light,
        features: vec![FeatureTreeRow {
            id: 1,
            body_id: Some(1),
            icon: CadIcon::Sketch,
            label: "Trim/Extend/Offset/Fillet/Mirror".to_string(),
            suppressed: false,
            rolled_back: false,
            has_error: false,
            is_selected: true,
        }],
        sketch_dof_label: format!(
            "2D Ops | {} segs | DOF {}",
            sk.segments.len(),
            diag.dof.remaining
        ),
        selection_label: "Fillet2d R3.0".to_string(),
        scene,
        active_sketch: Some((sk, IconCullConfig::default())),
        world_callouts: vec![
            (
                [45.0, 9.0, 0.0],
                [48.0, 6.0, 0.0],
                [41.0, 2.5, 0.0],
                "Fillet R3.000 mm".to_string(),
            ),
            (
                [6.0, 14.0, 0.0],
                [6.0, 18.0, 0.0],
                [-1.5, 16.0, 0.0],
                "Offset 4.000 mm".to_string(),
            ),
        ],
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B05_sketch_ops",
        part: "B",
        theme: ThemeMode::Light,
        filename: "verify/B05_sketch_ops.png",
        description: "Orthographic 2D sketch operations: trim_segment, extend_segment, offset_segments, cleanly trimmed fillet_corner, and mirror_entities",
        state,
    })
}

pub(super) fn shot_b06_sketch_conflicts() -> Result<ShotSpec, AppError> {
    let mut sk = Sketch2d::xy();
    sk.set_recompute_mode(RecomputeMode::DeferredOnExit);

    let l0 = sk.add_line([0.0, 0.0], [50.0, 0.0], true, false)?;
    let l1 = sk.add_line([50.0, 0.0], [50.0, 30.0], false, false)?;
    let l2 = sk.add_line([50.0, 30.0], [0.0, 30.0], false, false)?;
    let l3 = sk.add_line([0.0, 30.0], [0.0, 0.0], false, false)?;

    let _ = sk.add_constraint(SketchConstraint::Coincident(
        PointHandle::SegmentEnd(l0),
        PointHandle::SegmentStart(l1),
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Coincident(
        PointHandle::SegmentEnd(l1),
        PointHandle::SegmentStart(l2),
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Coincident(
        PointHandle::SegmentEnd(l2),
        PointHandle::SegmentStart(l3),
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Coincident(
        PointHandle::SegmentEnd(l3),
        PointHandle::SegmentStart(l0),
    ))?;
    let _ = sk.add_constraint(SketchConstraint::Horizontal(l0))?;
    let _ = sk.add_constraint(SketchConstraint::Horizontal(l2))?;
    let _ = sk.add_constraint(SketchConstraint::Vertical(l1))?;
    let _ = sk.add_constraint(SketchConstraint::Vertical(l3))?;
    // Redundant constraint
    let _ = sk.add_constraint(SketchConstraint::Horizontal(l2))?;
    // Conflicting inconsistent length constraint (actual is 50 mm, constrained 72 mm)
    let _ = sk.add_constraint(SketchConstraint::Distance(
        PointHandle::SegmentStart(l2),
        PointHandle::SegmentEnd(l2),
        72.0,
    ))?;

    // Broken associative ProjectedEdgeRef
    let broken_seg = sk.add_line([8.0, 38.0], [42.0, 38.0], true, false)?;
    sk.projected_edges.insert(
        broken_seg,
        ProjectedEdgeRef {
            source: PersistentRef::root(
                OriginFeature::new(4, 0),
                EntityKind::Edge,
                LocalRole::CapEnd { index: 0 },
            )
            .into(),
            target_segment: broken_seg,
            is_broken: true,
        },
    );

    let diag = analyze_sketch(&sk, 1e-6)?;

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Dark;
    scene.camera.projection = ProjectionMode::Orthographic;
    scene.camera.snap_view(
        StandardView::Top,
        Some(([-8.0, -8.0, -1.0], [58.0, 44.0, 1.0])),
    );

    let compact_icons = IconCullConfig {
        viewport_min_uv: [-100.0, -100.0],
        viewport_max_uv: [100.0, 100.0],
        pixels_per_unit: 12.0, // Triggers IconLodTier::Compact
        max_visible: 32,
    };

    let err_red = [252.0 / 255.0, 165.0 / 255.0, 165.0 / 255.0, 1.0];
    let state = StudioState {
        doc_title: "sketch_diagnostics.calibr".to_string(),
        workspace: WorkspaceMode::Sketch,
        active_tool: Some(CadIcon::Warning),
        theme: ThemeMode::Dark,
        inspector: InspectorPanel::ErrorDetail {
            title: "Sketch Diagnostics".to_string(),
            code: "Over-Constrained / Conflict".to_string(),
            detail: format!(
                "Conflicts ({}):\n1. Inconsistent: Length 72 mm (Top Edge) vs actual 50.000 mm\n2. Redundant: Duplicate Horizontal (Top Edge)\n3. Broken Ref: Projected Edge on edge 4\nRecompute: Deferred on Exit",
                diag.conflicts.len()
            ),
            hint: "Delete conflicting 72 mm constraint or re-attach broken projection edge."
                .to_string(),
        },
        features: vec![FeatureTreeRow {
            id: 1,
            body_id: Some(1),
            icon: CadIcon::Sketch,
            label: "Profile [Over-Constrained]".to_string(),
            suppressed: false,
            rolled_back: false,
            has_error: true,
            is_selected: true,
        }],
        sketch_dof_label: format!(
            "Deferred on Exit | {} conflicts (Compact LOD)",
            diag.conflicts.len()
        ),
        selection_label: "1 Broken Ref".to_string(),
        scene,
        active_sketch: Some((sk, compact_icons)),
        witness_lines: vec![
            ([0.0, 30.0, 0.0], [0.0, 35.0, 0.0], err_red),
            ([50.0, 30.0, 0.0], [50.0, 35.0, 0.0], err_red),
        ],
        colored_callouts: vec![(
            (
                [0.0, 34.0, 0.0],
                [50.0, 34.0, 0.0],
                [25.0, 36.5, 0.0],
                "72.000 mm (CONFLICT: 50 mm)".to_string(),
            ),
            err_red,
        )],
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B06_sketch_conflicts",
        part: "B",
        theme: ThemeMode::Dark,
        filename: "verify/B06_sketch_conflicts.png",
        description: "Orthographic faulty sketch showing Inconsistent red 72 mm conflict, Redundant DM block, broken ProjectedEdgeRef, Compact LOD, and DeferredOnExit",
        state,
    })
}

pub(super) fn shot_b07_sketch_nurbs_holes() -> Result<ShotSpec, AppError> {
    let mut sk = Sketch2d::xy();
    let ctrl_pts = [[0.0, 0.0], [18.0, 26.0], [44.0, -8.0], [62.0, 16.0]];
    let weights = [1.0, 1.4, 1.2, 1.0];
    let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let nurbs = NurbsCurve2d::from_cartesian_weights(3, knots, &ctrl_pts, &weights)?;
    let _sp = sk.add_nurbs(nurbs, false, false)?;
    let _r_side = sk.add_line([62.0, 16.0], [62.0, -14.0], false, false)?;
    let _bot = sk.add_line([62.0, -14.0], [0.0, -14.0], false, false)?;
    let _l_side = sk.add_line([0.0, -14.0], [0.0, 0.0], false, false)?;

    // Construction NURBS control polygon handles
    for pair in ctrl_pts.windows(2) {
        let _ = sk.add_line(pair[0], pair[1], true, true)?;
    }
    for &cp in &ctrl_pts {
        let _ = sk.add_point(cp, true, true)?;
    }

    // Two nested inner circular holes inside the closed outer profile
    let _h1 = sk.add_circle([18.0, -2.0], 5.0, false, false)?;
    let _h2 = sk.add_circle([45.0, -2.0], 4.5, false, false)?;

    let extracted = extract_profiles(&sk)?;

    let mut scene = CadScene::new();
    scene.theme = ThemeMode::Light;
    scene.camera.projection = ProjectionMode::Orthographic;
    scene.camera.snap_view(
        StandardView::Top,
        Some(([-6.0, -20.0, -1.0], [68.0, 30.0, 1.0])),
    );

    let state = StudioState {
        doc_title: "spline_nested_holes.calibr".to_string(),
        workspace: WorkspaceMode::Sketch,
        active_tool: Some(CadIcon::Spline),
        theme: ThemeMode::Light,
        features: vec![FeatureTreeRow {
            id: 1,
            body_id: Some(1),
            icon: CadIcon::Spline,
            label: "NURBS Profile + 2 Holes".to_string(),
            suppressed: false,
            rolled_back: false,
            has_error: false,
            is_selected: true,
        }],
        sketch_dof_label: format!("Extracted Regions: {} (2 inner holes)", extracted.len()),
        selection_label: "Region #0 Selected".to_string(),
        scene,
        active_sketch: Some((sk, IconCullConfig::default())),
        world_callouts: vec![
            (
                [18.0, 26.0, 0.0],
                [18.0, 14.0, 0.0],
                [26.0, 24.0, 0.0],
                "NURBS Degree 3 (w=1.4)".to_string(),
            ),
            (
                [18.0, -2.0, 0.0],
                [23.0, -2.0, 0.0],
                [28.0, -10.0, 0.0],
                "Inner Hole R5.000".to_string(),
            ),
        ],
        ..StudioState::default()
    };

    Ok(ShotSpec {
        id: "B07_sketch_nurbs_holes",
        part: "B",
        theme: ThemeMode::Light,
        filename: "verify/B07_sketch_nurbs_holes.png",
        description: "2D NurbsCurve2d spline control handles and closed profile extraction with nested inner circular holes",
        state,
    })
}
