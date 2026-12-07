//! Pure-Rust IGES 5.3 (ANSI/US PRO/IPO-100-1996) B-Rep and trimmed surface reader and writer.
//!
//! Supports strict 80-column fixed-width `S`/`G`/`D`/`P`/`T` sections, exact NURBS curves (`126`)
//! and surfaces (`128`), analytic lines (`110`) and circular arcs (`100`) with transformation
//! matrices (`124`), trimmed parametric surfaces (`142`/`144`), manifold solid B-Rep objects
//! (`186` + `502`/`504`/`508`/`510`/`514`), and multi-body subfigure assemblies (`308`/`408`).

pub mod reader;
pub mod writer;

use cadr::brep::{BrepModel, ShellId, SolidId};
use serde::{Deserialize, Serialize};

use crate::model::IoUnit;

pub use reader::{import_iges, import_iges_with_config};
pub use writer::{export_iges, export_solid_iges};

/// Width of the data area in Start (`S`), Global (`G`), and Directory Entry (`D`) lines.
pub(crate) const IGES_DATA_WIDTH: usize = 72;
/// Width of the parameter data area in Parameter Data (`P`) lines (columns 1..=64).
pub(crate) const IGES_PARAM_WIDTH: usize = 64;

/// Configuration controlling IGES 5.3 export and import behavior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IgesConfig {
    /// Product identification written into Global (`G`) section fields 3 and 12.
    pub product_name: String,
    /// Author name written into Global (`G`) section field 21.
    pub author: String,
    /// Organization name written into Global (`G`) section field 22.
    pub organization: String,
    /// Length unit used for export (`Millimetre` = flag 2, `Inch` = flag 1, `Metre` = flag 6).
    pub unit: IoUnit,
    /// Model space scale written into Global (`G`) section field 13 (typically `1.0`).
    pub model_space_scale: f64,
    /// Geometric tolerance in millimetres for export resolution and import healing.
    pub tolerance_mm: f64,
    /// Emits companion Type `144`/`142` trimmed parametric surfaces alongside Type `186` solids.
    pub emit_trimmed_surfaces: bool,
    /// Runs tolerant geometry healing (`calibr_step::heal_imported_faces`) during import.
    pub heal_on_import: bool,
}

impl Default for IgesConfig {
    fn default() -> Self {
        Self {
            product_name: "Calibr".to_string(),
            author: "Calibr".to_string(),
            organization: "Calibr".to_string(),
            unit: IoUnit::Millimetre,
            model_space_scale: 1.0,
            tolerance_mm: 1e-4,
            emit_trimmed_surfaces: true,
            heal_on_import: true,
        }
    }
}

/// Result and diagnostics returned by [`import_iges`] and [`import_iges_with_config`].
#[derive(Debug, Clone)]
pub struct IgesImportReport {
    /// Reconstructed B-Rep model in millimetres.
    pub model: BrepModel,
    /// Closed manifold solids recovered from the IGES payload.
    pub solids: Vec<SolidId>,
    /// Open surface shells preserved when faces did not close into a manifold solid.
    pub open_shells: Vec<ShellId>,
    /// IGES unit flag parsed from Global (`G`) section field 14 (`1` = inch, `2` = mm, `6` = meter).
    pub source_unit_flag: i32,
    /// Linear scale factor applied to convert source coordinates into millimetres.
    pub unit_scale_to_mm: f64,
    /// Total number of Directory Entry (`D`) entities parsed.
    pub entity_count: usize,
    /// Non-fatal warnings emitted during parsing, reconstruction, or healing.
    pub warnings: Vec<String>,
}

/// Maps an [`IoUnit`] to its IGES 5.3 Global section unit flag and unit name string.
pub(crate) const fn unit_to_iges_flag_and_name(unit: IoUnit) -> (i32, &'static str) {
    match unit {
        IoUnit::Inch => (1, "IN"),
        IoUnit::Millimetre => (2, "MM"),
        IoUnit::Metre => (6, "M"),
    }
}

/// Maps an IGES 5.3 Global section unit flag to its scale factor into millimetres.
pub(crate) fn iges_unit_flag_to_mm_scale(flag: i32) -> Option<f64> {
    match flag {
        1 => Some(25.4),         // Inches
        2 => Some(1.0),          // Millimetres
        4 => Some(304.8),        // Feet
        5 => Some(1_609_344.0),  // Miles
        6 => Some(1000.0),       // Metres
        7 => Some(1_000_000.0),  // Kilometres
        8 => Some(0.0254),       // Mils (0.001 inch)
        9 => Some(0.001),        // Microns
        10 => Some(10.0),        // Centimetres
        11 => Some(0.000_025_4), // Microinches
        _ => None,
    }
}

/// Formats an ASCII string as an IGES Hollerith literal (`<len>H<chars>`).
pub(crate) fn format_hollerith(text: &str) -> String {
    let clean: String = text
        .chars()
        .map(|c| {
            if c.is_ascii_graphic() || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        String::new()
    } else {
        format!("{}H{}", clean.len(), clean)
    }
}

/// Formats a finite `f64` canonically for IGES Parameter and Global sections.
pub(crate) fn format_iges_f64(value: f64) -> String {
    let v = if value == 0.0 || !value.is_finite() {
        0.0
    } else {
        value
    };
    let s = format!("{v:.12}");
    let trimmed = s.trim_end_matches('0');
    if let Some(stripped) = trimmed.strip_suffix('.') {
        format!("{stripped}.0")
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::IoMesh;
    use cadr::brep::{
        BrepModel, ExtrudeConfig, OriginFeature, Profile2d, ProfileLoop2d, TessellationLod,
        extrude_profile,
    };

    fn make_box_and_cylinder() -> Result<(BrepModel, SolidId, SolidId), Box<dyn std::error::Error>>
    {
        let mut model = BrepModel::new();

        // Box: 20 x 15 x 10 mm -> volume = 3000 mm^3
        let box_profile = Profile2d::xy(
            ProfileLoop2d::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 15.0], [0.0, 15.0]])?,
            vec![],
        )?;
        let (box_solid, _) = extrude_profile(
            &mut model,
            &box_profile,
            ExtrudeConfig::new(10.0, false, OriginFeature::new(1, 0)),
        )?;

        // Cylinder: center (50, 0, 0), radius 8 mm, height 12 mm -> volume = pi * 64 * 12 = 2412.743 mm^3
        let cyl_loop = ProfileLoop2d::circle([50.0, 0.0], 8.0)?;
        let cyl_profile = Profile2d::xy(cyl_loop, vec![])?;
        let (cyl_solid, _) = extrude_profile(
            &mut model,
            &cyl_profile,
            ExtrudeConfig::new(12.0, false, OriginFeature::new(2, 0)),
        )?;

        Ok((model, box_solid, cyl_solid))
    }

    fn check_strict_80_col_and_sections(iges: &str) -> (usize, usize, usize, usize) {
        let lines: Vec<&str> = iges.lines().collect();
        assert!(!lines.is_empty(), "IGES output must not be empty");
        let mut s_count = 0usize;
        let mut g_count = 0usize;
        let mut d_count = 0usize;
        let mut p_count = 0usize;
        let mut t_count = 0usize;

        for (idx, line) in lines.iter().enumerate() {
            assert_eq!(
                line.len(),
                80,
                "IGES line {} must be exactly 80 ASCII columns, got {}: '{line}'",
                idx + 1,
                line.len()
            );
            let sec = line.as_bytes()[72] as char;
            let seq: usize = line[73..80].trim().parse().unwrap_or(usize::MAX);
            match sec {
                'S' => {
                    s_count += 1;
                    assert_eq!(seq, s_count, "S sequence mismatch");
                }
                'G' => {
                    g_count += 1;
                    assert_eq!(seq, g_count, "G sequence mismatch");
                }
                'D' => {
                    d_count += 1;
                    assert_eq!(seq, d_count, "D sequence mismatch");
                }
                'P' => {
                    p_count += 1;
                    assert_eq!(seq, p_count, "P sequence mismatch");
                }
                'T' => {
                    t_count += 1;
                    assert_eq!(seq, 1, "T sequence must be 1");
                    let expected_t = format!(
                        "S{s_count:>7}G{g_count:>7}D{d_count:>7}P{p_count:>7}{:40}T{:>7}",
                        "", 1
                    );
                    assert_eq!(*line, expected_t, "Terminate section counts mismatch");
                }
                other => {
                    assert!(
                        matches!(other, 'S' | 'G' | 'D' | 'P' | 'T'),
                        "unexpected IGES section code '{other}'"
                    );
                }
            }
        }
        assert_eq!(t_count, 1, "IGES must have exactly 1 Terminate line");
        assert!(
            d_count > 0 && d_count.is_multiple_of(2),
            "D lines must be paired"
        );
        (s_count, g_count, d_count, p_count)
    }

    fn collect_de_entity_types(iges: &str) -> Vec<i32> {
        let mut types = Vec::new();
        for line in iges.lines() {
            if line.len() == 80 && line.as_bytes()[72] == b'D' {
                let seq: usize = line[73..80].trim().parse().unwrap_or(0);
                if seq % 2 == 1
                    && let Ok(et) = line[0..8].trim().parse::<i32>()
                {
                    types.push(et);
                }
            }
        }
        types
    }

    #[test]
    fn iges_roundtrip_box_and_cylinder_solid() -> Result<(), Box<dyn std::error::Error>> {
        let (model, box_solid, cyl_solid) = make_box_and_cylinder()?;
        let expected_box_vol = 20.0 * 15.0 * 10.0;
        let expected_cyl_vol = std::f64::consts::PI * 8.0 * 8.0 * 12.0;
        let expected_total_vol = expected_box_vol + expected_cyl_vol;

        let orig_box_mesh =
            IoMesh::from_solid("box", &model, box_solid, TessellationLod::Fine, None)?;
        let orig_cyl_mesh =
            IoMesh::from_solid("cyl", &model, cyl_solid, TessellationLod::Fine, None)?;
        assert!((orig_box_mesh.signed_volume() - expected_box_vol).abs() / expected_box_vol < 0.01);
        assert!((orig_cyl_mesh.signed_volume() - expected_cyl_vol).abs() / expected_cyl_vol < 0.01);

        let cfg = IgesConfig::default();
        let iges_text = export_iges(&model, &cfg)?;

        // Verify strict 80-col formatting and exact S/G/D/P/T counts.
        let (s_cnt, g_cnt, d_cnt, p_cnt) = check_strict_80_col_and_sections(&iges_text);
        assert!(s_cnt >= 1);
        assert!(g_cnt >= 1);
        assert!(d_cnt >= 10);
        assert!(p_cnt >= 5);

        // Verify presence of 186 (MSBO), 144 (Trimmed Surface), 128 (NURBS Surface), and 308/408.
        let entity_types = collect_de_entity_types(&iges_text);
        assert!(
            entity_types.contains(&186),
            "expected Type 186 MSBO entities"
        );
        assert!(
            entity_types.contains(&144),
            "expected Type 144 Trimmed Surface entities"
        );
        assert!(
            entity_types.contains(&128),
            "expected Type 128 NURBS Surface entities"
        );
        assert!(
            entity_types.contains(&308),
            "expected Type 308 Subfigure Definition"
        );
        assert!(
            entity_types.contains(&408),
            "expected Type 408 Subfigure Instance"
        );

        // Re-import via import_iges and verify watertight solids and volume < 1% error.
        let report = import_iges(&iges_text)?;
        assert_eq!(report.source_unit_flag, 2);
        assert!((report.unit_scale_to_mm - 1.0).abs() < 1e-12);
        assert_eq!(
            report.solids.len(),
            2,
            "expected 2 watertight solids after IGES round-trip, got {} solids and {} open shells (warnings: {:?})",
            report.solids.len(),
            report.open_shells.len(),
            report.warnings
        );
        assert!(report.open_shells.is_empty());

        let mut total_imported_vol = 0.0_f64;
        let mut vols = Vec::new();
        for &sid in &report.solids {
            let mesh = IoMesh::from_solid("imp", &report.model, sid, TessellationLod::Fine, None)?;
            let vol = mesh.signed_volume();
            assert!(
                vol > 0.0,
                "imported solid must have positive outward volume, got {vol}"
            );
            vols.push(vol);
            total_imported_vol += vol;
        }
        vols.sort_by(|a, b| a.total_cmp(b));
        let rel_total = (total_imported_vol - expected_total_vol).abs() / expected_total_vol;
        assert!(
            rel_total < 0.01,
            "total volume mismatch: expected {expected_total_vol}, got {total_imported_vol} (rel={rel_total})"
        );
        let rel_cyl = (vols[0] - expected_cyl_vol).abs() / expected_cyl_vol;
        let rel_box = (vols[1] - expected_box_vol).abs() / expected_box_vol;
        assert!(
            rel_cyl < 0.01,
            "cylinder volume mismatch: expected {expected_cyl_vol}, got {}",
            vols[0]
        );
        assert!(
            rel_box < 0.01,
            "box volume mismatch: expected {expected_box_vol}, got {}",
            vols[1]
        );

        Ok(())
    }

    #[test]
    fn iges_roundtrip_unit_scaling_inches_to_mm() -> Result<(), Box<dyn std::error::Error>> {
        let mut model = BrepModel::new();
        // 1 inch x 2 inch x 3 inch box stored in mm: 25.4 x 50.8 x 76.2 mm.
        let w = 25.4;
        let d = 50.8;
        let h = 76.2;
        let prof = Profile2d::xy(
            ProfileLoop2d::polygon(&[[0.0, 0.0], [w, 0.0], [w, d], [0.0, d]])?,
            vec![],
        )?;
        let (solid, _) = extrude_profile(
            &mut model,
            &prof,
            ExtrudeConfig::new(h, false, OriginFeature::new(10, 0)),
        )?;

        let cfg = IgesConfig {
            unit: IoUnit::Inch,
            ..IgesConfig::default()
        };
        let iges_text = export_solid_iges(&model, solid, &cfg)?;
        check_strict_80_col_and_sections(&iges_text);

        let report = import_iges(&iges_text)?;
        assert_eq!(report.source_unit_flag, 1, "expected IGES inch unit flag 1");
        assert!(
            (report.unit_scale_to_mm - 25.4).abs() < 1e-12,
            "expected unit scale 25.4, got {}",
            report.unit_scale_to_mm
        );
        assert_eq!(report.solids.len(), 1);

        let imp_mesh = IoMesh::from_solid(
            "inch_box",
            &report.model,
            report.solids[0],
            TessellationLod::Fine,
            None,
        )?;
        let (min, max) = imp_mesh.bounding_box().ok_or("missing bounding box")?;
        assert!((min[0] - 0.0).abs() < 1e-4);
        assert!((min[1] - 0.0).abs() < 1e-4);
        assert!((min[2] - 0.0).abs() < 1e-4);
        assert!((max[0] - w).abs() < 1e-4, "expected X={w}, got {}", max[0]);
        assert!((max[1] - d).abs() < 1e-4, "expected Y={d}, got {}", max[1]);
        assert!((max[2] - h).abs() < 1e-4, "expected Z={h}, got {}", max[2]);

        let expected_vol = w * d * h;
        let got_vol = imp_mesh.signed_volume();
        assert!(
            (got_vol - expected_vol).abs() / expected_vol < 0.01,
            "volume mismatch: expected {expected_vol}, got {got_vol}"
        );
        Ok(())
    }
}
