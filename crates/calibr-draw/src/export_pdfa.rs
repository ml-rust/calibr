//! Pure-Rust deterministic ISO 19005-2 (PDF/A-2b) vector drawing sheet exporter.
//!
//! Renders curves with exact cubic Bezier circular arcs (`kappa = 4/3 * tan(sweep/4)`), draws
//! all dimension, table, GD&T, and title-block text via self-contained geometric vector glyph
//! strokes, and embeds an aligned invisible Type3 `/F1` font layer (`3 Tr`) with `/ToUnicode`
//! CMap so PDF viewers and `pdftotext` can search and select every callout.

use std::f64::consts::{FRAC_PI_2, TAU};
use std::fmt::Write as _;
use std::io::Write as _;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use crate::annotations::{DrawingSheet, SheetOverlay, SheetText, StyledSheetText, TextAlignment};
use crate::error::DrawError;
use crate::sheet::CtbPlotStyle;
use crate::util::{canon_f64, group_sheet_curves_by_layer, sample_nurbs2d, xml_escape};
use crate::view::{DrawingLayer, ViewCurve2d};

const MM_TO_PT: f64 = 72.0 / 25.4;
const TYPE3_FIRST_CHAR: u32 = 32;
const TYPE3_LAST_CHAR: u32 = 130;
const TYPE3_ADVANCE_UNITS: u32 = 680;

const LAYER_ORDER: [DrawingLayer; 10] = [
    DrawingLayer::Border,
    DrawingLayer::Visible,
    DrawingLayer::Hidden,
    DrawingLayer::Center,
    DrawingLayer::BendUp,
    DrawingLayer::BendDown,
    DrawingLayer::Hatch,
    DrawingLayer::Dim,
    DrawingLayer::Gdt,
    DrawingLayer::Text,
];

/// Exports `sheet` as a deterministic, self-contained ISO 19005-2 (`PDF/A-2b`) vector document.
pub fn export_sheet_pdfa2b(sheet: &DrawingSheet) -> Result<Vec<u8>, DrawError> {
    export_sheets_pdfa2b(std::slice::from_ref(sheet))
}

/// Exports one or more `sheets` as a deterministic, multi-page ISO 19005-2 (`PDF/A-2b`) vector
/// document with one `/Page` and Flate-compressed vector content stream per sheet.
pub fn export_sheets_pdfa2b(sheets: &[DrawingSheet]) -> Result<Vec<u8>, DrawError> {
    if sheets.is_empty() {
        return Err(DrawError::Export(
            "cannot export PDF/A-2b with zero drawing sheets".to_string(),
        ));
    }

    let mut page_data: Vec<(f64, f64, Vec<u8>)> = Vec::with_capacity(sheets.len());
    let mut total_stream_bytes = 0usize;
    let mut id_hasher = blake3::Hasher::new();
    id_hasher.update(b"calibr-pdfa2b-v1");

    for sheet in sheets {
        let [width_mm, height_mm] = sheet.size.dimensions_mm();
        if !width_mm.is_finite() || !height_mm.is_finite() || width_mm <= 0.0 || height_mm <= 0.0 {
            return Err(DrawError::Export(
                "drawing sheet dimensions must be finite and positive".to_string(),
            ));
        }
        let overlay = sheet.collect_sheet_overlay()?;
        let raw_stream = build_content_stream(sheet, overlay)?;
        let compressed_stream = zlib_compress(raw_stream.as_bytes())?;
        id_hasher.update(&width_mm.to_bits().to_le_bytes());
        id_hasher.update(&height_mm.to_bits().to_le_bytes());
        id_hasher.update(&compressed_stream);
        total_stream_bytes += compressed_stream.len();
        page_data.push((width_mm * MM_TO_PT, height_mm * MM_TO_PT, compressed_stream));
    }

    let xmp = build_xmp_metadata(&sheets[0]);
    let icc_raw = build_minimal_srgb_icc_profile();
    let icc_compressed = zlib_compress(&icc_raw)?;
    let cmap_str = build_type3_tounicode_cmap();

    id_hasher.update(cmap_str.as_bytes());
    id_hasher.update(xmp.as_bytes());
    id_hasher.update(&icc_compressed);
    let digest = id_hasher.finalize();
    let mut file_id = String::with_capacity(32);
    for &byte in &digest.as_bytes()[..16] {
        let _ = write!(file_id, "{byte:02x}");
    }

    let page_count = page_data.len();
    let font_id = 3 + 2 * page_count;
    let enc_id = font_id + 1;
    let charprocs_id = font_id + 2;
    let glyph_id = font_id + 3;
    let cmap_id = font_id + 4;
    let meta_id = font_id + 5;
    let intent_id = font_id + 6;
    let icc_id = font_id + 7;
    let total_objects = icc_id;

    let mut pdf = Vec::with_capacity(6144 + total_stream_bytes + icc_compressed.len());
    pdf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");

    let mut offsets = vec![0usize; total_objects + 1];

    // Object 1: Catalog
    offsets[1] = pdf.len();
    let catalog_obj = format!(
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R /Metadata {meta_id} 0 R /OutputIntents [{intent_id} 0 R] >>\nendobj\n"
    );
    pdf.extend_from_slice(catalog_obj.as_bytes());

    // Object 2: Pages
    offsets[2] = pdf.len();
    let mut kids = String::new();
    for idx in 0..page_count {
        if idx > 0 {
            kids.push(' ');
        }
        let page_obj_id = 3 + 2 * idx;
        let _ = write!(kids, "{page_obj_id} 0 R");
    }
    let pages_obj =
        format!("2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {page_count} >>\nendobj\n");
    pdf.extend_from_slice(pages_obj.as_bytes());

    // Objects 3 .. 3 + 2*N - 1: alternating Page and Flate content stream per sheet
    for (idx, (width_pt, height_pt, compressed_stream)) in page_data.into_iter().enumerate() {
        let page_obj_id = 3 + 2 * idx;
        let content_obj_id = page_obj_id + 1;

        offsets[page_obj_id] = pdf.len();
        let page_obj = format!(
            "{page_obj_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] /Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_obj_id} 0 R >>\nendobj\n",
            fmt_pdf_f64(width_pt),
            fmt_pdf_f64(height_pt),
        );
        pdf.extend_from_slice(page_obj.as_bytes());

        offsets[content_obj_id] = pdf.len();
        let content_hdr = format!(
            "{content_obj_id} 0 obj\n<< /Length {} /Filter /FlateDecode >>\nstream\n",
            compressed_stream.len()
        );
        pdf.extend_from_slice(content_hdr.as_bytes());
        pdf.extend_from_slice(&compressed_stream);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    }

    // Object font_id: Embedded Type3 searchable invisible-text font (/F1)
    let mut widths_str = String::with_capacity(4 * 99);
    let mut diff_str = String::with_capacity(6 * 99);
    let mut charprocs_entries = String::with_capacity(14 * 99);
    for code in TYPE3_FIRST_CHAR..=TYPE3_LAST_CHAR {
        if code > TYPE3_FIRST_CHAR {
            widths_str.push(' ');
        }
        let _ = write!(widths_str, "{TYPE3_ADVANCE_UNITS}");
        let _ = write!(diff_str, " /g{code:02x}");
        let _ = write!(charprocs_entries, " /g{code:02x} {glyph_id} 0 R");
    }

    offsets[font_id] = pdf.len();
    let font_obj = format!(
        "{font_id} 0 obj\n<< /Type /Font /Subtype /Type3 /Name /F1 /FontBBox [0 -200 1000 1000] /FontMatrix [0.001 0 0 0.001 0 0] /Resources << >> /Encoding {enc_id} 0 R /FirstChar {TYPE3_FIRST_CHAR} /LastChar {TYPE3_LAST_CHAR} /Widths [{widths_str}] /CharProcs {charprocs_id} 0 R /ToUnicode {cmap_id} 0 R >>\nendobj\n"
    );
    pdf.extend_from_slice(font_obj.as_bytes());

    offsets[enc_id] = pdf.len();
    let enc_obj = format!(
        "{enc_id} 0 obj\n<< /Type /Encoding /Differences [{TYPE3_FIRST_CHAR}{diff_str}] >>\nendobj\n"
    );
    pdf.extend_from_slice(enc_obj.as_bytes());

    offsets[charprocs_id] = pdf.len();
    let charprocs_obj = format!("{charprocs_id} 0 obj\n<<{charprocs_entries} >>\nendobj\n");
    pdf.extend_from_slice(charprocs_obj.as_bytes());

    offsets[glyph_id] = pdf.len();
    let glyph_stream = b"680 0 d0";
    let glyph_hdr = format!(
        "{glyph_id} 0 obj\n<< /Length {} >>\nstream\n",
        glyph_stream.len()
    );
    pdf.extend_from_slice(glyph_hdr.as_bytes());
    pdf.extend_from_slice(glyph_stream);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    offsets[cmap_id] = pdf.len();
    let cmap_hdr = format!(
        "{cmap_id} 0 obj\n<< /Length {} >>\nstream\n",
        cmap_str.len()
    );
    pdf.extend_from_slice(cmap_hdr.as_bytes());
    pdf.extend_from_slice(cmap_str.as_bytes());
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    // Object meta_id: Uncompressed PDF/A-2b XMP metadata stream
    offsets[meta_id] = pdf.len();
    let meta_hdr = format!(
        "{meta_id} 0 obj\n<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n",
        xmp.len()
    );
    pdf.extend_from_slice(meta_hdr.as_bytes());
    pdf.extend_from_slice(xmp.as_bytes());
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    // Object intent_id: OutputIntent (/GTS_PDFA2)
    offsets[intent_id] = pdf.len();
    let intent_obj = format!(
        "{intent_id} 0 obj\n<< /Type /OutputIntent /S /GTS_PDFA2 /OutputConditionIdentifier (sRGB IEC61966-2.1) /RegistryName (http://www.color.org) /Info (sRGB IEC61966-2.1) /DestOutputProfile {icc_id} 0 R >>\nendobj\n"
    );
    pdf.extend_from_slice(intent_obj.as_bytes());

    // Object icc_id: Embedded compressed sRGB ICC profile
    offsets[icc_id] = pdf.len();
    let icc_hdr = format!(
        "{icc_id} 0 obj\n<< /N 3 /Length {} /Filter /FlateDecode >>\nstream\n",
        icc_compressed.len()
    );
    pdf.extend_from_slice(icc_hdr.as_bytes());
    pdf.extend_from_slice(&icc_compressed);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let xref_size = total_objects + 1;
    let xref_offset = pdf.len();
    let xref_hdr = format!("xref\n0 {xref_size}\n0000000000 65535 f \n");
    pdf.extend_from_slice(xref_hdr.as_bytes());
    for &off in &offsets[1..=total_objects] {
        let entry = format!("{off:010} 00000 n \n");
        pdf.extend_from_slice(entry.as_bytes());
    }

    let trailer = format!(
        "trailer\n<< /Size {xref_size} /Root 1 0 R /ID [<{file_id}><{file_id}>] >>\nstartxref\n{xref_offset}\n%%EOF\n"
    );
    pdf.extend_from_slice(trailer.as_bytes());

    Ok(pdf)
}

fn build_content_stream(sheet: &DrawingSheet, overlay: SheetOverlay) -> Result<String, DrawError> {
    let by_layer = group_sheet_curves_by_layer(sheet, overlay.curves);

    let mut s = String::with_capacity(8192);
    let _ = writeln!(s, "q");
    let _ = writeln!(s, "1 J 1 j");
    let scale_str = fmt_pdf_f64(MM_TO_PT);
    let _ = writeln!(s, "{scale_str} 0 0 {scale_str} 0 0 cm");

    for layer in LAYER_ORDER {
        let Some(curves) = by_layer.get(&layer) else {
            continue;
        };
        if curves.is_empty() {
            continue;
        }
        write_layer_state(&mut s, layer, sheet.plot_style.as_ref());
        for curve in curves {
            write_pdf_curve(&mut s, curve)?;
        }
    }

    if !overlay.texts.is_empty() || !overlay.styled_texts.is_empty() {
        write_layer_state(&mut s, DrawingLayer::Text, sheet.plot_style.as_ref());
        for t in &overlay.texts {
            write_stroked_text(&mut s, t);
        }
        for t in &overlay.styled_texts {
            write_stroked_styled_text(&mut s, t);
        }
    }

    let _ = writeln!(s, "Q");
    Ok(s)
}

fn write_layer_state(out: &mut String, layer: DrawingLayer, plot_style: Option<&CtbPlotStyle>) {
    let (default_rgb, default_w, dash) = match layer {
        DrawingLayer::Visible => ([18u8, 23, 38], 0.35, "[] 0 d"),
        DrawingLayer::Hidden => ([74, 84, 99], 0.18, "[3 2] 0 d"),
        DrawingLayer::Center => ([219, 38, 38], 0.18, "[6 2 1 2] 0 d"),
        DrawingLayer::BendUp => ([38, 99, 235], 0.25, "[4 2] 0 d"),
        DrawingLayer::BendDown => ([235, 89, 13], 0.25, "[4 2 1 2] 0 d"),
        DrawingLayer::Hatch => ([107, 115, 128], 0.15, "[] 0 d"),
        DrawingLayer::Dim => ([3, 105, 161], 0.18, "[] 0 d"),
        DrawingLayer::Gdt => ([125, 59, 237], 0.22, "[] 0 d"),
        DrawingLayer::Border => ([18, 23, 38], 0.25, "[] 0 d"),
        DrawingLayer::Text => ([18, 23, 38], 0.20, "[] 0 d"),
    };
    let (rgb, w) = if let Some(ctb) = plot_style {
        ctb.resolve_layer(layer, default_rgb, default_w)
    } else {
        (default_rgb, default_w)
    };
    let r = (rgb[0] as f64) / 255.0;
    let g = (rgb[1] as f64) / 255.0;
    let b = (rgb[2] as f64) / 255.0;
    let _ = writeln!(
        out,
        "{:.2} {:.2} {:.2} RG {} w {dash}",
        r,
        g,
        b,
        fmt_pdf_f64(w)
    );
}

fn write_pdf_curve(out: &mut String, curve: &ViewCurve2d) -> Result<(), DrawError> {
    match curve {
        ViewCurve2d::Line { a, b } => {
            let _ = writeln!(
                out,
                "{} {} m {} {} l S",
                fmt_pdf_f64(a[0]),
                fmt_pdf_f64(a[1]),
                fmt_pdf_f64(b[0]),
                fmt_pdf_f64(b[1]),
            );
        }
        ViewCurve2d::Circle { center, radius } => {
            write_pdf_arc(out, *center, *radius, 0.0, TAU, true);
        }
        ViewCurve2d::Arc {
            center,
            radius,
            start_angle,
            sweep,
        } => {
            if sweep.abs() <= 1e-9 {
                return Ok(());
            }
            let closed = (sweep.abs() - TAU).abs() <= 1e-6;
            write_pdf_arc(out, *center, *radius, *start_angle, *sweep, closed);
        }
        ViewCurve2d::Nurbs(nc) => {
            let pts = sample_nurbs2d(nc)?;
            if let Some(first) = pts.first() {
                let _ = write!(out, "{} {} m", fmt_pdf_f64(first[0]), fmt_pdf_f64(first[1]));
                for p in pts.iter().skip(1) {
                    let _ = write!(out, " {} {} l", fmt_pdf_f64(p[0]), fmt_pdf_f64(p[1]));
                }
                let _ = writeln!(out, " S");
            }
        }
    }
    Ok(())
}

/// Emits exact cubic Bezier arc segments with `kappa = 4/3 * tan(dtheta / 4)`.
fn write_pdf_arc(
    out: &mut String,
    center: [f64; 2],
    radius: f64,
    start_angle: f64,
    sweep: f64,
    closed: bool,
) {
    let n_segs = ((sweep.abs() / FRAC_PI_2).ceil() as usize).clamp(1, 16);
    let dtheta = sweep / (n_segs as f64);
    let kappa = (4.0 / 3.0) * (0.25 * dtheta).tan();

    let p0 = [
        center[0] + radius * start_angle.cos(),
        center[1] + radius * start_angle.sin(),
    ];
    let _ = writeln!(out, "{} {} m", fmt_pdf_f64(p0[0]), fmt_pdf_f64(p0[1]));

    for k in 0..n_segs {
        let a0 = start_angle + (k as f64) * dtheta;
        let a1 = a0 + dtheta;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let cp1 = [
            center[0] + radius * (c0 - kappa * s0),
            center[1] + radius * (s0 + kappa * c0),
        ];
        let cp2 = [
            center[0] + radius * (c1 + kappa * s1),
            center[1] + radius * (s1 - kappa * c1),
        ];
        let end = [center[0] + radius * c1, center[1] + radius * s1];
        let _ = writeln!(
            out,
            "{} {} {} {} {} {} c",
            fmt_pdf_f64(cp1[0]),
            fmt_pdf_f64(cp1[1]),
            fmt_pdf_f64(cp2[0]),
            fmt_pdf_f64(cp2[1]),
            fmt_pdf_f64(end[0]),
            fmt_pdf_f64(end[1]),
        );
    }

    if closed {
        let _ = writeln!(out, "h S");
    } else {
        let _ = writeln!(out, "S");
    }
}

fn build_type3_tounicode_cmap() -> &'static str {
    concat!(
        "/CIDInit /ProcSet findresource begin\n",
        "12 dict begin\n",
        "begincmap\n",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n",
        "/CMapName /Adobe-Identity-UCS def\n",
        "/CMapType 2 def\n",
        "1 begincodespacerange\n",
        "<20> <82>\n",
        "endcodespacerange\n",
        "1 beginbfrange\n",
        "<20> <7E> <0020>\n",
        "endbfrange\n",
        "4 beginbfchar\n",
        "<7F> <0020>\n",
        "<80> <00D8>\n",
        "<81> <00B1>\n",
        "<82> <00B0>\n",
        "endbfchar\n",
        "endcmap\n",
        "CMapName currentdict /CMap defineresource pop\n",
        "end\n",
        "end\n",
    )
}

fn encode_pdf_text_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            ' '..='~' => out.push(ch),
            'Ø' => out.push_str("\\200"),
            '±' => out.push_str("\\201"),
            '°' => out.push_str("\\202"),
            '\n' | '\r' | '\t' => out.push(' '),
            _ => out.push('?'),
        }
    }
    out
}

fn write_stroked_text(out: &mut String, t: &SheetText) {
    let h = t.height_mm;
    if !h.is_finite() || h <= 0.0 || !t.pos[0].is_finite() || !t.pos[1].is_finite() {
        return;
    }
    let advance = 0.68 * h;
    let glyph_w = 0.52 * h;
    let char_count = t.text.chars().count();
    let total_w = if char_count == 0 {
        0.0
    } else {
        ((char_count - 1) as f64) * advance + glyph_w
    };
    let mut cursor_x = if t.align_center {
        t.pos[0] - 0.5 * total_w
    } else {
        t.pos[0]
    };
    let base_y = t.pos[1];

    let encoded = encode_pdf_text_literal(&t.text);
    if !encoded.is_empty() {
        let _ = writeln!(
            out,
            "BT /F1 {} Tf 3 Tr 1 0 0 1 {} {} Tm ({encoded}) Tj ET",
            fmt_pdf_f64(h),
            fmt_pdf_f64(cursor_x),
            fmt_pdf_f64(base_y),
        );
    }

    let _ = writeln!(out, "{} w", fmt_pdf_f64((0.08 * h).clamp(0.10, 0.35)));
    for ch in t.text.chars() {
        let strokes = vector_glyph_strokes(ch);
        for poly in strokes {
            if let Some(&first) = poly.first() {
                let _ = write!(
                    out,
                    "{} {} m",
                    fmt_pdf_f64(cursor_x + first.0 * glyph_w),
                    fmt_pdf_f64(base_y + first.1 * h),
                );
                for &pt in poly.iter().skip(1) {
                    let _ = write!(
                        out,
                        " {} {} l",
                        fmt_pdf_f64(cursor_x + pt.0 * glyph_w),
                        fmt_pdf_f64(base_y + pt.1 * h),
                    );
                }
                let _ = writeln!(out, " S");
            }
        }
        cursor_x += advance;
    }
}

fn write_stroked_styled_text(out: &mut String, t: &StyledSheetText) {
    let h = t.height_mm;
    if !h.is_finite()
        || h <= 0.0
        || !t.pos[0].is_finite()
        || !t.pos[1].is_finite()
        || !t.rotation_deg.is_finite()
    {
        return;
    }
    let advance = 0.68 * h;
    let glyph_w = 0.52 * h;
    let char_count = t.text.chars().count();
    let total_w = if char_count == 0 {
        0.0
    } else {
        ((char_count - 1) as f64) * advance + glyph_w
    };
    let start_local_x = match t.alignment {
        TextAlignment::Left => 0.0,
        TextAlignment::Center => -0.5 * total_w,
        TextAlignment::Right => -total_w,
    };
    let (sin_r, cos_r) = t.rotation_deg.to_radians().sin_cos();
    let map_pt = |lx: f64, ly: f64| -> [f64; 2] {
        [
            t.pos[0] + lx * cos_r - ly * sin_r,
            t.pos[1] + lx * sin_r + ly * cos_r,
        ]
    };

    let encoded = encode_pdf_text_literal(&t.text);
    if !encoded.is_empty() {
        let origin = map_pt(start_local_x, 0.0);
        let _ = writeln!(
            out,
            "BT /F1 {} Tf 3 Tr {} {} {} {} {} {} Tm ({encoded}) Tj ET",
            fmt_pdf_f64(h),
            fmt_pdf_f64(cos_r),
            fmt_pdf_f64(sin_r),
            fmt_pdf_f64(-sin_r),
            fmt_pdf_f64(cos_r),
            fmt_pdf_f64(origin[0]),
            fmt_pdf_f64(origin[1]),
        );
    }

    let _ = writeln!(out, "{} w", fmt_pdf_f64((0.08 * h).clamp(0.10, 0.35)));
    let mut local_x = start_local_x;
    for ch in t.text.chars() {
        let strokes = vector_glyph_strokes(ch);
        for poly in strokes {
            if let Some(&first) = poly.first() {
                let p0 = map_pt(local_x + first.0 * glyph_w, first.1 * h);
                let _ = write!(out, "{} {} m", fmt_pdf_f64(p0[0]), fmt_pdf_f64(p0[1]));
                for &pt in poly.iter().skip(1) {
                    let p = map_pt(local_x + pt.0 * glyph_w, pt.1 * h);
                    let _ = write!(out, " {} {} l", fmt_pdf_f64(p[0]), fmt_pdf_f64(p[1]));
                }
                let _ = writeln!(out, " S");
            }
        }
        local_x += advance;
    }
}

type GlyphPoly = &'static [(f64, f64)];
type GlyphDef = &'static [GlyphPoly];

/// Self-contained normalized single-stroke geometric vector glyph table in `[0..1] x [0..1]`.
fn vector_glyph_strokes(ch: char) -> GlyphDef {
    match ch {
        ' ' | '\t' | '\n' | '\r' => &[],
        '0' => &[
            &[
                (0.15, 0.0),
                (0.85, 0.0),
                (1.0, 0.2),
                (1.0, 0.8),
                (0.85, 1.0),
                (0.15, 1.0),
                (0.0, 0.8),
                (0.0, 0.2),
                (0.15, 0.0),
            ],
            &[(0.1, 0.15), (0.9, 0.85)],
        ],
        '1' => &[
            &[(0.2, 0.75), (0.5, 1.0), (0.5, 0.0)],
            &[(0.15, 0.0), (0.85, 0.0)],
        ],
        '2' => &[&[
            (0.0, 0.8),
            (0.2, 1.0),
            (0.8, 1.0),
            (1.0, 0.8),
            (1.0, 0.55),
            (0.0, 0.0),
            (1.0, 0.0),
        ]],
        '3' => &[&[
            (0.0, 0.85),
            (0.2, 1.0),
            (0.8, 1.0),
            (1.0, 0.8),
            (1.0, 0.6),
            (0.4, 0.5),
            (1.0, 0.4),
            (1.0, 0.2),
            (0.8, 0.0),
            (0.2, 0.0),
            (0.0, 0.15),
        ]],
        '4' => &[&[(0.8, 0.0), (0.8, 1.0), (0.0, 0.3), (1.0, 0.3)]],
        '5' => &[&[
            (1.0, 1.0),
            (0.0, 1.0),
            (0.0, 0.55),
            (0.8, 0.55),
            (1.0, 0.35),
            (1.0, 0.15),
            (0.8, 0.0),
            (0.15, 0.0),
            (0.0, 0.15),
        ]],
        '6' => &[&[
            (0.9, 0.88),
            (0.7, 1.0),
            (0.25, 1.0),
            (0.0, 0.75),
            (0.0, 0.2),
            (0.2, 0.0),
            (0.8, 0.0),
            (1.0, 0.2),
            (1.0, 0.45),
            (0.8, 0.6),
            (0.0, 0.6),
        ]],
        '7' => &[&[(0.0, 1.0), (1.0, 1.0), (0.35, 0.0)]],
        '8' => &[&[
            (0.2, 0.52),
            (0.0, 0.7),
            (0.0, 0.85),
            (0.2, 1.0),
            (0.8, 1.0),
            (1.0, 0.85),
            (1.0, 0.7),
            (0.8, 0.52),
            (0.2, 0.52),
            (0.0, 0.35),
            (0.0, 0.15),
            (0.2, 0.0),
            (0.8, 0.0),
            (1.0, 0.15),
            (1.0, 0.35),
            (0.8, 0.52),
        ]],
        '9' => &[&[
            (1.0, 0.45),
            (0.2, 0.45),
            (0.0, 0.6),
            (0.0, 0.85),
            (0.2, 1.0),
            (0.8, 1.0),
            (1.0, 0.85),
            (1.0, 0.2),
            (0.75, 0.0),
            (0.2, 0.0),
        ]],
        'A' => &[
            &[(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)],
            &[(0.2, 0.35), (0.8, 0.35)],
        ],
        'B' => &[
            &[
                (0.0, 0.0),
                (0.0, 1.0),
                (0.75, 1.0),
                (0.95, 0.85),
                (0.95, 0.65),
                (0.75, 0.52),
                (0.0, 0.52),
            ],
            &[
                (0.75, 0.52),
                (1.0, 0.38),
                (1.0, 0.15),
                (0.75, 0.0),
                (0.0, 0.0),
            ],
        ],
        'C' => &[&[
            (1.0, 0.85),
            (0.8, 1.0),
            (0.2, 1.0),
            (0.0, 0.8),
            (0.0, 0.2),
            (0.2, 0.0),
            (0.8, 0.0),
            (1.0, 0.15),
        ]],
        'D' => &[&[
            (0.0, 0.0),
            (0.0, 1.0),
            (0.7, 1.0),
            (1.0, 0.75),
            (1.0, 0.25),
            (0.7, 0.0),
            (0.0, 0.0),
        ]],
        'E' => &[
            &[(1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)],
            &[(0.0, 0.52), (0.75, 0.52)],
        ],
        'F' => &[
            &[(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
            &[(0.0, 0.52), (0.75, 0.52)],
        ],
        'G' => &[&[
            (1.0, 0.85),
            (0.8, 1.0),
            (0.2, 1.0),
            (0.0, 0.8),
            (0.0, 0.2),
            (0.2, 0.0),
            (0.85, 0.0),
            (1.0, 0.2),
            (1.0, 0.45),
            (0.55, 0.45),
        ]],
        'H' => &[
            &[(0.0, 0.0), (0.0, 1.0)],
            &[(1.0, 0.0), (1.0, 1.0)],
            &[(0.0, 0.5), (1.0, 0.5)],
        ],
        'I' => &[
            &[(0.2, 1.0), (0.8, 1.0)],
            &[(0.5, 1.0), (0.5, 0.0)],
            &[(0.2, 0.0), (0.8, 0.0)],
        ],
        'J' => &[
            &[(0.2, 1.0), (0.9, 1.0)],
            &[(0.8, 1.0), (0.8, 0.2), (0.6, 0.0), (0.2, 0.0), (0.0, 0.2)],
        ],
        'K' => &[
            &[(0.0, 0.0), (0.0, 1.0)],
            &[(1.0, 1.0), (0.0, 0.45), (1.0, 0.0)],
        ],
        'L' => &[&[(0.0, 1.0), (0.0, 0.0), (1.0, 0.0)]],
        'M' => &[&[(0.0, 0.0), (0.0, 1.0), (0.5, 0.35), (1.0, 1.0), (1.0, 0.0)]],
        'N' => &[&[(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]],
        'O' => &[&[
            (0.2, 0.0),
            (0.8, 0.0),
            (1.0, 0.2),
            (1.0, 0.8),
            (0.8, 1.0),
            (0.2, 1.0),
            (0.0, 0.8),
            (0.0, 0.2),
            (0.2, 0.0),
        ]],
        'P' => &[&[
            (0.0, 0.0),
            (0.0, 1.0),
            (0.8, 1.0),
            (1.0, 0.85),
            (1.0, 0.6),
            (0.8, 0.48),
            (0.0, 0.48),
        ]],
        'Q' => &[
            &[
                (0.2, 0.0),
                (0.8, 0.0),
                (1.0, 0.2),
                (1.0, 0.8),
                (0.8, 1.0),
                (0.2, 1.0),
                (0.0, 0.8),
                (0.0, 0.2),
                (0.2, 0.0),
            ],
            &[(0.6, 0.25), (1.0, 0.0)],
        ],
        'R' => &[
            &[
                (0.0, 0.0),
                (0.0, 1.0),
                (0.8, 1.0),
                (1.0, 0.85),
                (1.0, 0.6),
                (0.8, 0.48),
                (0.0, 0.48),
            ],
            &[(0.45, 0.48), (1.0, 0.0)],
        ],
        'S' => &[&[
            (1.0, 0.85),
            (0.8, 1.0),
            (0.2, 1.0),
            (0.0, 0.85),
            (0.0, 0.65),
            (0.2, 0.52),
            (0.8, 0.48),
            (1.0, 0.35),
            (1.0, 0.15),
            (0.8, 0.0),
            (0.2, 0.0),
            (0.0, 0.15),
        ]],
        'T' => &[&[(0.0, 1.0), (1.0, 1.0)], &[(0.5, 1.0), (0.5, 0.0)]],
        'U' => &[&[
            (0.0, 1.0),
            (0.0, 0.2),
            (0.2, 0.0),
            (0.8, 0.0),
            (1.0, 0.2),
            (1.0, 1.0),
        ]],
        'V' => &[&[(0.0, 1.0), (0.5, 0.0), (1.0, 1.0)]],
        'W' => &[&[(0.0, 1.0), (0.25, 0.0), (0.5, 0.6), (0.75, 0.0), (1.0, 1.0)]],
        'X' => &[&[(0.0, 0.0), (1.0, 1.0)], &[(0.0, 1.0), (1.0, 0.0)]],
        'Y' => &[
            &[(0.0, 1.0), (0.5, 0.48), (1.0, 1.0)],
            &[(0.5, 0.48), (0.5, 0.0)],
        ],
        'Z' => &[&[(0.0, 1.0), (1.0, 1.0), (0.0, 0.0), (1.0, 0.0)]],
        'a' => &[
            &[
                (0.15, 0.52),
                (0.35, 0.62),
                (0.75, 0.62),
                (0.9, 0.48),
                (0.9, 0.0),
            ],
            &[
                (0.9, 0.34),
                (0.25, 0.34),
                (0.05, 0.22),
                (0.05, 0.1),
                (0.25, 0.0),
                (0.72, 0.0),
                (0.9, 0.12),
            ],
        ],
        'b' => &[
            &[(0.1, 1.0), (0.1, 0.0)],
            &[
                (0.1, 0.48),
                (0.3, 0.62),
                (0.72, 0.62),
                (0.92, 0.45),
                (0.92, 0.16),
                (0.72, 0.0),
                (0.3, 0.0),
                (0.1, 0.14),
            ],
        ],
        'c' => &[&[
            (0.9, 0.5),
            (0.72, 0.62),
            (0.28, 0.62),
            (0.08, 0.46),
            (0.08, 0.16),
            (0.28, 0.0),
            (0.72, 0.0),
            (0.9, 0.12),
        ]],
        'd' => &[
            &[(0.9, 1.0), (0.9, 0.0)],
            &[
                (0.9, 0.48),
                (0.7, 0.62),
                (0.28, 0.62),
                (0.08, 0.45),
                (0.08, 0.16),
                (0.28, 0.0),
                (0.7, 0.0),
                (0.9, 0.14),
            ],
        ],
        'e' => &[&[
            (0.08, 0.32),
            (0.92, 0.32),
            (0.92, 0.46),
            (0.74, 0.62),
            (0.28, 0.62),
            (0.08, 0.46),
            (0.08, 0.16),
            (0.28, 0.0),
            (0.78, 0.0),
            (0.9, 0.1),
        ]],
        'f' => &[
            &[(0.82, 0.92), (0.64, 1.0), (0.44, 0.9), (0.44, 0.0)],
            &[(0.18, 0.62), (0.76, 0.62)],
        ],
        'g' => &[
            &[
                (0.9, 0.62),
                (0.9, -0.14),
                (0.72, -0.26),
                (0.25, -0.26),
                (0.1, -0.16),
            ],
            &[
                (0.9, 0.48),
                (0.7, 0.62),
                (0.28, 0.62),
                (0.08, 0.45),
                (0.08, 0.16),
                (0.28, 0.0),
                (0.7, 0.0),
                (0.9, 0.14),
            ],
        ],
        'h' => &[
            &[(0.1, 1.0), (0.1, 0.0)],
            &[
                (0.1, 0.46),
                (0.3, 0.62),
                (0.72, 0.62),
                (0.9, 0.46),
                (0.9, 0.0),
            ],
        ],
        'i' => &[
            &[(0.5, 0.62), (0.5, 0.0)],
            &[
                (0.45, 0.84),
                (0.55, 0.84),
                (0.55, 0.92),
                (0.45, 0.92),
                (0.45, 0.84),
            ],
        ],
        'j' => &[
            &[
                (0.62, 0.62),
                (0.62, -0.14),
                (0.46, -0.26),
                (0.24, -0.26),
                (0.12, -0.16),
            ],
            &[
                (0.57, 0.84),
                (0.67, 0.84),
                (0.67, 0.92),
                (0.57, 0.92),
                (0.57, 0.84),
            ],
        ],
        'k' => &[
            &[(0.12, 1.0), (0.12, 0.0)],
            &[(0.86, 0.62), (0.12, 0.28), (0.9, 0.0)],
        ],
        'l' => &[&[(0.42, 1.0), (0.42, 0.1), (0.58, 0.0), (0.72, 0.0)]],
        'm' => &[
            &[(0.04, 0.0), (0.04, 0.62)],
            &[
                (0.04, 0.48),
                (0.2, 0.62),
                (0.38, 0.62),
                (0.5, 0.48),
                (0.5, 0.0),
            ],
            &[
                (0.5, 0.48),
                (0.66, 0.62),
                (0.84, 0.62),
                (0.96, 0.48),
                (0.96, 0.0),
            ],
        ],
        'n' => &[
            &[(0.1, 0.0), (0.1, 0.62)],
            &[
                (0.1, 0.46),
                (0.3, 0.62),
                (0.72, 0.62),
                (0.9, 0.46),
                (0.9, 0.0),
            ],
        ],
        'o' => &[&[
            (0.28, 0.0),
            (0.72, 0.0),
            (0.92, 0.18),
            (0.92, 0.44),
            (0.72, 0.62),
            (0.28, 0.62),
            (0.08, 0.44),
            (0.08, 0.18),
            (0.28, 0.0),
        ]],
        'p' => &[
            &[(0.1, 0.62), (0.1, -0.26)],
            &[
                (0.1, 0.48),
                (0.3, 0.62),
                (0.72, 0.62),
                (0.92, 0.45),
                (0.92, 0.16),
                (0.72, 0.0),
                (0.3, 0.0),
                (0.1, 0.14),
            ],
        ],
        'q' => &[
            &[(0.9, 0.62), (0.9, -0.26)],
            &[
                (0.9, 0.48),
                (0.7, 0.62),
                (0.28, 0.62),
                (0.08, 0.45),
                (0.08, 0.16),
                (0.28, 0.0),
                (0.7, 0.0),
                (0.9, 0.14),
            ],
        ],
        'r' => &[
            &[(0.16, 0.0), (0.16, 0.62)],
            &[(0.16, 0.42), (0.38, 0.62), (0.72, 0.62), (0.86, 0.5)],
        ],
        's' => &[&[
            (0.88, 0.52),
            (0.72, 0.62),
            (0.26, 0.62),
            (0.1, 0.52),
            (0.1, 0.4),
            (0.26, 0.32),
            (0.74, 0.28),
            (0.9, 0.18),
            (0.9, 0.08),
            (0.72, 0.0),
            (0.26, 0.0),
            (0.1, 0.1),
        ]],
        't' => &[
            &[(0.44, 0.95), (0.44, 0.12), (0.6, 0.0), (0.82, 0.0)],
            &[(0.18, 0.62), (0.76, 0.62)],
        ],
        'u' => &[
            &[
                (0.1, 0.62),
                (0.1, 0.16),
                (0.28, 0.0),
                (0.7, 0.0),
                (0.9, 0.16),
            ],
            &[(0.9, 0.62), (0.9, 0.0)],
        ],
        'v' => &[&[(0.08, 0.62), (0.5, 0.0), (0.92, 0.62)]],
        'w' => &[&[
            (0.04, 0.62),
            (0.24, 0.0),
            (0.5, 0.42),
            (0.76, 0.0),
            (0.96, 0.62),
        ]],
        'x' => &[&[(0.1, 0.62), (0.9, 0.0)], &[(0.1, 0.0), (0.9, 0.62)]],
        'y' => &[
            &[(0.1, 0.62), (0.5, 0.0)],
            &[(0.9, 0.62), (0.36, -0.26), (0.18, -0.26)],
        ],
        'z' => &[&[(0.1, 0.62), (0.9, 0.62), (0.1, 0.0), (0.9, 0.0)]],
        '-' => &[&[(0.1, 0.5), (0.9, 0.5)]],
        '=' => &[&[(0.1, 0.35), (0.9, 0.35)], &[(0.1, 0.65), (0.9, 0.65)]],
        '+' => &[&[(0.1, 0.5), (0.9, 0.5)], &[(0.5, 0.15), (0.5, 0.85)]],
        '.' => &[&[
            (0.45, 0.0),
            (0.55, 0.0),
            (0.55, 0.1),
            (0.45, 0.1),
            (0.45, 0.0),
        ]],
        ',' => &[&[(0.55, 0.12), (0.4, -0.05)]],
        ':' => &[&[(0.45, 0.7), (0.55, 0.7)], &[(0.45, 0.2), (0.55, 0.2)]],
        '/' => &[&[(0.0, 0.0), (1.0, 1.0)]],
        '|' => &[&[(0.5, 0.0), (0.5, 1.0)]],
        '(' => &[&[(0.7, 1.0), (0.35, 0.7), (0.35, 0.3), (0.7, 0.0)]],
        ')' => &[&[(0.3, 1.0), (0.65, 0.7), (0.65, 0.3), (0.3, 0.0)]],
        '[' => &[&[(0.7, 1.0), (0.3, 1.0), (0.3, 0.0), (0.7, 0.0)]],
        ']' => &[&[(0.3, 1.0), (0.7, 1.0), (0.7, 0.0), (0.3, 0.0)]],
        '_' => &[&[(0.0, 0.0), (1.0, 0.0)]],
        '°' => &[&[
            (0.36, 0.7),
            (0.64, 0.7),
            (0.75, 0.8),
            (0.75, 0.9),
            (0.64, 1.0),
            (0.36, 1.0),
            (0.25, 0.9),
            (0.25, 0.8),
            (0.36, 0.7),
        ]],
        '±' => &[
            &[(0.1, 0.6), (0.9, 0.6)],
            &[(0.5, 0.3), (0.5, 0.9)],
            &[(0.1, 0.1), (0.9, 0.1)],
        ],
        'µ' | 'μ' => &[
            &[(0.15, -0.2), (0.15, 0.7)],
            &[(0.15, 0.15), (0.85, 0.15)],
            &[(0.85, 0.7), (0.85, 0.0), (1.0, 0.0)],
        ],
        // Diameter Ø and GD&T geometric symbols
        'Ø' | 'ø' | '∅' => &[
            &[
                (0.2, 0.1),
                (0.8, 0.1),
                (1.0, 0.3),
                (1.0, 0.7),
                (0.8, 0.9),
                (0.2, 0.9),
                (0.0, 0.7),
                (0.0, 0.3),
                (0.2, 0.1),
            ],
            &[(0.0, 0.0), (1.0, 1.0)],
        ],
        '⏤' => &[&[(0.0, 0.5), (1.0, 0.5)]],
        '⏥' => &[&[
            (0.0, 0.25),
            (0.75, 0.25),
            (1.0, 0.75),
            (0.25, 0.75),
            (0.0, 0.25),
        ]],
        '○' => &[&[
            (0.2, 0.1),
            (0.8, 0.1),
            (1.0, 0.3),
            (1.0, 0.7),
            (0.8, 0.9),
            (0.2, 0.9),
            (0.0, 0.7),
            (0.0, 0.3),
            (0.2, 0.1),
        ]],
        '⌭' => &[
            &[
                (0.2, 0.2),
                (0.8, 0.2),
                (0.9, 0.5),
                (0.8, 0.8),
                (0.2, 0.8),
                (0.1, 0.5),
                (0.2, 0.2),
            ],
            &[(0.0, 0.1), (0.25, 0.9)],
            &[(0.75, 0.1), (1.0, 0.9)],
        ],
        '⌒' => &[&[
            (0.0, 0.25),
            (0.25, 0.7),
            (0.5, 0.85),
            (0.75, 0.7),
            (1.0, 0.25),
        ]],
        '⌓' => &[&[
            (0.0, 0.25),
            (0.25, 0.7),
            (0.5, 0.85),
            (0.75, 0.7),
            (1.0, 0.25),
            (0.0, 0.25),
        ]],
        '∥' => &[&[(0.15, 0.0), (0.45, 1.0)], &[(0.55, 0.0), (0.85, 1.0)]],
        '⊥' => &[&[(0.0, 0.1), (1.0, 0.1)], &[(0.5, 0.1), (0.5, 0.95)]],
        '∠' => &[&[(1.0, 0.9), (0.0, 0.1), (1.0, 0.1)]],
        '⌖' => &[
            &[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8), (0.2, 0.2)],
            &[(0.5, 0.0), (0.5, 1.0)],
            &[(0.0, 0.5), (1.0, 0.5)],
        ],
        '◎' => &[
            &[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9), (0.1, 0.1)],
            &[(0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7), (0.3, 0.3)],
        ],
        '⌯' => &[
            &[(0.0, 0.5), (1.0, 0.5)],
            &[(0.2, 0.8), (0.8, 0.8)],
            &[(0.2, 0.2), (0.8, 0.2)],
        ],
        '↗' => &[
            &[(0.1, 0.1), (0.9, 0.9)],
            &[(0.4, 0.9), (0.9, 0.9), (0.9, 0.4)],
        ],
        '⌰' => &[
            &[(0.0, 0.1), (0.55, 0.9)],
            &[(0.45, 0.1), (1.0, 0.9)],
            &[(0.0, 0.1), (0.45, 0.1)],
        ],
        'Ⓜ' => &[
            &[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9), (0.1, 0.1)],
            &[
                (0.25, 0.25),
                (0.25, 0.75),
                (0.5, 0.45),
                (0.75, 0.75),
                (0.75, 0.25),
            ],
        ],
        'Ⓛ' => &[
            &[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9), (0.1, 0.1)],
            &[(0.3, 0.75), (0.3, 0.25), (0.75, 0.25)],
        ],
        'Ⓢ' => &[
            &[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9), (0.1, 0.1)],
            &[
                (0.7, 0.75),
                (0.3, 0.75),
                (0.3, 0.5),
                (0.7, 0.5),
                (0.7, 0.25),
                (0.3, 0.25),
            ],
        ],
        'Ⓟ' => &[
            &[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9), (0.1, 0.1)],
            &[
                (0.3, 0.25),
                (0.3, 0.75),
                (0.7, 0.75),
                (0.7, 0.5),
                (0.3, 0.5),
            ],
        ],
        'Ⓕ' => &[
            &[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9), (0.1, 0.1)],
            &[(0.3, 0.25), (0.3, 0.75), (0.7, 0.75)],
            &[(0.3, 0.5), (0.6, 0.5)],
        ],
        'Ⓣ' => &[
            &[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9), (0.1, 0.1)],
            &[(0.25, 0.75), (0.75, 0.75)],
            &[(0.5, 0.75), (0.5, 0.25)],
        ],
        _ => &[&[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8), (0.2, 0.2)]],
    }
}

fn build_xmp_metadata(sheet: &DrawingSheet) -> String {
    let title = xml_escape(&sheet.metadata.title);
    let creator = xml_escape(&sheet.metadata.drawn_by);
    let part_no = xml_escape(&sheet.metadata.part_number);
    format!(
        "<?xpacket begin=\"\u{FEFF}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n\
 <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
  <rdf:Description rdf:about=\"\"\n\
    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n\
    xmlns:pdf=\"http://ns.adobe.com/pdf/1.3/\"\n\
    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n\
    xmlns:pdfaid=\"http://www.aiim.org/pdfa/ns/id/\">\n\
   <dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">{part_no} - {title}</rdf:li></rdf:Alt></dc:title>\n\
   <dc:creator><rdf:Seq><rdf:li>{creator}</rdf:li></rdf:Seq></dc:creator>\n\
   <pdf:Producer>Calibr PDF/A-2b Vector Exporter</pdf:Producer>\n\
   <xmp:CreatorTool>Calibr</xmp:CreatorTool>\n\
   <pdfaid:part>2</pdfaid:part>\n\
   <pdfaid:conformance>B</pdfaid:conformance>\n\
  </rdf:Description>\n\
 </rdf:RDF>\n\
</x:xmpmeta>\n\
<?xpacket end=\"w\"?>"
    )
}

/// Constructs a valid ICC v2.1 sRGB display monitor profile for `/DestOutputProfile`.
fn build_minimal_srgb_icc_profile() -> Vec<u8> {
    let mut prof = vec![0u8; 128];
    // Version 2.1.0, class 'mntr', color space 'RGB ', PCS 'XYZ '
    prof[8..12].copy_from_slice(&0x0210_0000_u32.to_be_bytes());
    prof[12..16].copy_from_slice(b"mntr");
    prof[16..20].copy_from_slice(b"RGB ");
    prof[20..24].copy_from_slice(b"XYZ ");
    // Creation date 2025-01-01 00:00:00
    prof[24..26].copy_from_slice(&2025_u16.to_be_bytes());
    prof[26..28].copy_from_slice(&1_u16.to_be_bytes());
    prof[28..30].copy_from_slice(&1_u16.to_be_bytes());
    // Magic 'acsp'
    prof[36..40].copy_from_slice(b"acsp");
    // PCS illuminant D50 (0.9642, 1.0, 0.8249) in s15Fixed16
    prof[68..72].copy_from_slice(&0x0000_F6D6_i32.to_be_bytes());
    prof[72..76].copy_from_slice(&0x0001_0000_i32.to_be_bytes());
    prof[76..80].copy_from_slice(&0x0000_D32D_i32.to_be_bytes());

    // D65 media white point & Bradford-adapted D50 RGB primaries
    let payloads = [
        (*b"desc", build_icc_desc_tag(b"sRGB IEC61966-2.1\0")),
        (*b"cprt", build_icc_text_tag(b"Public Domain\0")),
        (*b"wtpt", build_icc_xyz_tag(0.9505, 1.0000, 1.0891)),
        (*b"rXYZ", build_icc_xyz_tag(0.4361, 0.2225, 0.0139)),
        (*b"gXYZ", build_icc_xyz_tag(0.3851, 0.7169, 0.0971)),
        (*b"bXYZ", build_icc_xyz_tag(0.1431, 0.0606, 0.7141)),
    ];
    let trc = build_icc_curv_gamma22();

    // 9 tags total (`desc`, `cprt`, `wtpt`, `rXYZ`, `gXYZ`, `bXYZ`, `rTRC`, `gTRC`, `bTRC`).
    let tag_count = 9u32;
    prof.extend_from_slice(&tag_count.to_be_bytes());
    let dir_start = prof.len();
    prof.resize(dir_start + (tag_count as usize) * 12, 0);

    let mut cursor_tag = 0usize;
    for (sig, data) in &payloads {
        let off = prof.len() as u32;
        let len = data.len() as u32;
        let slot = dir_start + cursor_tag * 12;
        prof[slot..slot + 4].copy_from_slice(sig);
        prof[slot + 4..slot + 8].copy_from_slice(&off.to_be_bytes());
        prof[slot + 8..slot + 12].copy_from_slice(&len.to_be_bytes());
        prof.extend_from_slice(data);
        while !prof.len().is_multiple_of(4) {
            prof.push(0);
        }
        cursor_tag += 1;
    }

    let trc_off = prof.len() as u32;
    let trc_len = trc.len() as u32;
    for sig in [*b"rTRC", *b"gTRC", *b"bTRC"] {
        let slot = dir_start + cursor_tag * 12;
        prof[slot..slot + 4].copy_from_slice(&sig);
        prof[slot + 4..slot + 8].copy_from_slice(&trc_off.to_be_bytes());
        prof[slot + 8..slot + 12].copy_from_slice(&trc_len.to_be_bytes());
        cursor_tag += 1;
    }
    prof.extend_from_slice(&trc);
    while !prof.len().is_multiple_of(4) {
        prof.push(0);
    }

    let total_size = prof.len() as u32;
    prof[0..4].copy_from_slice(&total_size.to_be_bytes());
    prof
}

fn build_icc_desc_tag(ascii_nul: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(90 + ascii_nul.len());
    out.extend_from_slice(b"desc");
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&(ascii_nul.len() as u32).to_be_bytes());
    out.extend_from_slice(ascii_nul);
    out.extend_from_slice(&0u32.to_be_bytes()); // unicode language code
    out.extend_from_slice(&0u32.to_be_bytes()); // unicode count
    out.extend_from_slice(&0u16.to_be_bytes()); // scriptcode
    out.push(0); // scriptcode count
    out.extend_from_slice(&[0u8; 67]);
    out
}

fn build_icc_text_tag(ascii_nul: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + ascii_nul.len());
    out.extend_from_slice(b"text");
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(ascii_nul);
    out
}

fn build_icc_xyz_tag(x: f64, y: f64, z: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(b"XYZ ");
    out.extend_from_slice(&0u32.to_be_bytes());
    for v in [x, y, z] {
        let fixed = (v * 65536.0).round() as i32;
        out.extend_from_slice(&fixed.to_be_bytes());
    }
    out
}

fn build_icc_curv_gamma22() -> Vec<u8> {
    let mut out = Vec::with_capacity(14);
    out.extend_from_slice(b"curv");
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&0x0233_u16.to_be_bytes());
    out
}

fn zlib_compress(data: &[u8]) -> Result<Vec<u8>, DrawError> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(data)
        .map_err(|err| DrawError::Export(format!("PDF FlateDecode write failed: {err}")))?;
    encoder
        .finish()
        .map_err(|err| DrawError::Export(format!("PDF FlateDecode finish failed: {err}")))
}

fn fmt_pdf_f64(x: f64) -> String {
    let c = canon_f64(x);
    let s = format!("{c:.5}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotations::PartMetadata;
    use crate::view::ProjectionStandard;

    #[test]
    fn pdfa2b_export_is_deterministic_with_xmp_and_icc() -> Result<(), DrawError> {
        let mut sheet = DrawingSheet::new(
            crate::annotations::SheetSize::A3,
            ProjectionStandard::AsmeThirdAngle,
            PartMetadata::default(),
        );
        sheet.revisions.push(crate::annotations::RevisionRow {
            rev: "A".to_string(),
            description: "INITIAL RELEASE".to_string(),
            author: "ENG".to_string(),
            date: "2026-01-15".to_string(),
        });

        let a = export_sheet_pdfa2b(&sheet)?;
        let b = export_sheet_pdfa2b(&sheet)?;
        assert_eq!(a, b);
        assert!(a.starts_with(b"%PDF-1.7\n"));
        assert!(a.ends_with(b"%%EOF\n"));
        let txt = String::from_utf8_lossy(&a);
        assert!(txt.contains("pdfaid:part>2</pdfaid:part"));
        assert!(txt.contains("pdfaid:conformance>B</pdfaid:conformance"));
        assert!(txt.contains("/GTS_PDFA2"));
        assert!(txt.contains("/DestOutputProfile 12 0 R"));
        assert!(txt.contains("/Font"));
        assert!(txt.contains("/Subtype /Type3"));
        assert!(txt.contains("/ToUnicode 9 0 R"));

        use flate2::read::ZlibDecoder;
        use std::io::Read as _;
        let stream_marker = b"4 0 obj\n";
        let obj_start = a
            .windows(stream_marker.len())
            .position(|w| w == stream_marker)
            .ok_or_else(|| DrawError::Export("missing object 4".to_string()))?;
        let after_obj = &a[obj_start..];
        let s_marker = b"stream\n";
        let s_rel = after_obj
            .windows(s_marker.len())
            .position(|w| w == s_marker)
            .ok_or_else(|| DrawError::Export("missing stream start".to_string()))?
            + s_marker.len();
        let e_marker = b"\nendstream";
        let e_rel = after_obj[s_rel..]
            .windows(e_marker.len())
            .position(|w| w == e_marker)
            .ok_or_else(|| DrawError::Export("missing stream end".to_string()))?;
        let mut decoder = ZlibDecoder::new(&after_obj[s_rel..s_rel + e_rel]);
        let mut content = String::new();
        decoder
            .read_to_string(&mut content)
            .map_err(|e| DrawError::Export(format!("failed decompressing PDF stream: {e}")))?;
        assert!(content.contains("BT /F1 "));
        assert!(content.contains(" 3 Tr "));
        assert!(content.contains(") Tj ET"));
        assert!(content.contains("(INITIAL RELEASE) Tj ET"));
        Ok(())
    }

    #[test]
    fn multipage_pdfa2b_and_bom_weld_surface_finish_rendering() -> Result<(), DrawError> {
        use crate::annotations::{
            BomTable, BomTableRow, LayDirection, SheetSize, SurfaceFinishCallout, WeldKind,
            WeldSide, WeldSymbol,
        };
        use crate::export_svg::export_sheet_svg;

        let mut sheet1 = DrawingSheet::new(
            SheetSize::A3,
            ProjectionStandard::AsmeThirdAngle,
            PartMetadata::default(),
        );
        sheet1.bom_tables.push(BomTable {
            origin_mm: [20.0, 260.0],
            rows: vec![
                BomTableRow {
                    item_no: 1,
                    part_number: "CAL-1001".to_string(),
                    description: "BASE PLATE".to_string(),
                    material: "AL 6061-T6".to_string(),
                    qty: 1,
                },
                BomTableRow {
                    item_no: 2,
                    part_number: "CAL-1002".to_string(),
                    description: "GUSSET RIB".to_string(),
                    material: "STEEL 1018".to_string(),
                    qty: 4,
                },
            ],
        });
        sheet1.weld_symbols.push(WeldSymbol {
            kind: WeldKind::Fillet,
            side: WeldSide::ArrowSide,
            size_mm: 6.0,
            length_mm: Some(50.0),
            all_around: true,
            leader_target_mm: [120.0, 120.0],
            reference_origin_mm: [145.0, 145.0],
            tail_note: Some("GMAW".to_string()),
        });
        sheet1.surface_finishes.push(SurfaceFinishCallout {
            pos_mm: [210.0, 140.0],
            ra_um: 1.6,
            lay: Some(LayDirection::Parallel),
            machining_allowance_mm: Some(0.5),
            removal_required: true,
        });

        let mut sheet2 = DrawingSheet::new(
            SheetSize::A4,
            ProjectionStandard::IsoFirstAngle,
            PartMetadata {
                part_number: "CAL-1002".to_string(),
                title: "GUSSET DETAIL".to_string(),
                ..PartMetadata::default()
            },
        );
        sheet2.weld_symbols.push(WeldSymbol {
            kind: WeldKind::Groove,
            side: WeldSide::BothSides,
            size_mm: 4.0,
            length_mm: None,
            all_around: false,
            leader_target_mm: [80.0, 90.0],
            reference_origin_mm: [105.0, 110.0],
            tail_note: None,
        });

        // Verify SVG renders BOM table, weld symbol, and surface finish callout cleanly.
        let svg1 = export_sheet_svg(&sheet1)?;
        assert!(svg1.contains("BASE PLATE"));
        assert!(svg1.contains("GUSSET RIB"));
        assert!(svg1.contains("GMAW"));
        assert!(svg1.contains("Ra 1.6"));
        assert!(svg1.contains(">=<"));
        assert!(svg1.contains(">0.5<"));

        // Verify multi-page PDF/A-2b structure, /Count 2, xref size, and determinism.
        let pdf_a = export_sheets_pdfa2b(&[sheet1.clone(), sheet2.clone()])?;
        let pdf_b = export_sheets_pdfa2b(&[sheet1, sheet2])?;
        assert_eq!(pdf_a, pdf_b);
        assert!(pdf_a.starts_with(b"%PDF-1.7\n"));
        assert!(pdf_a.ends_with(b"%%EOF\n"));
        let txt = String::from_utf8_lossy(&pdf_a);
        assert!(txt.contains("/Kids [3 0 R 5 0 R] /Count 2"));
        assert!(txt.contains("3 0 obj\n<< /Type /Page /Parent 2 0 R"));
        assert!(txt.contains("5 0 obj\n<< /Type /Page /Parent 2 0 R"));
        assert!(txt.contains("xref\n0 15\n"));
        assert!(txt.contains("/Size 15 /Root 1 0 R"));
        assert!(txt.contains("/DestOutputProfile 14 0 R"));
        assert!(txt.contains("/Font"));
        assert!(txt.contains("/ToUnicode 11 0 R"));

        // Empty slice must error cleanly.
        assert!(export_sheets_pdfa2b(&[]).is_err());
        Ok(())
    }

    #[test]
    fn pdfa2b_renders_linear_arrowheads_text_layer_lowercase_and_utf8_symbols()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::io::Read as _;

        use cadr::brep::{
            BrepModel, EntityKind, ExtrudeConfig, LocalRole, OriginFeature, PersistentRef,
            Profile2d, ProfileLoop2d, extrude_profile,
        };
        use cadr::hlr::HlrConfig;
        use calibr_model::EntityAnchor;
        use flate2::read::ZlibDecoder;

        use crate::anchor::DrawingAnchor;
        use crate::annotations::{AssociativeDimension, DimensionKind, SheetSize};
        use crate::view::{
            DrawingCurve, HlrFilter, OrthoDirection, ViewCurve2d, ViewSpec, project_view,
        };

        // 1. Verify lowercase a..z and engineering symbols have dedicated strokes (not fallback box).
        let fallback_box = vector_glyph_strokes('\u{FFFD}');
        for ch in ('a'..='z').chain(['±', 'Ø', '°']) {
            let strokes = vector_glyph_strokes(ch);
            assert!(
                !strokes.is_empty() && strokes != fallback_box,
                "glyph `{ch}` must have dedicated strokes"
            );
        }
        assert_ne!(vector_glyph_strokes('a'), vector_glyph_strokes('A'));
        assert_ne!(vector_glyph_strokes('g'), vector_glyph_strokes('G'));

        // 2. Build a box with an associative linear dimension and a Text-layer curve + UTF-8 callout.
        let prof = Profile2d::xy(
            ProfileLoop2d::polygon(&[[0.0, 0.0], [40.0, 0.0], [40.0, 20.0], [0.0, 20.0]])?,
            vec![],
        )?;
        let mut model = BrepModel::new();
        let orig = OriginFeature::new(1, 0);
        let (solid, hist) =
            extrude_profile(&mut model, &prof, ExtrudeConfig::new(10.0, false, orig))?;
        let history = [hist];

        let mut top = project_view(
            1,
            "TOP",
            &model,
            &[solid],
            ViewSpec::Orthographic {
                dir: OrthoDirection::Top,
                standard: ProjectionStandard::AsmeThirdAngle,
            },
            &HlrFilter::default(),
            [120.0, 120.0],
            1.0,
            &HlrConfig::default(),
        )?;
        // Add an explicit curve on DrawingLayer::Text to verify LAYER_ORDER includes Text.
        top.curves.push(DrawingCurve {
            layer: DrawingLayer::Text,
            curve: ViewCurve2d::Line {
                a: [10.0, 10.0],
                b: [15.0, 10.0],
            },
            source_edge: None,
        });

        let mut sheet = DrawingSheet::new(
            SheetSize::A3,
            ProjectionStandard::AsmeThirdAngle,
            PartMetadata {
                title: "Shaft Ø20 ±0.05 mm 45°".to_string(),
                ..PartMetadata::default()
            },
        );
        sheet.add_view(top);
        sheet.dimensions.push(AssociativeDimension {
            id: 1,
            kind: DimensionKind::LinearHorizontal,
            primary: DrawingAnchor::new(
                1,
                EntityAnchor::from_persistent_ref(PersistentRef::root(
                    orig,
                    EntityKind::Face,
                    LocalRole::Side { index: 3 },
                )),
            ),
            secondary: Some(DrawingAnchor::new(
                1,
                EntityAnchor::from_persistent_ref(PersistentRef::root(
                    orig,
                    EntityKind::Face,
                    LocalRole::Side { index: 1 },
                )),
            )),
            offset_mm: 12.0,
            iso286_fit: None,
            resolved_value: None,
            callout_text: String::new(),
        });
        sheet.update_all_annotations(&model, &history)?;

        // Linear dimension must contain extension lines + dimension line + 2 closed arrowheads (9 segments).
        let dim_graphic = sheet
            .resolved_cache
            .dims
            .get(&1)
            .ok_or("missing resolved linear dim")?;
        assert_eq!(dim_graphic.lines.len(), 9);

        // Export to PDF/A-2b and decompress the page content stream to verify strokes.
        let pdf = export_sheet_pdfa2b(&sheet)?;
        let stream_marker = b"4 0 obj\n";
        let obj_start = pdf
            .windows(stream_marker.len())
            .position(|w| w == stream_marker)
            .ok_or("missing object 4")?;
        let after_obj = &pdf[obj_start..];
        let s_marker = b"stream\n";
        let s_rel = after_obj
            .windows(s_marker.len())
            .position(|w| w == s_marker)
            .ok_or("missing stream start")?
            + s_marker.len();
        let e_marker = b"\nendstream";
        let e_rel = after_obj[s_rel..]
            .windows(e_marker.len())
            .position(|w| w == e_marker)
            .ok_or("missing stream end")?;
        let compressed = &after_obj[s_rel..s_rel + e_rel];

        let mut decoder = ZlibDecoder::new(compressed);
        let mut content = String::new();
        decoder.read_to_string(&mut content)?;

        // Verify Text-layer curve (120+10=130, 120+10=130 -> 135, 130) was emitted.
        assert!(content.contains("130 130 m 135 130 l S"));
        // Verify arrowhead wings from dim_graphic were emitted on Dim layer.
        let (a0, a1) = dim_graphic.lines[3];
        let arrow_cmd = format!(
            "{} {} m {} {} l S",
            fmt_pdf_f64(a0[0]),
            fmt_pdf_f64(a0[1]),
            fmt_pdf_f64(a1[0]),
            fmt_pdf_f64(a1[1]),
        );
        assert!(
            content.contains(&arrow_cmd),
            "expected arrowhead segment `{arrow_cmd}` in PDF content stream"
        );
        // Verify stroked text output is non-empty and renders ± and Ø strokes directly.
        let mut sym_buf = String::new();
        write_stroked_text(
            &mut sym_buf,
            &SheetText {
                layer: DrawingLayer::Text,
                pos: [10.0, 20.0],
                height_mm: 3.0,
                align_center: false,
                text: "Ø20 ±0.05°".to_string(),
            },
        );
        // Ø has 2 polylines, ± has 3 polylines, ° has 1 polyline -> total strokes > 10.
        assert!(sym_buf.matches(" S\n").count() >= 12);
        assert!(sym_buf.contains("BT /F1 "));
        assert!(sym_buf.contains(" 3 Tr "));
        assert!(sym_buf.contains("(\\20020 \\2010.05\\202) Tj ET"));
        assert!(content.contains("BT /F1 "));
        assert!(content.contains(" 3 Tr "));
        assert!(content.contains(") Tj ET"));
        assert!(content.contains("(Shaft \\20020 \\2010.05 mm 45\\202) Tj ET"));
        let full_txt = String::from_utf8_lossy(&pdf);
        assert!(full_txt.contains("<80> <00D8>"));
        assert!(full_txt.contains("<81> <00B1>"));
        assert!(full_txt.contains("<82> <00B0>"));

        let mut bad_buf = String::new();
        write_stroked_text(
            &mut bad_buf,
            &SheetText {
                layer: DrawingLayer::Text,
                pos: [f64::NAN, 10.0],
                height_mm: 3.0,
                align_center: false,
                text: "BAD".to_string(),
            },
        );
        write_stroked_styled_text(
            &mut bad_buf,
            &StyledSheetText {
                layer: DrawingLayer::Text,
                pos: [10.0, 20.0],
                height_mm: 0.0,
                rotation_deg: 0.0,
                alignment: TextAlignment::Left,
                text: "ZERO".to_string(),
            },
        );
        assert!(bad_buf.is_empty());
        Ok(())
    }
}
