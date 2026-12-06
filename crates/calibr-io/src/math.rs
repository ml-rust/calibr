//! Shared vector math, canonical formatting, normal estimation, and XML helpers.

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

pub(crate) fn normalize_or_default(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return fallback;
    }
    let len = norm3(v);
    if !len.is_finite() || len <= 1e-15 {
        fallback
    } else {
        [
            canon_f64(v[0] / len),
            canon_f64(v[1] / len),
            canon_f64(v[2] / len),
        ]
    }
}

#[inline]
pub(crate) fn canon_f64(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
pub(crate) fn canon_f32(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
pub(crate) fn fmt_f64(x: f64) -> String {
    format!("{}", canon_f64(x))
}

pub(crate) fn triangle_face_normal(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3]) -> [f64; 3] {
    normalize_or_default(cross3(sub3(pb, pa), sub3(pc, pa)), [0.0, 0.0, 1.0])
}

pub(crate) fn compute_smooth_vertex_normals(
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> Vec<[f64; 3]> {
    let mut acc = vec![[0.0_f64; 3]; positions.len()];
    for &[ia, ib, ic] in triangles {
        let (Some(&pa), Some(&pb), Some(&pc)) =
            (positions.get(ia), positions.get(ib), positions.get(ic))
        else {
            continue;
        };
        let n_area = cross3(sub3(pb, pa), sub3(pc, pa));
        if n_area[0].is_finite() && n_area[1].is_finite() && n_area[2].is_finite() {
            for &vi in &[ia, ib, ic] {
                if let Some(slot) = acc.get_mut(vi) {
                    slot[0] += n_area[0];
                    slot[1] += n_area[1];
                    slot[2] += n_area[2];
                }
            }
        }
    }
    acc.into_iter()
        .map(|v| normalize_or_default(v, [0.0, 0.0, 1.0]))
        .collect()
}

pub(crate) fn sanitize_token(s: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.trim().chars() {
        if ch.is_ascii_whitespace() || ch.is_control() {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    if out.is_empty() {
        fallback.to_string()
    } else {
        out
    }
}

pub(crate) fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

pub(crate) fn xml_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp_idx) = rest.find('&') {
        out.push_str(&rest[..amp_idx]);
        let after_amp = &rest[amp_idx + 1..];
        let Some(semi_idx) = after_amp.find(';') else {
            out.push('&');
            rest = after_amp;
            continue;
        };
        let entity = &after_amp[..semi_idx];
        let decoded = match entity {
            "lt" => Some('<'),
            "gt" => Some('>'),
            "amp" => Some('&'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => {
                if let Some(hex) = entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                {
                    u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
                } else if let Some(dec) = entity.strip_prefix('#') {
                    dec.parse::<u32>().ok().and_then(char::from_u32)
                } else {
                    None
                }
            }
        };
        if let Some(ch) = decoded {
            out.push(ch);
        } else {
            out.push('&');
            out.push_str(entity);
            out.push(';');
        }
        rest = &after_amp[semi_idx + 1..];
    }
    out.push_str(rest);
    out
}
