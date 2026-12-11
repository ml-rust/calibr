//! Prompt-injection delimiter wrapping for untrusted CAD text metadata.

#[cfg(target_arch = "wasm32")]
use std::borrow::Cow;

#[cfg(target_arch = "wasm32")]
fn escape_untrusted_closing_tag(text: &str) -> Cow<'_, str> {
    const NEEDLE: &[u8] = b"</untrusted_cad_data";
    let bytes = text.as_bytes();
    if bytes.len() < NEEDLE.len() {
        return Cow::Borrowed(text);
    }

    let mut out: Option<String> = None;
    let mut copy_from = 0_usize;
    let mut search_from = 0_usize;

    while let Some(rel) = bytes
        .get(search_from..)
        .and_then(|rest| rest.iter().position(|&b| b == b'<'))
    {
        let start = search_from + rel;
        let Some(end) = start.checked_add(NEEDLE.len()) else {
            break;
        };
        let Some(candidate) = bytes.get(start..end) else {
            break;
        };
        if candidate.eq_ignore_ascii_case(NEEDLE) {
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len() + 16));
            if let (Some(prefix), Some(tag_rest)) =
                (text.get(copy_from..start), text.get(start + 1..end))
            {
                buf.push_str(prefix);
                buf.push_str("&lt;");
                buf.push_str(tag_rest);
            }
            copy_from = end;
            search_from = end;
        } else {
            search_from = start + 1;
        }
    }

    match out {
        None => Cow::Borrowed(text),
        Some(mut buf) => {
            if let Some(tail) = text.get(copy_from..) {
                buf.push_str(tail);
            }
            Cow::Owned(buf)
        }
    }
}

/// Wraps untrusted CAD metadata or annotations (such as STEP, DXF, or 3MF text) in explicit
/// `<untrusted_cad_data label="...">...</untrusted_cad_data>` delimiter tags to defend LLM
/// assistants against prompt injection.
///
/// Escapes any embedded `</untrusted_cad_data` closing tags inside `text` (case-insensitively)
/// and sanitizes attribute-breaking characters in `label`.
#[must_use]
pub fn wrap_untrusted_cad_text(label: &str, text: &str) -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        axp_studio::wrap_untrusted_text("untrusted_cad_data", label, text)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let safe_label: String = label
            .chars()
            .map(|ch| match ch {
                '"' | '<' | '>' | '\r' | '\n' => ' ',
                other => other,
            })
            .collect();
        let safe_text = escape_untrusted_closing_tag(text);
        format!("<untrusted_cad_data label=\"{safe_label}\">{safe_text}</untrusted_cad_data>")
    }
}
