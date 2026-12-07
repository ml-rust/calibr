//! Lightweight pure-Rust Markdown parser and Dioxus RSX renderer for Assistant messages.

use dioxus_native::prelude::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MdBlock {
    Heading {
        level: u8,
        text: String,
    },
    Paragraph(String),
    BulletList(Vec<String>),
    OrderedList(Vec<String>),
    Table {
        headers: Vec<String>,
        rows: Vec<Vec<String>>,
    },
    CodeBlock {
        lang: String,
        code: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MdSpan {
    Text(String),
    Bold(String),
    Code(String),
    Italic(String),
}

/// Renders Markdown prose into structured Dioxus RSX elements (headings, bold, inline code,
/// bullet/numbered lists, tables, and fenced code blocks).
pub fn render_markdown_blocks(text: &str) -> Element {
    let blocks = parse_markdown_blocks(text);
    rsx! {
        div { class: "md-root",
            for (idx, block) in blocks.into_iter().enumerate() {
                match block {
                    MdBlock::Heading { level, text } => {
                        let cls = match level {
                            1 => "md-h1",
                            2 => "md-h2",
                            _ => "md-h3",
                        };
                        rsx! {
                            div { key: "mdb-{idx}", class: "{cls}",
                                {render_inline(&text)}
                            }
                        }
                    }
                    MdBlock::Paragraph(text) => rsx! {
                        div { key: "mdb-{idx}", class: "md-p",
                            {render_inline(&text)}
                        }
                    },
                    MdBlock::BulletList(items) => rsx! {
                        ul { key: "mdb-{idx}", class: "md-list",
                            for (i_idx, item) in items.into_iter().enumerate() {
                                li { key: "mdli-{idx}-{i_idx}", class: "md-list-item",
                                    {render_inline(&item)}
                                }
                            }
                        }
                    },
                    MdBlock::OrderedList(items) => rsx! {
                        ol { key: "mdb-{idx}", class: "md-list ordered",
                            for (i_idx, item) in items.into_iter().enumerate() {
                                li { key: "mdol-{idx}-{i_idx}", class: "md-list-item",
                                    {render_inline(&item)}
                                }
                            }
                        }
                    },
                    MdBlock::Table { headers, rows } => rsx! {
                        div { key: "mdb-{idx}", class: "md-table-wrap",
                            table { class: "md-table",
                                thead {
                                    tr {
                                        for (h_idx, head) in headers.into_iter().enumerate() {
                                            th { key: "mdth-{idx}-{h_idx}",
                                                {render_inline(&head)}
                                            }
                                        }
                                    }
                                }
                                tbody {
                                    for (r_idx, row) in rows.into_iter().enumerate() {
                                        tr { key: "mdtr-{idx}-{r_idx}",
                                            for (c_idx, cell) in row.into_iter().enumerate() {
                                                td { key: "mdtd-{idx}-{r_idx}-{c_idx}",
                                                    {render_inline(&cell)}
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                    MdBlock::CodeBlock { lang, code } => rsx! {
                        div { key: "mdb-{idx}", class: "md-code-block",
                            if !lang.is_empty() {
                                div { class: "md-code-lang mono", "{lang}" }
                            }
                            pre { class: "md-code-pre mono", "{code}" }
                        }
                    },
                }
            }
        }
    }
}

fn render_inline(text: &str) -> Element {
    let spans = parse_inline_spans(text);
    rsx! {
        for (idx, span) in spans.into_iter().enumerate() {
            match span {
                MdSpan::Text(s) => rsx! { span { key: "mds-{idx}", "{s}" } },
                MdSpan::Bold(s) => rsx! { strong { key: "mds-{idx}", class: "md-bold", "{s}" } },
                MdSpan::Code(s) => rsx! { code { key: "mds-{idx}", class: "md-inline-code mono", "{s}" } },
                MdSpan::Italic(s) => rsx! { em { key: "mds-{idx}", "{s}" } },
            }
        }
    }
}

pub(crate) fn parse_markdown_blocks(input: &str) -> Vec<MdBlock> {
    let lines: Vec<&str> = input.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }

        // Fenced code block
        if let Some(rest) = trimmed.strip_prefix("```") {
            let lang = rest.trim().to_owned();
            i += 1;
            let mut code_lines = Vec::new();
            while i < lines.len() && !lines[i].trim().starts_with("```") {
                code_lines.push(lines[i]);
                i += 1;
            }
            if i < lines.len() {
                i += 1; // consume closing ```
            }
            blocks.push(MdBlock::CodeBlock {
                lang,
                code: code_lines.join("\n"),
            });
            continue;
        }

        // Heading (#, ##, ###, ####)
        if let Some((level, heading_text)) = parse_heading(trimmed) {
            blocks.push(MdBlock::Heading {
                level,
                text: heading_text.to_owned(),
            });
            i += 1;
            continue;
        }

        // Markdown table (header row + separator row)
        if trimmed.contains('|') && i + 1 < lines.len() && is_table_separator(lines[i + 1].trim()) {
            let headers = split_table_row(trimmed);
            i += 2;
            let mut rows = Vec::new();
            while i < lines.len() {
                let row_trimmed = lines[i].trim();
                if row_trimmed.is_empty() || !row_trimmed.contains('|') {
                    break;
                }
                rows.push(split_table_row(row_trimmed));
                i += 1;
            }
            blocks.push(MdBlock::Table { headers, rows });
            continue;
        }

        // Bullet list (- or *)
        if parse_bullet_item(trimmed).is_some() {
            let mut items = Vec::new();
            while i < lines.len() {
                if let Some(item) = parse_bullet_item(lines[i].trim()) {
                    items.push(item.to_owned());
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push(MdBlock::BulletList(items));
            continue;
        }

        // Ordered list (1. , 2. , ...)
        if parse_ordered_item(trimmed).is_some() {
            let mut items = Vec::new();
            while i < lines.len() {
                if let Some(item) = parse_ordered_item(lines[i].trim()) {
                    items.push(item.to_owned());
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push(MdBlock::OrderedList(items));
            continue;
        }

        // Paragraph: collect contiguous plain lines
        let mut para = Vec::new();
        while i < lines.len() {
            let cur = lines[i].trim();
            if cur.is_empty()
                || cur.starts_with("```")
                || parse_heading(cur).is_some()
                || parse_bullet_item(cur).is_some()
                || parse_ordered_item(cur).is_some()
                || (cur.contains('|')
                    && i + 1 < lines.len()
                    && is_table_separator(lines[i + 1].trim()))
            {
                break;
            }
            para.push(cur);
            i += 1;
        }
        if !para.is_empty() {
            blocks.push(MdBlock::Paragraph(para.join(" ")));
        }
    }

    blocks
}

fn parse_heading(line: &str) -> Option<(u8, &str)> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if (1..=4).contains(&hashes) {
        let rest = &line[hashes..];
        if let Some(stripped) = rest.strip_prefix(' ') {
            return Some((hashes as u8, stripped.trim()));
        }
    }
    None
}

fn parse_bullet_item(line: &str) -> Option<&str> {
    line.strip_prefix("- ")
        .or_else(|| line.strip_prefix("* "))
        .map(str::trim)
}

fn parse_ordered_item(line: &str) -> Option<&str> {
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    if digits > 0 {
        let rest = &line[digits..];
        if let Some(after) = rest.strip_prefix(". ") {
            return Some(after.trim());
        }
    }
    None
}

fn is_table_separator(line: &str) -> bool {
    if !line.contains('|') || !line.contains('-') {
        return false;
    }
    line.chars()
        .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '\t'))
}

fn split_table_row(line: &str) -> Vec<String> {
    let trimmed = line.trim().trim_start_matches('|').trim_end_matches('|');
    trimmed
        .split('|')
        .map(|cell| cell.trim().to_owned())
        .collect()
}

pub(crate) fn parse_inline_spans(input: &str) -> Vec<MdSpan> {
    let mut spans = Vec::new();
    let mut buf = String::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        // Inline code: `...`
        if bytes[i] == b'`'
            && let Some(rel_end) = input[i + 1..].find('`')
        {
            if !buf.is_empty() {
                spans.push(MdSpan::Text(std::mem::take(&mut buf)));
            }
            let code_str = &input[i + 1..i + 1 + rel_end];
            spans.push(MdSpan::Code(code_str.to_owned()));
            i += rel_end + 2;
            continue;
        }

        // Bold: **...**
        if bytes[i] == b'*'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'*'
            && let Some(rel_end) = input[i + 2..].find("**")
            && rel_end > 0
        {
            if !buf.is_empty() {
                spans.push(MdSpan::Text(std::mem::take(&mut buf)));
            }
            let bold_str = &input[i + 2..i + 2 + rel_end];
            spans.push(MdSpan::Bold(bold_str.to_owned()));
            i += rel_end + 4;
            continue;
        }

        // Italic: *...*
        if bytes[i] == b'*'
            && let Some(rel_end) = input[i + 1..].find('*')
            && rel_end > 0
        {
            if !buf.is_empty() {
                spans.push(MdSpan::Text(std::mem::take(&mut buf)));
            }
            let italic_str = &input[i + 1..i + 1 + rel_end];
            spans.push(MdSpan::Italic(italic_str.to_owned()));
            i += rel_end + 2;
            continue;
        }

        // Advance one UTF-8 character
        if let Some(ch) = input[i..].chars().next() {
            buf.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    if !buf.is_empty() {
        spans.push(MdSpan::Text(buf));
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::{MdBlock, MdSpan, parse_inline_spans, parse_markdown_blocks};

    #[test]
    fn parses_headings_lists_tables_and_code_blocks() {
        let md = "\
### Summary

Audited **18 faces** with `calibr.review.dfm`.

| Metric | Value |
| --- | --- |
| Wall | `4.0 mm` |
| SF | **3.1** |

- First bullet
- Second bullet

1. Step one
2. Step two

```rust
let x = 42;
```";
        let blocks = parse_markdown_blocks(md);
        assert_eq!(blocks.len(), 6);
        assert_eq!(
            blocks[0],
            MdBlock::Heading {
                level: 3,
                text: "Summary".to_owned(),
            }
        );
        assert_eq!(
            blocks[1],
            MdBlock::Paragraph("Audited **18 faces** with `calibr.review.dfm`.".to_owned())
        );
        assert_eq!(
            blocks[2],
            MdBlock::Table {
                headers: vec!["Metric".to_owned(), "Value".to_owned()],
                rows: vec![
                    vec!["Wall".to_owned(), "`4.0 mm`".to_owned()],
                    vec!["SF".to_owned(), "**3.1**".to_owned()],
                ],
            }
        );
        assert_eq!(
            blocks[3],
            MdBlock::BulletList(vec!["First bullet".to_owned(), "Second bullet".to_owned(),])
        );
        assert_eq!(
            blocks[4],
            MdBlock::OrderedList(vec!["Step one".to_owned(), "Step two".to_owned()])
        );
        assert_eq!(
            blocks[5],
            MdBlock::CodeBlock {
                lang: "rust".to_owned(),
                code: "let x = 42;".to_owned(),
            }
        );
    }

    #[test]
    fn parses_inline_bold_code_and_italic_spans() {
        let spans = parse_inline_spans("Check **wall** via `calibr.sim.fea` and *verify*.");
        assert_eq!(
            spans,
            vec![
                MdSpan::Text("Check ".to_owned()),
                MdSpan::Bold("wall".to_owned()),
                MdSpan::Text(" via ".to_owned()),
                MdSpan::Code("calibr.sim.fea".to_owned()),
                MdSpan::Text(" and ".to_owned()),
                MdSpan::Italic("verify".to_owned()),
                MdSpan::Text(".".to_owned()),
            ]
        );
    }
}
