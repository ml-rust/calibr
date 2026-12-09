//! Zero-panic, fuzz-hardened ISO 10303-21 Part-21 lexer, parser, and deterministic writer.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::error::StepError;
use crate::model::StepProtocol;

/// Maximum parenthesis/container nesting depth permitted by the Part-21 parser.
pub const MAX_NESTING: usize = 128;

/// Maximum number of entity instances permitted in a single Part-21 `DATA` section.
pub const MAX_ENTITIES: usize = 2_000_000;

/// Typed attribute value inside a Part-21 parameter list.
#[derive(Debug, Clone, PartialEq)]
pub enum P21Value {
    /// Omitted optional attribute (`$`).
    Omitted,
    /// Redeclared derived attribute (`*`).
    Derived,
    /// Signed 64-bit integer literal.
    Integer(i64),
    /// Finite IEEE-754 floating-point literal.
    Real(f64),
    /// Decoded ISO 10303-21 string literal (`'...'`).
    String(String),
    /// Enumeration or boolean literal (`.ENUM.`), stored uppercase without enclosing dots.
    Enum(String),
    /// Entity instance reference (`#id`).
    EntityRef(u64),
    /// Positional parameter list `(...)`.
    List(Vec<P21Value>),
    /// Typed parameter value or inline record (`KEYWORD(arg1, ...)`).
    Typed {
        /// Uppercase type or entity keyword.
        name: String,
        /// Parameter arguments inside the parentheses.
        args: Vec<P21Value>,
    },
}

impl P21Value {
    /// Returns this value as an entity reference `#id` if it is [`P21Value::EntityRef`].
    #[inline]
    pub fn as_entity_ref(&self) -> Option<u64> {
        match self {
            Self::EntityRef(id) => Some(*id),
            _ => None,
        }
    }

    /// Returns this value as an `f64`, coercing integers and unwrapping single-arg typed measures.
    pub fn as_real(&self) -> Option<f64> {
        match self {
            Self::Real(v) => Some(*v),
            Self::Integer(i) => Some(*i as f64),
            Self::Typed { args, .. } if args.len() == 1 => args[0].as_real(),
            _ => None,
        }
    }

    /// Returns this value as an `i64`, unwrapping single-arg typed integers if present.
    pub fn as_integer(&self) -> Option<i64> {
        match self {
            Self::Integer(i) => Some(*i),
            Self::Typed { args, .. } if args.len() == 1 => args[0].as_integer(),
            _ => None,
        }
    }

    /// Returns this value as a `&str` if it is [`P21Value::String`].
    #[inline]
    pub fn as_string(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            Self::Typed { args, .. } if args.len() == 1 => args[0].as_string(),
            _ => None,
        }
    }

    /// Returns this value as an uppercase enum/boolean string without dots.
    #[inline]
    pub fn as_enum(&self) -> Option<&str> {
        match self {
            Self::Enum(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns `Some(true)` for `.T.`, `Some(false)` for `.F.`, or `None` otherwise.
    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Enum(s) if s == "T" || s == "TRUE" => Some(true),
            Self::Enum(s) if s == "F" || s == "FALSE" => Some(false),
            _ => None,
        }
    }

    /// Returns this value as a slice of list items if it is [`P21Value::List`].
    #[inline]
    pub fn as_list(&self) -> Option<&[P21Value]> {
        match self {
            Self::List(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

/// Single entity or header record `NAME(arg1, arg2, ...)`.
#[derive(Debug, Clone, PartialEq)]
pub struct P21Record {
    /// Uppercase STEP entity or header keyword.
    pub name: String,
    /// Positional attribute values.
    pub args: Vec<P21Value>,
}

/// Entity instance stored in a Part-21 `DATA` section (`#id = ...;`).
#[derive(Debug, Clone, PartialEq)]
pub enum P21Entity {
    /// Simple entity instance `#id = NAME(args...);`.
    Simple(P21Record),
    /// Complex entity instance `#id = ( REC1(args...) REC2(args...) ... );`.
    Complex(Vec<P21Record>),
}

impl P21Entity {
    /// Returns all records composing this entity instance.
    #[inline]
    pub fn records(&self) -> &[P21Record] {
        match self {
            Self::Simple(rec) => std::slice::from_ref(rec),
            Self::Complex(recs) => recs.as_slice(),
        }
    }

    /// Returns the first record matching `name` (case-insensitive).
    pub fn find_record(&self, name: &str) -> Option<&P21Record> {
        self.records()
            .iter()
            .find(|r| r.name.eq_ignore_ascii_case(name))
    }
}

/// Parsed ISO 10303-21 `HEADER;` section metadata.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct P21Header {
    /// File description entries from `FILE_DESCRIPTION`.
    pub descriptions: Vec<String>,
    /// Implementation level from `FILE_DESCRIPTION` (for example `'2;1'`).
    pub implementation_level: String,
    /// File name from `FILE_NAME`.
    pub name: String,
    /// Timestamp string from `FILE_NAME`.
    pub time_stamp: String,
    /// Authors listed in `FILE_NAME`.
    pub authors: Vec<String>,
    /// Organizations listed in `FILE_NAME`.
    pub organizations: Vec<String>,
    /// Preprocessor version from `FILE_NAME`.
    pub preprocessor_version: String,
    /// Originating system from `FILE_NAME`.
    pub originating_system: String,
    /// Authorization string from `FILE_NAME`.
    pub authorization: String,
    /// Schema identifiers listed in `FILE_SCHEMA`.
    pub schemas: Vec<String>,
    /// Any additional header records preserved verbatim.
    pub extra_records: Vec<P21Record>,
}

impl P21Header {
    /// Infers [`StepProtocol`] from [`Self::schemas`].
    pub fn detect_protocol(&self) -> StepProtocol {
        for schema in &self.schemas {
            let up = schema.to_ascii_uppercase();
            if up.contains("AP242") || up.contains("MANAGED_MODEL_BASED_3D_ENGINEERING") {
                return StepProtocol::Ap242;
            }
        }
        StepProtocol::Ap214
    }
}

/// Parsed ISO 10303-21 exchange structure containing header metadata and sorted `#id` entities.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct P21File {
    /// Header section metadata.
    pub header: P21Header,
    /// Data section entities keyed deterministically by `#id`.
    pub entities: BTreeMap<u64, P21Entity>,
    /// Preserved Part-21 `/* ... */` comments extracted in input order.
    pub comments: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    IsoHeader,
    IsoFooter,
    Keyword(String),
    EntityRef(u64),
    Integer(i64),
    Real(f64),
    String(String),
    Enum(String),
    Omitted,
    Derived,
    LParen,
    RParen,
    Comma,
    Equals,
    Semicolon,
    Eof,
}

struct Lexer<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    peeked: Option<(Token, usize)>,
    comments: Vec<String>,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            line: 1,
            peeked: None,
            comments: Vec::new(),
        }
    }

    fn peek(&mut self) -> Result<&Token, StepError> {
        if self.peeked.is_none() {
            let tok_line = self.line;
            let tok = self.lex_next()?;
            let err_line = if tok == Token::Eof {
                self.line
            } else {
                tok_line
            };
            self.peeked = Some((tok, err_line));
        }
        self.peeked
            .as_ref()
            .map(|(t, _)| t)
            .ok_or_else(|| StepError::Parse {
                line: self.line,
                message: "lexer internal peek state missing".to_string(),
            })
    }

    fn next(&mut self) -> Result<(Token, usize), StepError> {
        if let Some(pair) = self.peeked.take() {
            return Ok(pair);
        }
        self.skip_ws_and_comments()?;
        let tok_line = self.line;
        let tok = self.lex_next_after_skip()?;
        Ok((tok, tok_line))
    }

    fn lex_next(&mut self) -> Result<Token, StepError> {
        self.skip_ws_and_comments()?;
        self.lex_next_after_skip()
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), StepError> {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() {
                if b == b'\n' {
                    self.line += 1;
                }
                self.pos += 1;
                continue;
            }
            if b == b'/' && self.bytes.get(self.pos + 1) == Some(&b'*') {
                let start_line = self.line;
                self.pos += 2;
                let comment_start = self.pos;
                let mut comment_end = self.pos;
                let mut closed = false;
                while self.pos < self.bytes.len() {
                    if self.bytes[self.pos] == b'\n' {
                        self.line += 1;
                    }
                    if self.bytes[self.pos] == b'*' && self.bytes.get(self.pos + 1) == Some(&b'/') {
                        comment_end = self.pos;
                        self.pos += 2;
                        closed = true;
                        break;
                    }
                    self.pos += 1;
                }
                if !closed {
                    return Err(StepError::Parse {
                        line: start_line,
                        message: "unterminated /* ... */ comment".to_string(),
                    });
                }
                if let Some(raw) = self.input.get(comment_start..comment_end) {
                    let trimmed = raw.trim();
                    if !trimmed.is_empty() {
                        self.comments.push(trimmed.to_string());
                    }
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    fn lex_next_after_skip(&mut self) -> Result<Token, StepError> {
        if self.pos >= self.bytes.len() {
            return Ok(Token::Eof);
        }
        let line = self.line;
        let b = self.bytes[self.pos];
        match b {
            b'(' => {
                self.pos += 1;
                Ok(Token::LParen)
            }
            b')' => {
                self.pos += 1;
                Ok(Token::RParen)
            }
            b',' => {
                self.pos += 1;
                Ok(Token::Comma)
            }
            b'=' => {
                self.pos += 1;
                Ok(Token::Equals)
            }
            b';' => {
                self.pos += 1;
                Ok(Token::Semicolon)
            }
            b'$' => {
                self.pos += 1;
                Ok(Token::Omitted)
            }
            b'*' => {
                self.pos += 1;
                Ok(Token::Derived)
            }
            b'#' => self.lex_entity_ref(line),
            b'\'' => self.lex_string(line),
            b'.' => self.lex_enum(line),
            b'+' | b'-' | b'0'..=b'9' => self.lex_number(line),
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => self.lex_keyword(),
            _ => Err(StepError::Parse {
                line,
                message: format!("unexpected byte 0x{b:02X}"),
            }),
        }
    }

    fn lex_entity_ref(&mut self, line: usize) -> Result<Token, StepError> {
        self.pos += 1;
        let start = self.pos;
        let mut id: u64 = 0;
        while let Some(&b) = self.bytes.get(self.pos) {
            if !b.is_ascii_digit() {
                break;
            }
            let digit = (b - b'0') as u64;
            id = id
                .checked_mul(10)
                .and_then(|v| v.checked_add(digit))
                .ok_or_else(|| StepError::Parse {
                    line,
                    message: "entity identifier #id overflows u64".to_string(),
                })?;
            self.pos += 1;
        }
        if self.pos == start {
            return Err(StepError::Parse {
                line,
                message: "expected digits after '#'".to_string(),
            });
        }
        Ok(Token::EntityRef(id))
    }

    fn lex_string(&mut self, start_line: usize) -> Result<Token, StepError> {
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'\'' {
                if self.bytes.get(self.pos + 1) == Some(&b'\'') {
                    out.push('\'');
                    self.pos += 2;
                    continue;
                }
                self.pos += 1;
                return Ok(Token::String(out));
            }
            if b == b'\n' {
                self.line += 1;
                out.push('\n');
                self.pos += 1;
                continue;
            }
            if b == b'\\' {
                if let Some((decoded, advance)) = self.try_decode_string_escape() {
                    out.push_str(&decoded);
                    self.pos += advance;
                } else {
                    out.push('\\');
                    self.pos += 1;
                }
                continue;
            }
            if b >= 0x80 {
                let tail = self.input.get(self.pos..).ok_or_else(|| StepError::Parse {
                    line: self.line,
                    message: "invalid UTF-8 boundary in string literal".to_string(),
                })?;
                let ch = tail.chars().next().ok_or_else(|| StepError::Parse {
                    line: self.line,
                    message: "unexpected EOF in UTF-8 string literal".to_string(),
                })?;
                out.push(ch);
                self.pos += ch.len_utf8();
                continue;
            }
            out.push(b as char);
            self.pos += 1;
        }
        Err(StepError::Parse {
            line: start_line,
            message: "unterminated string literal".to_string(),
        })
    }

    fn try_decode_string_escape(&self) -> Option<(String, usize)> {
        let rest = self.bytes.get(self.pos..)?;
        if rest.len() < 2 {
            return None;
        }
        match rest[1] {
            b'\\' => Some(("\\".to_string(), 2)),
            b'N' if rest.get(2) == Some(&b'\\') => Some(("\n".to_string(), 3)),
            b'T' if rest.get(2) == Some(&b'\\') => Some(("\t".to_string(), 3)),
            b'F' if rest.get(2) == Some(&b'\\') => Some(("\x0C".to_string(), 3)),
            b'S' if rest.get(2) == Some(&b'\\') => {
                let c = *rest.get(3)?;
                if (0x20..=0x7E).contains(&c) {
                    let ch = char::from(c | 0x80);
                    Some((ch.to_string(), 4))
                } else {
                    None
                }
            }
            b'P' if rest.len() >= 4 && rest[3] == b'\\' && rest[2].is_ascii_alphabetic() => {
                Some((String::new(), 4))
            }
            b'X' if rest.get(2) == Some(&b'\\') => {
                let h0 = *rest.get(3)?;
                let h1 = *rest.get(4)?;
                let byte = parse_hex_u8(h0, h1)?;
                Some((char::from(byte).to_string(), 5))
            }
            b'X' if rest.get(2) == Some(&b'2') && rest.get(3) == Some(&b'\\') => {
                decode_hex_escape(rest, 4, true)
            }
            b'X' if rest.get(2) == Some(&b'4') && rest.get(3) == Some(&b'\\') => {
                decode_hex_escape(rest, 4, false)
            }
            _ => None,
        }
    }

    fn lex_enum(&mut self, line: usize) -> Result<Token, StepError> {
        self.pos += 1;
        let start = self.pos;
        let Some(&first) = self.bytes.get(self.pos) else {
            return Err(StepError::Parse {
                line,
                message: "unterminated enumeration literal".to_string(),
            });
        };
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return Err(StepError::Parse {
                line,
                message: "invalid enumeration literal starting after '.'".to_string(),
            });
        }
        while let Some(&b) = self.bytes.get(self.pos) {
            if b == b'.' {
                let slice = self
                    .input
                    .get(start..self.pos)
                    .ok_or_else(|| StepError::Parse {
                        line,
                        message: "invalid UTF-8 boundary in enumeration".to_string(),
                    })?;
                self.pos += 1;
                return Ok(Token::Enum(slice.to_ascii_uppercase()));
            }
            if !(b.is_ascii_alphanumeric() || b == b'_') {
                return Err(StepError::Parse {
                    line,
                    message: "invalid character in enumeration literal".to_string(),
                });
            }
            self.pos += 1;
        }
        Err(StepError::Parse {
            line,
            message: "unterminated enumeration literal".to_string(),
        })
    }

    fn lex_number(&mut self, line: usize) -> Result<Token, StepError> {
        let start = self.pos;
        if self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        let digit_start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == digit_start {
            return Err(StepError::Parse {
                line,
                message: "expected digit in numeric literal".to_string(),
            });
        }

        let mut is_real = false;
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_real = true;
            self.pos += 1;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_real = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == exp_start {
                return Err(StepError::Parse {
                    line,
                    message: "missing exponent digits in numeric literal".to_string(),
                });
            }
        }

        let slice = self
            .input
            .get(start..self.pos)
            .ok_or_else(|| StepError::Parse {
                line,
                message: "invalid numeric literal slice".to_string(),
            })?;
        if is_real {
            let v: f64 = slice.parse().map_err(|_| StepError::Parse {
                line,
                message: format!("invalid real literal '{slice}'"),
            })?;
            if !v.is_finite() {
                return Err(StepError::Parse {
                    line,
                    message: format!("non-finite real literal '{slice}'"),
                });
            }
            Ok(Token::Real(v))
        } else if let Ok(i) = slice.parse::<i64>() {
            Ok(Token::Integer(i))
        } else {
            let v: f64 = slice.parse().map_err(|_| StepError::Parse {
                line,
                message: format!("invalid integer literal '{slice}'"),
            })?;
            if !v.is_finite() {
                return Err(StepError::Parse {
                    line,
                    message: format!("overflowing numeric literal '{slice}'"),
                });
            }
            Ok(Token::Real(v))
        }
    }

    fn lex_keyword(&mut self) -> Result<Token, StepError> {
        let start = self.pos;
        if let Some(sub) = self.bytes.get(start..start + 16)
            && sub.eq_ignore_ascii_case(b"END-ISO-10303-21")
            && !self
                .bytes
                .get(start + 16)
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            self.pos += 16;
            return Ok(Token::IsoFooter);
        }
        if let Some(sub) = self.bytes.get(start..start + 12)
            && sub.eq_ignore_ascii_case(b"ISO-10303-21")
            && !self
                .bytes
                .get(start + 12)
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            self.pos += 12;
            return Ok(Token::IsoHeader);
        }

        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = self
            .input
            .get(start..self.pos)
            .ok_or_else(|| StepError::Parse {
                line: self.line,
                message: "invalid keyword slice".to_string(),
            })?;
        Ok(Token::Keyword(slice.to_ascii_uppercase()))
    }
}

fn parse_hex_u8(hi: u8, lo: u8) -> Option<u8> {
    let a = hex_nibble(hi)?;
    let b = hex_nibble(lo)?;
    Some((a << 4) | b)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

fn decode_hex_escape(rest: &[u8], hex_start: usize, is_utf16: bool) -> Option<(String, usize)> {
    let mut end = hex_start;
    while end < rest.len() {
        if rest[end] == b'\\' {
            break;
        }
        hex_nibble(rest[end])?;
        end += 1;
    }
    let terminator = rest.get(end..end + 4)?;
    if terminator != b"\\X0\\" {
        return None;
    }
    let hex = rest.get(hex_start..end)?;
    let advance = end + 4;
    if is_utf16 {
        if hex.is_empty() || !hex.len().is_multiple_of(4) {
            return None;
        }
        let mut units = Vec::with_capacity(hex.len() / 4);
        for chunk in hex.as_chunks::<4>().0 {
            let hi = parse_hex_u8(chunk[0], chunk[1])?;
            let lo = parse_hex_u8(chunk[2], chunk[3])?;
            units.push(u16::from_be_bytes([hi, lo]));
        }
        let mut out = String::new();
        for res in char::decode_utf16(units) {
            out.push(res.ok()?);
        }
        Some((out, advance))
    } else {
        if hex.is_empty() || !hex.len().is_multiple_of(8) {
            return None;
        }
        let mut out = String::new();
        for chunk in hex.as_chunks::<8>().0 {
            let b0 = parse_hex_u8(chunk[0], chunk[1])?;
            let b1 = parse_hex_u8(chunk[2], chunk[3])?;
            let b2 = parse_hex_u8(chunk[4], chunk[5])?;
            let b3 = parse_hex_u8(chunk[6], chunk[7])?;
            let cp = u32::from_be_bytes([b0, b1, b2, b3]);
            out.push(char::from_u32(cp)?);
        }
        Some((out, advance))
    }
}

enum OpenContainer {
    List { items: Vec<P21Value> },
    Typed { name: String, items: Vec<P21Value> },
}

/// Parses an ISO 10303-21 Part-21 exchange string into [`P21File`].
///
/// Enforces [`MAX_NESTING`] (`128`) and [`MAX_ENTITIES`] (`2_000_000`) with zero panics or
/// unbounded recursion on malformed or adversarial inputs.
pub fn parse_p21(input: &str) -> Result<P21File, StepError> {
    let mut lex = Lexer::new(input);
    expect_token(&mut lex, &Token::IsoHeader, "ISO-10303-21")?;
    expect_token(&mut lex, &Token::Semicolon, "';'")?;

    expect_keyword(&mut lex, "HEADER")?;
    expect_token(&mut lex, &Token::Semicolon, "';'")?;

    let mut header = P21Header::default();
    loop {
        match lex.peek()? {
            Token::Keyword(kw) if kw == "ENDSEC" => {
                let _ = lex.next()?;
                expect_token(&mut lex, &Token::Semicolon, "';'")?;
                break;
            }
            Token::Eof => {
                return Err(StepError::Parse {
                    line: lex.line,
                    message: "unexpected EOF inside HEADER section".to_string(),
                });
            }
            _ => {
                let rec = parse_record(&mut lex, 0)?;
                expect_token(&mut lex, &Token::Semicolon, "';'")?;
                apply_header_record(&mut header, rec);
            }
        }
    }

    let mut entities: BTreeMap<u64, P21Entity> = BTreeMap::new();
    loop {
        match lex.peek()? {
            Token::IsoFooter => {
                let _ = lex.next()?;
                expect_token(&mut lex, &Token::Semicolon, "';'")?;
                break;
            }
            Token::Keyword(kw) if kw == "DATA" => {
                let _ = lex.next()?;
                if lex.peek()? == &Token::LParen {
                    let _ = parse_arg_list(&mut lex, 0)?;
                }
                expect_token(&mut lex, &Token::Semicolon, "';'")?;
                parse_data_section(&mut lex, &mut entities)?;
            }
            Token::Eof => {
                return Err(StepError::Parse {
                    line: lex.line,
                    message: "missing END-ISO-10303-21;".to_string(),
                });
            }
            other => {
                let message = format!("expected DATA or END-ISO-10303-21, found {other:?}");
                return Err(StepError::Parse {
                    line: lex.line,
                    message,
                });
            }
        }
    }

    if lex.peek()? != &Token::Eof {
        return Err(StepError::Parse {
            line: lex.line,
            message: "trailing tokens after END-ISO-10303-21;".to_string(),
        });
    }

    Ok(P21File {
        header,
        entities,
        comments: lex.comments,
    })
}

fn parse_data_section(
    lex: &mut Lexer<'_>,
    entities: &mut BTreeMap<u64, P21Entity>,
) -> Result<(), StepError> {
    loop {
        match lex.peek()? {
            Token::Keyword(kw) if kw == "ENDSEC" => {
                let _ = lex.next()?;
                expect_token(lex, &Token::Semicolon, "';'")?;
                return Ok(());
            }
            &Token::EntityRef(id) => {
                let (_, id_line) = lex.next()?;
                if entities.len() >= MAX_ENTITIES {
                    return Err(StepError::InvalidEntity {
                        id,
                        message: format!("entity limit {MAX_ENTITIES} exceeded"),
                    });
                }
                if entities.contains_key(&id) {
                    return Err(StepError::InvalidEntity {
                        id,
                        message: format!("duplicate entity identifier #{id} at line {id_line}"),
                    });
                }
                expect_token(lex, &Token::Equals, "'='")?;
                let entity = if lex.peek()? == &Token::LParen {
                    let _ = lex.next()?;
                    let mut recs = Vec::new();
                    while lex.peek()? != &Token::RParen {
                        if lex.peek()? == &Token::Eof {
                            return Err(StepError::Parse {
                                line: lex.line,
                                message: format!("unterminated complex entity #{id}"),
                            });
                        }
                        recs.push(parse_record(lex, 1)?);
                    }
                    let _ = lex.next()?;
                    if recs.is_empty() {
                        return Err(StepError::InvalidEntity {
                            id,
                            message: "empty complex entity instance".to_string(),
                        });
                    }
                    P21Entity::Complex(recs)
                } else {
                    P21Entity::Simple(parse_record(lex, 0)?)
                };
                expect_token(lex, &Token::Semicolon, "';'")?;
                entities.insert(id, entity);
            }
            Token::Eof => {
                return Err(StepError::Parse {
                    line: lex.line,
                    message: "unexpected EOF inside DATA section".to_string(),
                });
            }
            other => {
                let message = format!("expected #id or ENDSEC inside DATA, found {other:?}");
                return Err(StepError::Parse {
                    line: lex.line,
                    message,
                });
            }
        }
    }
}

fn parse_record(lex: &mut Lexer<'_>, base_depth: usize) -> Result<P21Record, StepError> {
    let (tok, line) = lex.next()?;
    let Token::Keyword(name) = tok else {
        return Err(StepError::Parse {
            line,
            message: format!("expected entity keyword, found {tok:?}"),
        });
    };
    let args = parse_arg_list(lex, base_depth)?;
    Ok(P21Record { name, args })
}

fn parse_arg_list(lex: &mut Lexer<'_>, base_depth: usize) -> Result<Vec<P21Value>, StepError> {
    expect_token(lex, &Token::LParen, "'('")?;
    let next_depth = base_depth + 1;
    if next_depth > MAX_NESTING {
        return Err(StepError::NestingLimitExceeded(next_depth));
    }
    if lex.peek()? == &Token::RParen {
        let _ = lex.next()?;
        return Ok(Vec::new());
    }

    let mut stack = vec![OpenContainer::List { items: Vec::new() }];
    parse_values_into_stack(lex, base_depth, &mut stack)?;

    if stack.len() != 1 {
        return Err(StepError::Parse {
            line: lex.line,
            message: "unbalanced parentheses in record argument list".to_string(),
        });
    }
    match stack.pop() {
        Some(OpenContainer::List { items }) => Ok(items),
        _ => Err(StepError::Parse {
            line: lex.line,
            message: "internal parser stack mismatch".to_string(),
        }),
    }
}

fn parse_values_into_stack(
    lex: &mut Lexer<'_>,
    base_depth: usize,
    stack: &mut Vec<OpenContainer>,
) -> Result<(), StepError> {
    loop {
        let (tok, line) = lex.next()?;
        let val_opt = match tok {
            Token::Omitted => Some(P21Value::Omitted),
            Token::Derived => Some(P21Value::Derived),
            Token::Integer(i) => Some(P21Value::Integer(i)),
            Token::Real(r) => Some(P21Value::Real(r)),
            Token::String(s) => Some(P21Value::String(s)),
            Token::Enum(e) => Some(P21Value::Enum(e)),
            Token::EntityRef(id) => Some(P21Value::EntityRef(id)),
            Token::LParen => {
                let depth = base_depth + stack.len() + 1;
                if depth > MAX_NESTING {
                    return Err(StepError::NestingLimitExceeded(depth));
                }
                if lex.peek()? == &Token::RParen {
                    let _ = lex.next()?;
                    Some(P21Value::List(Vec::new()))
                } else {
                    stack.push(OpenContainer::List { items: Vec::new() });
                    None
                }
            }
            Token::Keyword(name) => {
                if lex.peek()? != &Token::LParen {
                    return Err(StepError::Parse {
                        line,
                        message: format!("unexpected bare keyword '{name}'"),
                    });
                }
                let _ = lex.next()?;
                let depth = base_depth + stack.len() + 1;
                if depth > MAX_NESTING {
                    return Err(StepError::NestingLimitExceeded(depth));
                }
                if lex.peek()? == &Token::RParen {
                    let _ = lex.next()?;
                    Some(P21Value::Typed {
                        name,
                        args: Vec::new(),
                    })
                } else {
                    stack.push(OpenContainer::Typed {
                        name,
                        items: Vec::new(),
                    });
                    None
                }
            }
            other => {
                return Err(StepError::Parse {
                    line,
                    message: format!("expected attribute value, found {other:?}"),
                });
            }
        };

        let Some(mut completed) = val_opt else {
            continue;
        };

        loop {
            if let Some(top) = stack.last_mut() {
                match top {
                    OpenContainer::List { items } | OpenContainer::Typed { items, .. } => {
                        items.push(completed);
                    }
                }
            }
            match lex.peek()? {
                Token::Comma => {
                    let _ = lex.next()?;
                    break;
                }
                Token::RParen => {
                    let _ = lex.next()?;
                    let popped = stack.pop().ok_or_else(|| StepError::Parse {
                        line: lex.line,
                        message: "unexpected ')'".to_string(),
                    })?;
                    completed = match popped {
                        OpenContainer::List { items } => P21Value::List(items),
                        OpenContainer::Typed { name, items } => {
                            P21Value::Typed { name, args: items }
                        }
                    };
                    if stack.is_empty() {
                        if let P21Value::List(items) = completed {
                            stack.push(OpenContainer::List { items });
                            return Ok(());
                        }
                        return Err(StepError::Parse {
                            line: lex.line,
                            message: "unexpected typed top-level container".to_string(),
                        });
                    }
                }
                other => {
                    let message = format!("expected ',' or ')', found {other:?}");
                    return Err(StepError::Parse {
                        line: lex.line,
                        message,
                    });
                }
            }
        }
    }
}

fn expect_token(lex: &mut Lexer<'_>, expected: &Token, label: &str) -> Result<(), StepError> {
    let (tok, line) = lex.next()?;
    if &tok == expected {
        Ok(())
    } else {
        Err(StepError::Parse {
            line,
            message: format!("expected {label}, found {tok:?}"),
        })
    }
}

fn expect_keyword(lex: &mut Lexer<'_>, kw: &str) -> Result<(), StepError> {
    let (tok, line) = lex.next()?;
    match tok {
        Token::Keyword(got) if got == kw => Ok(()),
        other => Err(StepError::Parse {
            line,
            message: format!("expected '{kw}', found {other:?}"),
        }),
    }
}

fn extract_string_list(val: &P21Value) -> Vec<String> {
    match val {
        P21Value::List(items) => items
            .iter()
            .filter_map(|v| v.as_string().map(ToString::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

fn apply_header_record(header: &mut P21Header, rec: P21Record) {
    match rec.name.as_str() {
        "FILE_DESCRIPTION" => {
            if let Some(d) = rec.args.first() {
                header.descriptions = extract_string_list(d);
            }
            if let Some(lvl) = rec.args.get(1).and_then(P21Value::as_string) {
                header.implementation_level = lvl.to_string();
            }
        }
        "FILE_NAME" => {
            if let Some(n) = rec.args.first().and_then(P21Value::as_string) {
                header.name = n.to_string();
            }
            if let Some(ts) = rec.args.get(1).and_then(P21Value::as_string) {
                header.time_stamp = ts.to_string();
            }
            if let Some(a) = rec.args.get(2) {
                header.authors = extract_string_list(a);
            }
            if let Some(o) = rec.args.get(3) {
                header.organizations = extract_string_list(o);
            }
            if let Some(pv) = rec.args.get(4).and_then(P21Value::as_string) {
                header.preprocessor_version = pv.to_string();
            }
            if let Some(os) = rec.args.get(5).and_then(P21Value::as_string) {
                header.originating_system = os.to_string();
            }
            if let Some(au) = rec.args.get(6).and_then(P21Value::as_string) {
                header.authorization = au.to_string();
            }
        }
        "FILE_SCHEMA" => {
            if let Some(s) = rec.args.first() {
                header.schemas = extract_string_list(s);
            }
        }
        _ => header.extra_records.push(rec),
    }
}

/// Deterministically formats a [`P21File`] into an ISO 10303-21 Part-21 string sorted by `#id`.
pub fn write_p21(file: &P21File) -> String {
    let mut out = String::new();
    out.push_str("ISO-10303-21;\n");
    out.push_str("HEADER;\n");

    let desc_list = if file.header.descriptions.is_empty() {
        vec![P21Value::String("STEP exchange".to_string())]
    } else {
        file.header
            .descriptions
            .iter()
            .cloned()
            .map(P21Value::String)
            .collect()
    };
    let impl_lvl = if file.header.implementation_level.is_empty() {
        "2;1".to_string()
    } else {
        file.header.implementation_level.clone()
    };
    write_record(
        &mut out,
        &P21Record {
            name: "FILE_DESCRIPTION".to_string(),
            args: vec![P21Value::List(desc_list), P21Value::String(impl_lvl)],
        },
    );
    out.push_str(";\n");

    let authors = file
        .header
        .authors
        .iter()
        .cloned()
        .map(P21Value::String)
        .collect();
    let orgs = file
        .header
        .organizations
        .iter()
        .cloned()
        .map(P21Value::String)
        .collect();
    write_record(
        &mut out,
        &P21Record {
            name: "FILE_NAME".to_string(),
            args: vec![
                P21Value::String(file.header.name.clone()),
                P21Value::String(file.header.time_stamp.clone()),
                P21Value::List(authors),
                P21Value::List(orgs),
                P21Value::String(file.header.preprocessor_version.clone()),
                P21Value::String(file.header.originating_system.clone()),
                P21Value::String(file.header.authorization.clone()),
            ],
        },
    );
    out.push_str(";\n");

    let schemas = if file.header.schemas.is_empty() {
        vec![P21Value::String("AUTOMOTIVE_DESIGN".to_string())]
    } else {
        file.header
            .schemas
            .iter()
            .cloned()
            .map(P21Value::String)
            .collect()
    };
    write_record(
        &mut out,
        &P21Record {
            name: "FILE_SCHEMA".to_string(),
            args: vec![P21Value::List(schemas)],
        },
    );
    out.push_str(";\n");

    for extra in &file.header.extra_records {
        write_record(&mut out, extra);
        out.push_str(";\n");
    }

    out.push_str("ENDSEC;\n");
    out.push_str("DATA;\n");

    for comment in &file.comments {
        let trimmed = comment.trim();
        if trimmed.is_empty() {
            continue;
        }
        let sanitized = trimmed.replace("*/", "* /").replace("/*", "/ *");
        let _ = writeln!(out, "/* {sanitized} */");
    }

    for (&id, ent) in &file.entities {
        let _ = write!(out, "#{id} = ");
        match ent {
            P21Entity::Simple(rec) => {
                write_record(&mut out, rec);
                out.push_str(";\n");
            }
            P21Entity::Complex(recs) => {
                out.push_str("( ");
                for (idx, rec) in recs.iter().enumerate() {
                    if idx > 0 {
                        out.push(' ');
                    }
                    write_record(&mut out, rec);
                }
                out.push_str(" );\n");
            }
        }
    }

    out.push_str("ENDSEC;\n");
    out.push_str("END-ISO-10303-21;\n");
    out
}

pub(crate) fn format_p21_record(rec: &P21Record) -> String {
    let mut out = String::new();
    write_record(&mut out, rec);
    out
}

pub(crate) fn parse_p21_record(input: &str) -> Result<P21Record, StepError> {
    let mut lex = Lexer::new(input);
    let rec = parse_record(&mut lex, 0)?;
    if lex.peek()? != &Token::Eof {
        return Err(StepError::Parse {
            line: lex.line,
            message: "unexpected trailing tokens in Part-21 record".to_string(),
        });
    }
    Ok(rec)
}

fn write_record(out: &mut String, rec: &P21Record) {
    out.push_str(&rec.name);
    out.push('(');
    for (idx, arg) in rec.args.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write_value(out, arg);
    }
    out.push(')');
}

fn write_value(out: &mut String, val: &P21Value) {
    match val {
        P21Value::Omitted => out.push('$'),
        P21Value::Derived => out.push('*'),
        P21Value::Integer(i) => {
            let _ = write!(out, "{i}");
        }
        P21Value::Real(r) => write_step_real(out, *r),
        P21Value::String(s) => write_step_string(out, s),
        P21Value::Enum(e) => {
            out.push('.');
            out.push_str(e);
            out.push('.');
        }
        P21Value::EntityRef(id) => {
            let _ = write!(out, "#{id}");
        }
        P21Value::List(items) => {
            out.push('(');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write_value(out, item);
            }
            out.push(')');
        }
        P21Value::Typed { name, args } => {
            out.push_str(name);
            out.push('(');
            for (idx, arg) in args.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write_value(out, arg);
            }
            out.push(')');
        }
    }
}

fn write_step_real(out: &mut String, val: f64) {
    let v = if !val.is_finite() || val == 0.0 {
        0.0
    } else {
        val
    };
    let s = format!("{v:?}");
    if let Some(exp_pos) = s.find(['e', 'E']) {
        let (mant, exp) = s.split_at(exp_pos);
        out.push_str(mant);
        if !mant.contains('.') {
            out.push('.');
        }
        out.push('E');
        out.push_str(&exp[1..]);
    } else {
        out.push_str(&s);
        if !s.contains('.') {
            out.push('.');
        }
    }
}

fn write_step_string(out: &mut String, s: &str) {
    out.push('\'');
    let mut in_u16 = false;
    for ch in s.chars() {
        let code = ch as u32;
        if code <= 0x7E && (code >= 0x20 || ch == '\n' || ch == '\t') {
            if in_u16 {
                out.push_str("\\X0\\");
                in_u16 = false;
            }
            match ch {
                '\'' => out.push_str("''"),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\N\\"),
                '\t' => out.push_str("\\T\\"),
                _ => out.push(ch),
            }
        } else {
            if !in_u16 {
                out.push_str("\\X2\\");
                in_u16 = true;
            }
            let mut buf = [0u16; 2];
            for u in ch.encode_utf16(&mut buf) {
                let _ = write!(out, "{u:04X}");
            }
        }
    }
    if in_u16 {
        out.push_str("\\X0\\");
    }
    out.push('\'');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lex_and_parse_comments_escapes_and_complex_entities() -> Result<(), StepError> {
        let src = r#"ISO-10303-21;
/* header comment
   spanning two lines */
HEADER;
FILE_DESCRIPTION(('Part''s test \N\ line2 \X2\00B0\X0\ \S\0'), '2;1');
FILE_NAME('C:\Vendor\part.stp', '2026-01-01T00:00:00', ('Alice'), ('Org'), '', '', '');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF_1_1_0'));
ENDSEC;
DATA;
#20 = ( BOUNDED_SURFACE() B_SPLINE_SURFACE(1, 1, ((#1, #2), (#3, #4)), .UNSPECIFIED., .F., .F., .F.) B_SPLINE_SURFACE_WITH_KNOTS((2, 2), (2, 2), (0., 1.), (0., 1.), .UNSPECIFIED.) GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE(((1., 1.), (1., 1.))) REPRESENTATION_ITEM('') SURFACE() );
#10 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #1);
#1 = CARTESIAN_POINT('origin', (0., -1.5E-03, 1.E+02));
ENDSEC;
END-ISO-10303-21;
"#;
        let parsed = parse_p21(src)?;
        assert_eq!(parsed.header.detect_protocol(), StepProtocol::Ap242);
        assert_eq!(
            parsed.header.descriptions.first().map(String::as_str),
            Some("Part's test \n line2 ° °")
        );
        assert_eq!(parsed.header.name, "C:\\Vendor\\part.stp");
        assert_eq!(parsed.entities.len(), 3);
        let ids: Vec<u64> = parsed.entities.keys().copied().collect();
        assert_eq!(ids, vec![1, 10, 20]);

        let written = write_p21(&parsed);
        let reparsed = parse_p21(&written)?;
        assert_eq!(reparsed.entities.len(), 3);
        assert_eq!(reparsed.header.name, parsed.header.name);
        let pos_1 = written.find("#1 =").ok_or_else(|| StepError::Parse {
            line: 1,
            message: "missing #1".to_string(),
        })?;
        let pos_10 = written.find("#10 =").ok_or_else(|| StepError::Parse {
            line: 1,
            message: "missing #10".to_string(),
        })?;
        let pos_20 = written.find("#20 =").ok_or_else(|| StepError::Parse {
            line: 1,
            message: "missing #20".to_string(),
        })?;
        assert!(pos_1 < pos_10 && pos_10 < pos_20);
        Ok(())
    }

    #[test]
    fn rejects_unterminated_comment_string_and_excessive_nesting() {
        let bad_comment = "ISO-10303-21;\nHEADER;\n/* never closed\nENDSEC;";
        assert!(matches!(
            parse_p21(bad_comment),
            Err(StepError::Parse { line: 3, .. })
        ));

        let bad_str = "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('open), '2;1');";
        assert!(matches!(parse_p21(bad_str), Err(StepError::Parse { .. })));

        let mut deep = String::from(
            "ISO-10303-21;HEADER;FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));ENDSEC;DATA;#1 = NODE(",
        );
        for _ in 0..(MAX_NESTING + 8) {
            deep.push('(');
        }
        deep.push_str("1.");
        for _ in 0..(MAX_NESTING + 8) {
            deep.push(')');
        }
        deep.push_str(");ENDSEC;END-ISO-10303-21;");
        assert!(matches!(
            parse_p21(&deep),
            Err(StepError::NestingLimitExceeded(_))
        ));
    }

    #[test]
    fn fuzz_500_adversarial_and_malformed_inputs_never_panic() {
        let seed_valid = "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('a'),'2;1');\nFILE_NAME('n','',(''),(''),'','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n#1=CARTESIAN_POINT('',(0.,0.,0.));\n#2=DIRECTION('',(0.,0.,1.));\n#3=(A() B(#1,#2,.T.,$,*,LENGTH_MEASURE(2.5E-3)));\nENDSEC;\nEND-ISO-10303-21;\n";
        let bytes = seed_valid.as_bytes();
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let next_u64 = |state: &mut u64| -> u64 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        let tokens = [
            "ISO-10303-21;",
            "HEADER;",
            "DATA;",
            "ENDSEC;",
            "END-ISO-10303-21;",
            "#",
            "#1",
            "#999999999999999999999999999999",
            "=",
            "(",
            ")",
            ",",
            ";",
            "$",
            "*",
            "/*",
            "*/",
            "'",
            "''",
            "\\X2\\FFFF",
            "\\X0\\",
            "\\S\\",
            ".T.",
            ".BAD",
            "1E999",
            "-",
            "1.",
            "CARTESIAN_POINT",
            "\n",
        ];

        for case in 0..500usize {
            let mut sample = String::new();
            match case % 5 {
                0 => {
                    // Truncated valid file.
                    let cut = (next_u64(&mut rng) as usize) % (bytes.len() + 1);
                    if let Ok(prefix) = std::str::from_utf8(&bytes[..cut]) {
                        sample.push_str(prefix);
                    }
                }
                1 => {
                    // Single-byte mutation of valid file.
                    let mut buf = bytes.to_vec();
                    let edits = 1 + ((next_u64(&mut rng) as usize) % 6);
                    for _ in 0..edits {
                        let idx = (next_u64(&mut rng) as usize) % buf.len();
                        buf[idx] = (next_u64(&mut rng) & 0x7F) as u8;
                    }
                    sample = String::from_utf8_lossy(&buf).into_owned();
                }
                2 => {
                    // Deep nesting probe around MAX_NESTING.
                    let depth = 120 + ((next_u64(&mut rng) as usize) % 24);
                    sample.push_str("ISO-10303-21;HEADER;ENDSEC;DATA;#1=A(");
                    for _ in 0..depth {
                        sample.push('(');
                    }
                    sample.push('1');
                    for _ in 0..depth {
                        sample.push(')');
                    }
                    sample.push_str(");ENDSEC;END-ISO-10303-21;");
                }
                3 => {
                    // Random Part-21 token soup.
                    let count = 4 + ((next_u64(&mut rng) as usize) % 48);
                    for _ in 0..count {
                        let idx = (next_u64(&mut rng) as usize) % tokens.len();
                        sample.push_str(tokens[idx]);
                    }
                }
                _ => {
                    // Unescaped binary/UTF-8 bytes inside DATA.
                    sample.push_str("ISO-10303-21;HEADER;ENDSEC;DATA;");
                    let n = (next_u64(&mut rng) as usize) % 64;
                    for _ in 0..n {
                        let code = (next_u64(&mut rng) % 0x110000) as u32;
                        if let Some(ch) = char::from_u32(code) {
                            sample.push(ch);
                        }
                    }
                }
            }
            let _ = parse_p21(&sample);
        }
    }
}
