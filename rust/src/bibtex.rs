//! BibTeX / BibLaTeX parser (code-point offsets, like the Python reference).

use crate::unicode::{is_ascii_letter, is_ws, lower_str, slice};
use std::collections::HashMap;

pub struct Entry {
    pub etype: String,
    pub key: String,
    /// fields in order of first appearance
    pub fields: Vec<(String, String)>,
    /// value spans (code-point offsets into the input text)
    pub spans: HashMap<String, (usize, usize)>,
    pub start: usize,
    pub close: usize,
}

impl Entry {
    pub fn get(&self, name: &str) -> Option<&str> {
        self.fields.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    pub fn has(&self, name: &str) -> bool {
        self.fields.iter().any(|(k, _)| k == name)
    }
}

struct ParseError(String);

fn is_name_char(c: char) -> bool {
    !(is_ws(c) || matches!(c, '=' | ',' | '{' | '}' | '(' | ')' | '"' | '#' | '%'))
}

fn skip_ws(t: &[char], mut p: usize) -> usize {
    while p < t.len() && is_ws(t[p]) {
        p += 1;
    }
    p
}

fn find(t: &[char], c: char, from: usize) -> Option<usize> {
    (from..t.len()).find(|&i| t[i] == c)
}

fn read_braced(t: &[char], p: usize) -> Result<(String, usize), ParseError> {
    let mut depth: i64 = 0;
    let n = t.len();
    let mut j = p;
    while j < n {
        let c = t[j];
        if c == '\\' && j + 1 < n {
            j += 2;
            continue;
        }
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return Ok((slice(t, p + 1, j), j + 1));
            }
        }
        j += 1;
    }
    Err(ParseError("unbalanced braces".into()))
}

fn read_quoted(t: &[char], p: usize) -> Result<(String, usize), ParseError> {
    let mut depth: i64 = 0;
    let n = t.len();
    let mut j = p + 1;
    while j < n {
        let c = t[j];
        if c == '\\' && j + 1 < n {
            j += 2;
            continue;
        }
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
        } else if c == '"' && depth == 0 {
            return Ok((slice(t, p + 1, j), j + 1));
        }
        j += 1;
    }
    Err(ParseError("unterminated quoted value".into()))
}

/// Python repr() of a one-character string (for error messages).
fn py_repr_char(c: char) -> String {
    match c {
        '\'' => "\"'\"".to_string(),
        '\\' => "'\\\\'".to_string(),
        '\n' => "'\\n'".to_string(),
        '\r' => "'\\r'".to_string(),
        '\t' => "'\\t'".to_string(),
        c if (c as u32) < 0x20 || c as u32 == 0x7f => format!("'\\x{:02x}'", c as u32),
        c => format!("'{}'", c),
    }
}

fn read_value(
    t: &[char],
    p0: usize,
    macros: &HashMap<String, String>,
    warnings: &mut Vec<String>,
    key: &str,
) -> Result<(String, usize, usize, usize), ParseError> {
    let mut parts = String::new();
    let n = t.len();
    let mut p = skip_ws(t, p0);
    let start = p;
    let end;
    loop {
        p = skip_ws(t, p);
        if p >= n {
            return Err(ParseError("missing value".into()));
        }
        let c = t[p];
        let content;
        if c == '{' {
            let (s, q) = read_braced(t, p)?;
            content = s;
            p = q;
        } else if c == '"' {
            let (s, q) = read_quoted(t, p)?;
            content = s;
            p = q;
        } else if c.is_ascii_digit() {
            let mut q = p;
            while q < n && t[q].is_ascii_digit() {
                q += 1;
            }
            content = slice(t, p, q);
            p = q;
        } else if is_name_char(c) {
            let mut q = p;
            while q < n && is_name_char(t[q]) {
                q += 1;
            }
            let name = slice(t, p, q);
            let low = lower_str(&name);
            if let Some(v) = macros.get(&low) {
                content = v.clone();
            } else {
                warnings.push(format!("{}: undefined macro '{}'", key, name));
                content = name;
            }
            p = q;
        } else {
            return Err(ParseError(format!("unexpected character {} in value", py_repr_char(c))));
        }
        parts.push_str(&content);
        let e = p;
        p = skip_ws(t, p);
        if p < n && t[p] == '#' {
            p += 1;
            continue;
        }
        end = e;
        break;
    }
    Ok((parts, start, end, p))
}

/// Error recovery: index of the next '@' that starts a line (or end of text).
fn skip_entry(t: &[char], p: usize) -> usize {
    let n = t.len();
    let mut j = p;
    loop {
        match find(t, '@', j) {
            None => return n,
            Some(a) => {
                let mut k = a as i64 - 1;
                while k >= 0 && (t[k as usize] == ' ' || t[k as usize] == '\t') {
                    k -= 1;
                }
                if k < 0 || t[k as usize] == '\n' || t[k as usize] == '\r' {
                    return a;
                }
                j = a + 1;
            }
        }
    }
}

pub fn months() -> Vec<(&'static str, &'static str)> {
    vec![
        ("jan", "January"),
        ("feb", "February"),
        ("mar", "March"),
        ("apr", "April"),
        ("may", "May"),
        ("jun", "June"),
        ("jul", "July"),
        ("aug", "August"),
        ("sep", "September"),
        ("oct", "October"),
        ("nov", "November"),
        ("dec", "December"),
    ]
}

pub fn parse_bibtex(text: &[char], warnings: &mut Vec<String>) -> Vec<Entry> {
    let mut macros: HashMap<String, String> = HashMap::new();
    for (k, v) in months() {
        macros.insert(k.to_string(), v.to_string());
    }
    let mut entries = Vec::new();
    let n = text.len();
    let mut i = 0usize;
    loop {
        let at = match find(text, '@', i) {
            None => break,
            Some(a) => a,
        };
        let j = skip_ws(text, at + 1);
        let mut k = j;
        while k < n && (is_ascii_letter(text[k]) || text[k].is_ascii_digit() || text[k] == '_' || text[k] == '-') {
            k += 1;
        }
        let etype = lower_str(&slice(text, j, k));
        let m = skip_ws(text, k);
        if etype.is_empty() || m >= n || (text[m] != '{' && text[m] != '(') {
            i = at + 1;
            continue;
        }
        let close_c = if text[m] == '{' { '}' } else { ')' };
        if etype == "comment" || etype == "preamble" {
            if text[m] == '{' {
                match read_braced(text, m) {
                    Ok((_, q)) => i = q,
                    Err(_) => i = skip_entry(text, m + 1),
                }
            } else {
                i = match find(text, ')', m) {
                    None => n,
                    Some(q) => q + 1,
                };
            }
            continue;
        }
        if etype == "string" {
            let r: Result<usize, ParseError> = (|| {
                let mut p = skip_ws(text, m + 1);
                let mut q = p;
                while q < n && is_name_char(text[q]) {
                    q += 1;
                }
                let name = slice(text, p, q);
                p = skip_ws(text, q);
                if name.is_empty() || p >= n || text[p] != '=' {
                    return Err(ParseError("malformed @string".into()));
                }
                let (value, _, _, p2) = read_value(text, p + 1, &macros, warnings, "@string")?;
                macros.insert(lower_str(&name), value);
                p = skip_ws(text, p2);
                if p < n && text[p] == close_c {
                    p += 1;
                }
                Ok(p)
            })();
            match r {
                Ok(p) => i = p,
                Err(e) => {
                    warnings.push(format!("@string at offset {}: {}", at, e.0));
                    i = skip_entry(text, m + 1);
                }
            }
            continue;
        }
        // regular entry
        let mut p = skip_ws(text, m + 1);
        let mut q = p;
        while q < n && text[q] != ',' && !is_ws(text[q]) && text[q] != close_c && text[q] != '}' {
            q += 1;
        }
        let key = slice(text, p, q);
        p = skip_ws(text, q);
        if p < n && text[p] == ',' {
            p += 1;
        }
        let ctx_key = if key.is_empty() { format!("@{}", etype) } else { key.clone() };
        let mut fields: Vec<(String, String)> = Vec::new();
        let mut spans: HashMap<String, (usize, usize)> = HashMap::new();
        let r: Result<usize, ParseError> = (|| {
            loop {
                p = skip_ws(text, p);
                if p >= n {
                    return Err(ParseError("unterminated entry".into()));
                }
                let c = text[p];
                if c == close_c {
                    break;
                }
                if c == ',' {
                    p += 1;
                    continue;
                }
                let mut q = p;
                while q < n && is_name_char(text[q]) {
                    q += 1;
                }
                let name = lower_str(&slice(text, p, q));
                if name.is_empty() {
                    return Err(ParseError(format!("unexpected character {}", py_repr_char(c))));
                }
                p = skip_ws(text, q);
                if p >= n || text[p] != '=' {
                    return Err(ParseError(format!("missing '=' after field '{}'", name)));
                }
                let (value, vs, ve, p2) = read_value(text, p + 1, &macros, warnings, &ctx_key)?;
                p = p2;
                if fields.iter().any(|(k, _)| *k == name) {
                    warnings.push(format!("{}: duplicate field '{}' ignored", key, name));
                } else {
                    spans.insert(name.clone(), (vs, ve));
                    fields.push((name, value));
                }
            }
            Ok(p)
        })();
        match r {
            Ok(p) => {
                entries.push(Entry { etype: etype.clone(), key, fields, spans, start: at, close: p });
                i = p + 1;
            }
            Err(e) => {
                warnings.push(format!("{} (offset {}): {}; entry skipped", ctx_key, at, e.0));
                i = skip_entry(text, m + 1);
            }
        }
    }
    entries
}
