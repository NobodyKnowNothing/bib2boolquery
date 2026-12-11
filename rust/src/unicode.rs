//! Unicode helpers with exactly the semantics of the Python reference
//! implementation (tables generated from Python's `unicodedata`).

use crate::unicode_tables::{CAT_NAMES, CAT_RANGES, LOWER_MAP, UPPER_RANGES};
use unicode_normalization::UnicodeNormalization;

/// General category (two-letter name) of a character.
pub fn gcat(c: char) -> &'static str {
    CAT_NAMES[cat_index(c) as usize]
}

fn cat_index(c: char) -> u8 {
    let cp = c as u32;
    let mut lo = 0usize;
    let mut hi = CAT_RANGES.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let (a, b, v) = CAT_RANGES[mid];
        if cp < a {
            hi = mid;
        } else if cp > b {
            lo = mid + 1;
        } else {
            return v;
        }
    }
    0
}

fn major(c: char) -> u8 {
    gcat(c).as_bytes()[0]
}

pub fn is_unassigned(c: char) -> bool {
    cat_index(c) == 0
}

pub fn is_letter_or_number(c: char) -> bool {
    let m = major(c);
    m == b'L' || m == b'N'
}

pub fn is_word_char(c: char) -> bool {
    let k = gcat(c);
    let m = k.as_bytes()[0];
    m == b'L' || m == b'N' || k == "Mn" || k == "Mc"
}

pub fn is_letter(c: char) -> bool {
    major(c) == b'L'
}

pub fn is_punct_cat(c: char) -> bool {
    major(c) == b'P'
}

pub fn is_other_cat(c: char) -> bool {
    major(c) == b'C'
}

pub fn is_upper_char(c: char) -> bool {
    let cp = c as u32;
    let mut lo = 0usize;
    let mut hi = UPPER_RANGES.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let (a, b) = UPPER_RANGES[mid];
        if cp < a {
            hi = mid;
        } else if cp > b {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

fn lower_map(c: char) -> Option<&'static [u32; 3]> {
    let cp = c as u32;
    LOWER_MAP.binary_search_by(|e| e.0.cmp(&cp)).ok().map(|i| &LOWER_MAP[i].1)
}

/// Python `c.lower()` for one character, appended to `out`.
pub fn push_lower(c: char, out: &mut String) {
    match lower_map(c) {
        None => out.push(c),
        Some(m) => {
            for &x in m.iter() {
                if x != 0 {
                    out.push(char::from_u32(x).unwrap());
                }
            }
        }
    }
}

/// Character-wise lowercase (no context-sensitive final-sigma rule).
pub fn lower_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        push_lower(c, &mut out);
    }
    out
}

/// Lowercase of a single character if it is a single character, else the character itself.
pub fn lower1(c: char) -> char {
    match lower_map(c) {
        None => c,
        Some(m) => {
            if m[1] == 0 {
                char::from_u32(m[0]).unwrap()
            } else {
                c
            }
        }
    }
}

pub fn is_ascii_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
}

pub fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

pub fn is_ws(c: char) -> bool {
    matches!(c as u32,
        0x09 | 0x0A | 0x0B | 0x0C | 0x0D | 0x20 | 0x85 | 0xA0 | 0x1680 | 0x2000..=0x200A
        | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000)
}

pub fn is_joiner(c: char) -> bool {
    matches!(c, '-' | '\u{2010}' | '\u{2011}' | '\u{2013}' | '\u{2212}' | '\'' | '\u{2019}' | '\u{02BC}')
}

pub fn is_sent_end(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | ';')
}

/// Matching form of a token: NFKD, drop nonspacing marks, lowercase, keep L*/N*.
///
/// No letter or number has a non-zero canonical combining class, so the
/// per-character decomposition gives the same result as NFKD of the string.
pub fn fold(s: &str) -> String {
    let mut out = String::new();
    let mut tmp = String::new();
    for c in s.chars() {
        if is_unassigned(c) {
            continue; // Python: unassigned stays as is and is not L/N
        }
        for d in std::iter::once(c).nfkd() {
            if gcat(d) == "Mn" {
                continue;
            }
            tmp.clear();
            push_lower(d, &mut tmp);
            for lc in tmp.chars() {
                if is_letter_or_number(lc) {
                    out.push(lc);
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
pub enum Form {
    Nfc,
    Nfd,
}

/// Unicode normalisation that leaves code points unassigned in the reference
/// Unicode version untouched (they are starters there), so a newer Unicode
/// version in the normalisation crate cannot change the result.
pub fn normalize(s: &str, form: Form) -> String {
    let mut out = String::with_capacity(s.len());
    let mut seg = String::new();
    let flush = |seg: &mut String, out: &mut String| {
        if !seg.is_empty() {
            match form {
                Form::Nfc => out.extend(seg.nfc()),
                Form::Nfd => out.extend(seg.nfd()),
            }
            seg.clear();
        }
    };
    for c in s.chars() {
        if is_unassigned(c) {
            flush(&mut seg, &mut out);
            out.push(c);
        } else {
            seg.push(c);
        }
    }
    flush(&mut seg, &mut out);
    out
}

pub fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pending = false;
    for c in s.chars() {
        if is_ws(c) {
            pending = true;
        } else {
            if pending && !out.is_empty() {
                out.push(' ');
            }
            pending = false;
            out.push(c);
        }
    }
    out
}

pub fn strip_ws(s: &str) -> &str {
    s.trim_matches(is_ws)
}

/// Code-point indexed text.
pub type Chars = Vec<char>;

pub fn chars(s: &str) -> Chars {
    s.chars().collect()
}

pub fn slice(c: &[char], a: usize, b: usize) -> String {
    c[a..b].iter().collect()
}
