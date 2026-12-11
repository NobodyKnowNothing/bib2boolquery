//! Analysis tokenizer, S-stemmer, display forms and documents.

use crate::latex::latex_to_text;
use crate::unicode::{fold, is_joiner, is_sent_end, is_upper_char, is_word_char, is_ws, lower_str, strip_ws};
use crate::bibtex::Entry;
use std::collections::HashMap;

pub const K_SENT: u8 = 0;
pub const K_SPACE: u8 = 1;
pub const K_JOIN: u8 = 2;
pub const K_BREAK: u8 = 3;

#[derive(Clone)]
pub struct Tok {
    pub norm: String,
    pub start: usize,
    pub end: usize,
    pub kind: u8,
}

fn gap_kind(gap: &[char]) -> u8 {
    if gap.iter().all(|&c| is_ws(c)) {
        return K_SPACE;
    }
    if gap.len() == 1 && is_joiner(gap[0]) {
        return K_JOIN;
    }
    let mut seen = false;
    for &c in gap {
        if is_sent_end(c) {
            seen = true;
        } else if seen && is_ws(c) {
            return K_SENT;
        }
    }
    K_BREAK
}

pub fn analyze(text: &[char]) -> Vec<Tok> {
    let mut toks = Vec::new();
    let n = text.len();
    let mut i = 0usize;
    let mut prev_end: Option<usize> = None;
    while i < n {
        if !is_word_char(text[i]) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n && is_word_char(text[j]) {
            j += 1;
        }
        let surface: String = text[i..j].iter().collect();
        let norm = fold(&surface);
        if !norm.is_empty() {
            let kind = match prev_end {
                None => K_SENT,
                Some(pe) => gap_kind(&text[pe..i]),
            };
            toks.push(Tok { norm, start: i, end: j, kind });
            prev_end = Some(j);
        }
        i = j;
    }
    toks
}

pub fn analyze_str(s: &str) -> Vec<Tok> {
    let c: Vec<char> = s.chars().collect();
    analyze(&c)
}

/// Harman's S-stemmer (only the first applicable rule).
pub fn s_stem(w: &str) -> String {
    let n = w.chars().count();
    if n > 4 && w.ends_with("ies") && !(w.ends_with("eies") || w.ends_with("aies")) {
        return format!("{}y", &w[..w.len() - 3]);
    }
    if n > 3 && w.ends_with("es") && !(w.ends_with("aes") || w.ends_with("ees") || w.ends_with("oes")) {
        return w[..w.len() - 1].to_string();
    }
    if n > 3 && w.ends_with('s') && !(w.ends_with("us") || w.ends_with("ss")) {
        return w[..w.len() - 1].to_string();
    }
    w.to_string()
}

pub fn case_token(surface: &[char]) -> String {
    for &c in surface.iter().skip(1) {
        if is_upper_char(c) {
            return surface.iter().collect();
        }
    }
    let s: String = surface.iter().collect();
    lower_str(&s)
}

/// Display string for tokens a..b-1: case rule per token, joiners kept, other gaps -> ' '.
pub fn display_of(text: &[char], toks: &[Tok], a: usize, b: usize) -> String {
    let mut out = String::new();
    for t in a..b {
        if t > a {
            if toks[t].kind == K_JOIN {
                out.extend(text[toks[t - 1].end..toks[t].start].iter());
            } else {
                out.push(' ');
            }
        }
        out.push_str(&case_token(&text[toks[t].start..toks[t].end]));
    }
    out
}

pub fn stem_key<S: AsRef<str>>(norms: &[S]) -> String {
    norms.iter().map(|t| s_stem(t.as_ref())).collect::<Vec<_>>().join(" ")
}

pub const TAG_FIELDS: [&str; 6] = ["keywords", "keyword", "mendeley-tags", "tags", "author_keywords", "author-keywords"];

pub struct Segment {
    pub text: Vec<char>,
    pub text_s: String,
    pub toks: Vec<Tok>,
    pub sent: Vec<i64>,
    pub field: &'static str,
}

const URL_PREFIXES: [&str; 3] = ["https://", "http://", "www."];

fn is_url_trail(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '\'' | '"')
}

/// Blank out URLs (same length, so offsets stay valid): "code at
/// https://github.com/x." must not yield the terms "github" or "com".
pub fn mask_urls(text: &[char]) -> Vec<char> {
    let n = text.len();
    let mut out = text.to_vec();
    let mut i = 0usize;
    while i < n {
        let boundary = i == 0 || !is_word_char(text[i - 1]);
        let is_url = boundary
            && URL_PREFIXES.iter().any(|p| {
                let l = p.chars().count();
                i + l <= n && lower_str(&text[i..i + l].iter().collect::<String>()) == *p
            });
        if is_url {
            let mut j = i;
            while j < n && !is_ws(text[j]) {
                j += 1;
            }
            while j > i && is_url_trail(text[j - 1]) {
                j -= 1;
            }
            for c in out.iter_mut().take(j).skip(i) {
                *c = ' ';
            }
            i = j.max(i + 1);
            continue;
        }
        i += 1;
    }
    out
}

impl Segment {
    pub fn new(text: &str, field: &'static str) -> Segment {
        let chars: Vec<char> = mask_urls(&text.chars().collect::<Vec<char>>());
        let text: String = chars.iter().collect();
        let text = text.as_str();
        let toks = analyze(&chars);
        let mut sent = Vec::with_capacity(toks.len());
        let mut s: i64 = -1;
        for t in &toks {
            if t.kind == K_SENT {
                s += 1;
            }
            sent.push(s);
        }
        Segment { text: chars, text_s: text.to_string(), toks, sent, field }
    }
}

/// Split a tag field value into tags (';' and ',' separate).
pub fn split_tags(raw: &str) -> Vec<String> {
    raw.replace(';', ",").split(',').map(|s| s.to_string()).collect()
}

pub struct Doc {
    pub idx: usize,
    pub entry_id: usize,
    pub key: String,
    pub title: String,
    pub abstract_: String,
    pub doi: String,
    pub tags: Vec<String>,
    pub segs: Vec<Segment>,
    pub index: HashMap<String, Vec<(usize, usize)>>,
}

impl Doc {
    pub fn new(idx: usize, entry: &Entry, entry_id: usize) -> Doc {
        let title = latex_to_text(entry.get("title").unwrap_or(""));
        let abstract_ = latex_to_text(entry.get("abstract").unwrap_or(""));
        let mut doi = strip_ws(&latex_to_text(entry.get("doi").unwrap_or(""))).to_string();
        let low = lower_str(&doi);
        for pre in ["https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"] {
            if low.starts_with(pre) {
                let k = pre.chars().count();
                doi = doi.chars().skip(k).collect();
                break;
            }
        }
        let doi = strip_ws(&doi).to_string();
        let mut tags = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for name in TAG_FIELDS {
            if let Some(v) = entry.get(name) {
                let raw = latex_to_text(v);
                for part in split_tags(&raw) {
                    let tag = strip_ws(&part);
                    if !tag.is_empty() && !seen.contains(&lower_str(tag)) {
                        seen.insert(lower_str(tag));
                        tags.push(tag.to_string());
                    }
                }
            }
        }
        let mut segs = vec![Segment::new(&title, "title"), Segment::new(&abstract_, "abstract")];
        for tag in &tags {
            segs.push(Segment::new(tag, "keywords"));
        }
        let mut index: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        for (si, seg) in segs.iter().enumerate() {
            for (ti, t) in seg.toks.iter().enumerate() {
                index.entry(t.norm.clone()).or_default().push((si, ti));
            }
        }
        Doc { idx, entry_id, key: entry.key.clone(), title, abstract_, doi, tags, segs, index }
    }

    /// All (segment, token) positions where the token sequence occurs.
    pub fn find<S: AsRef<str>>(&self, norms: &[S]) -> Vec<(usize, usize)> {
        let mut hits = Vec::new();
        let first = match self.index.get(norms[0].as_ref()) {
            None => return hits,
            Some(f) => f,
        };
        let l = norms.len();
        for &(si, ti) in first {
            let toks = &self.segs[si].toks;
            if ti + l <= toks.len() && (1..l).all(|o| toks[ti + o].norm == norms[o].as_ref()) {
                hits.push((si, ti));
            }
        }
        hits
    }

    pub fn context_text(&self) -> String {
        if !self.title.is_empty() && !self.abstract_.is_empty() {
            return format!("{}. {}", self.title, self.abstract_);
        }
        if !self.title.is_empty() {
            self.title.clone()
        } else {
            self.abstract_.clone()
        }
    }
}

/// Corpus inverted index: token -> [(doc, segment, position)] in corpus order.
pub fn build_index(docs: &[Doc]) -> HashMap<String, Vec<(usize, usize, usize)>> {
    let mut idx: HashMap<String, Vec<(usize, usize, usize)>> = HashMap::new();
    for d in docs {
        for (si, seg) in d.segs.iter().enumerate() {
            for (ti, t) in seg.toks.iter().enumerate() {
                idx.entry(t.norm.clone()).or_default().push((d.idx, si, ti));
            }
        }
    }
    idx
}

pub fn find_all(
    docs: &[Doc],
    idx: &HashMap<String, Vec<(usize, usize, usize)>>,
    norms: &[String],
) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    let l = norms.len();
    if let Some(list) = idx.get(&norms[0]) {
        for &(d, si, ti) in list {
            let toks = &docs[d].segs[si].toks;
            if ti + l <= toks.len() && (1..l).all(|o| toks[ti + o].norm == norms[o]) {
                out.push((d, si, ti));
            }
        }
    }
    out
}
