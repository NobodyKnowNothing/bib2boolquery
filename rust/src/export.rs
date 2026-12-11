//! Query rendering, augmented BibTeX and the Zotero script.

use crate::bibtex::Entry;
use crate::latex::latex_to_text;
use crate::pyjson::dumps_compact;
use crate::text::{split_tags, TAG_FIELDS};
use crate::unicode::{is_word_char, is_ws, lower_str, slice, strip_ws};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

pub const DIALECTS: [&str; 4] = ["generic", "pubmed", "scopus", "wos"];

fn quote(term: &str) -> String {
    if term.chars().all(is_word_char) {
        return term.to_string();
    }
    format!("\"{}\"", term.replace('"', ""))
}

pub fn render_query(blocks: &[Vec<String>], dialect: &str) -> String {
    let mut groups = Vec::new();
    for terms in blocks {
        let mut q: Vec<String> = terms.iter().map(|t| quote(t)).collect();
        if dialect == "pubmed" {
            q = q.into_iter().map(|x| x + "[tiab]").collect();
        }
        let inner = q.join(" OR ");
        groups.push(match dialect {
            "scopus" => format!("TITLE-ABS-KEY({})", inner),
            "wos" => format!("TS=({})", inner),
            _ => format!("({})", inner),
        });
    }
    groups.join(" AND ")
}

fn single_group(raw: &[char]) -> bool {
    let mut depth: i64 = 0;
    let n = raw.len();
    let mut i = 0usize;
    while i < n {
        let c = raw[i];
        if c == '\\' {
            i += 2;
            continue;
        }
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 && i != n - 1 {
                return false;
            }
        }
        i += 1;
    }
    true
}

/// Original BibTeX with canonical tags merged into each entry's keywords field.
/// `entries`: (source index, entry); `tag_map`: entry id (index into `entries`) -> tags.
pub fn augment_bib(texts: &[Vec<char>], entries: &[(usize, Entry)], tag_map: &HashMap<usize, Vec<String>>) -> String {
    let mut outs = Vec::new();
    for (src, text) in texts.iter().enumerate() {
        let mut edits: Vec<(usize, usize, String)> = Vec::new();
        for (eid, (s, e)) in entries.iter().enumerate() {
            if *s != src {
                continue;
            }
            let tags = match tag_map.get(&eid) {
                None => continue,
                Some(t) if t.is_empty() => continue,
                Some(t) => t,
            };
            let mut existing: HashSet<String> = HashSet::new();
            let mut kw_field: Option<&str> = None;
            for fname in TAG_FIELDS {
                if let Some(v) = e.get(fname) {
                    for part in split_tags(&latex_to_text(v)) {
                        if !strip_ws(&part).is_empty() {
                            existing.insert(lower_str(strip_ws(&part)));
                        }
                    }
                    if kw_field.is_none() && (fname == "keywords" || fname == "keyword") {
                        kw_field = Some(fname);
                    }
                }
            }
            let new: Vec<&String> = tags.iter().filter(|t| !existing.contains(&lower_str(t))).collect();
            if new.is_empty() {
                continue;
            }
            let joined = new.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ");
            if let Some(kf) = kw_field {
                let (vs, ve) = e.spans[kf];
                let raw = &text[vs..ve];
                if raw.len() >= 2 && raw[0] == '{' && raw[raw.len() - 1] == '}' && single_group(raw) {
                    let inner = slice(raw, 1, raw.len() - 1);
                    let sep = if strip_ws(&inner).is_empty() { "" } else { ", " };
                    edits.push((vs, ve, format!("{{{}{}{}}}", inner, sep, joined)));
                } else {
                    let value = e.get(kf).unwrap();
                    let sep = if strip_ws(value).is_empty() { "" } else { ", " };
                    edits.push((vs, ve, format!("{{{}{}{}}}", value, sep, joined)));
                }
            } else {
                let mut p = e.close;
                while p > e.start && is_ws(text[p - 1]) {
                    p -= 1;
                }
                let field = format!("keywords = {{{}}}", joined);
                if text[p - 1] == ',' {
                    edits.push((p, p, format!("\n  {},", field)));
                } else {
                    edits.push((p, p, format!(",\n  {}", field)));
                }
            }
        }
        edits.sort();
        let mut buf = String::new();
        let mut last = 0usize;
        for (a, b, rep) in &edits {
            buf.push_str(&slice(text, last, *a));
            buf.push_str(rep);
            last = *b;
        }
        buf.push_str(&slice(text, last, text.len()));
        outs.push(buf);
    }
    outs.join("\n")
}

pub fn zotero_script(assignments: &[Value], query_sha256: &str, version: &str) -> String {
    let mut lines: Vec<String> = vec![
        format!("// bib2boolsearch {} - canonical tags for your seed papers.", version),
        format!("// Query fingerprint (SHA-256 of the generic query): {}", query_sha256),
        "// Zotero 7: Tools > Developer > Run JavaScript, tick 'Run as async function', paste, Run.".into(),
        "// Items are matched by DOI, then by exact title, in your personal library.".into(),
        "const ASSIGNMENTS = [".into(),
    ];
    for a in assignments {
        let tags = a["tags"].as_array().unwrap();
        if tags.is_empty() {
            continue;
        }
        let obj = json!({
            "key": a["key"],
            "doi": a["doi"],
            "title": a["title"],
            "tags": tags.iter().map(|t| t["tag"].clone()).collect::<Vec<Value>>(),
        });
        lines.push(format!("  {},", dumps_compact(&obj)));
    }
    for l in [
        "];",
        "const libraryID = Zotero.Libraries.userLibraryID;",
        "let tagged = 0;",
        "const missing = [];",
        "for (const a of ASSIGNMENTS) {",
        "  let ids = [];",
        "  if (a.doi) {",
        "    const s = new Zotero.Search();",
        "    s.libraryID = libraryID;",
        "    s.addCondition('DOI', 'is', a.doi);",
        "    ids = await s.search();",
        "  }",
        "  if (!ids.length && a.title) {",
        "    const s = new Zotero.Search();",
        "    s.libraryID = libraryID;",
        "    s.addCondition('title', 'is', a.title);",
        "    ids = await s.search();",
        "  }",
        "  if (!ids.length) { missing.push(a.key); continue; }",
        "  for (const id of ids) {",
        "    const item = await Zotero.Items.getAsync(id);",
        "    for (const t of a.tags) item.addTag(t);",
        "    await item.saveTx();",
        "    tagged++;",
        "  }",
        "}",
        "return `Tagged ${tagged} item(s); not found: ${missing.length ? missing.join(', ') : 'none'}`;",
        "",
    ] {
        lines.push(l.to_string());
    }
    lines.join("\n")
}
