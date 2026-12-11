//! Candidate extraction, nested-fragment filtering, acronyms (Schwartz-Hearst)
//! and hyponym patterns (Hearst).

use crate::text::{analyze, analyze_str, display_of, stem_key, Doc, Tok, K_BREAK, K_JOIN, K_SENT};
use crate::unicode::{is_ascii_digits, is_letter, is_upper_char, is_word_char, is_ws, lower1, strip_ws};
use crate::wordlists::{ADVERB_SUFFIXES, COMPOUND_SUFFIXES, GENERIC, MODIFIERS, STOPWORDS};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub fn is_stop(w: &str) -> bool {
    STOPWORDS.binary_search(&w).is_ok()
}
pub fn is_generic(w: &str) -> bool {
    GENERIC.binary_search(&w).is_ok()
}
pub fn is_modifier(w: &str) -> bool {
    MODIFIERS.binary_search(&w).is_ok()
}
pub fn is_compound_suffix(w: &str) -> bool {
    COMPOUND_SUFFIXES.binary_search(&w).is_ok()
}

/// Group hyphen/apostrophe-joined tokens into atomic units (suffix modifiers split off).
fn units(toks: &[Tok]) -> Vec<(usize, usize)> {
    let mut u: Vec<(usize, usize)> = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        if t.kind == K_JOIN && !u.is_empty() && !is_compound_suffix(&t.norm) {
            u.last_mut().unwrap().1 = i + 1;
        } else {
            u.push((i, i + 1));
        }
    }
    u
}

struct UnitInfo {
    stop: bool,
    generic: bool,
    numeric: bool,
    chars: usize,
    of: bool,
    modifier: bool,
}

impl UnitInfo {
    fn new(norms: &[&str]) -> UnitInfo {
        let nstop = norms.iter().filter(|t| is_stop(t)).count();
        let single = norms.len() == 1;
        UnitInfo {
            stop: (single && (is_stop(norms[0]) || is_compound_suffix(norms[0]))) || nstop >= 2,
            modifier: single && is_modifier(norms[0]),
            generic: norms.iter().all(|t| is_stop(t) || is_generic(t) || is_modifier(t)),
            numeric: norms.iter().all(|t| is_ascii_digits(t)),
            chars: norms.iter().map(|t| t.chars().count()).sum(),
            of: norms.len() == 1 && norms[0] == "of",
        }
    }
}

fn valid_phrase(infos: &[UnitInfo], last_norm: &str, last_compound: bool) -> bool {
    let l = infos.len();
    let first = &infos[0];
    let last = &infos[l - 1];
    if first.stop || last.stop || first.numeric || last.numeric {
        return false;
    }
    if first.chars < 2 || last.chars < 2 || first.modifier {
        return false;
    }
    if !last_compound && last_norm.chars().count() >= 5 && last_norm.ends_with("ed") && !last_norm.ends_with("eed") {
        return false;
    }
    if l == 1 {
        if ADVERB_SUFFIXES.iter().any(|s| last_norm.ends_with(s)) {
            return false;
        }
        return !first.generic && first.chars >= 3;
    }
    let mut n_of = 0;
    for u in &infos[1..l - 1] {
        if u.of {
            n_of += 1;
        } else if u.stop {
            return false;
        }
    }
    if n_of > 1 || (n_of == 1 && (l < 3 || first.generic)) {
        return false;
    }
    if infos.iter().all(|u| u.generic) {
        return false;
    }
    true
}

pub type Norms = Vec<String>;

#[derive(Clone)]
pub struct Node {
    pub key: String,
    pub variants: BTreeMap<Norms, BTreeMap<String, usize>>,
    pub ext_docs: BTreeSet<usize>,
    pub tag_docs: BTreeSet<usize>,
    pub aliases: Vec<String>,
    pub alias_norms: BTreeSet<Norms>,
    pub ntok: usize,
}

impl Node {
    fn new(key: &str) -> Node {
        Node {
            key: key.to_string(),
            variants: BTreeMap::new(),
            ext_docs: BTreeSet::new(),
            tag_docs: BTreeSet::new(),
            aliases: Vec::new(),
            alias_norms: BTreeSet::new(),
            ntok: key.split(' ').count(),
        }
    }

    fn add(&mut self, norms: Norms, display: String) {
        *self.variants.entry(norms).or_default().entry(display).or_insert(0) += 1;
    }

    /// [(norms, display, count)] ordered by count desc, display asc.
    pub fn variant_list(&self) -> Vec<(Norms, String, usize)> {
        let mut out = Vec::new();
        for (norms, disp) in &self.variants {
            let total: usize = disp.values().sum();
            let mut items: Vec<(&String, &usize)> = disp.iter().collect();
            items.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            out.push((norms.clone(), items[0].0.clone(), total));
        }
        out.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)).then_with(|| a.0.cmp(&b.0)));
        out
    }

    pub fn display(&self) -> String {
        let vl = self.variant_list();
        for (norms, disp, _) in &vl {
            if !self.alias_norms.contains(norms) {
                return disp.clone();
            }
        }
        vl[0].1.clone()
    }

    pub fn is_tag(&self) -> bool {
        !self.tag_docs.is_empty()
    }
}

/// flag[i] is true iff another span strictly contains span i (a2 <= a, b2 >= b, longer).
pub fn nested_flags(spans: &[(usize, usize)]) -> Vec<bool> {
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by(|&i, &j| {
        spans[i].0.cmp(&spans[j].0).then_with(|| spans[j].1.cmp(&spans[i].1)).then_with(|| i.cmp(&j))
    });
    let mut flags = vec![false; spans.len()];
    let mut max_end_before: i64 = -1;
    let mut idx = 0usize;
    let k = order.len();
    while idx < k {
        let a = spans[order[idx]].0;
        let mut j = idx;
        let group_max = spans[order[idx]].1 as i64;
        while j < k && spans[order[j]].0 == a {
            let i = order[j];
            let b = spans[i].1 as i64;
            if max_end_before >= b || group_max > b {
                flags[i] = true;
            }
            j += 1;
        }
        if group_max > max_end_before {
            max_end_before = group_max;
        }
        idx = j;
    }
    flags
}

pub fn extract_candidates(docs: &[Doc], max_ngram: usize, min_df: usize) -> BTreeMap<String, Node> {
    let mut nodes: BTreeMap<String, Node> = BTreeMap::new();
    let mut seg_occ: Vec<(usize, Vec<(usize, usize, String)>)> = Vec::new();
    for d in docs {
        for si in 0..2 {
            let seg = &d.segs[si];
            let toks = &seg.toks;
            let us = units(toks);
            let infos: Vec<UnitInfo> = us
                .iter()
                .map(|&(a, b)| UnitInfo::new(&toks[a..b].iter().map(|t| t.norm.as_str()).collect::<Vec<_>>()))
                .collect();
            let mut occ = Vec::new();
            for u0 in 0..us.len() {
                let hi = (u0 + max_ngram).min(us.len());
                for ue in (u0 + 1)..=hi {
                    if ue - 1 > u0 {
                        let kind = toks[us[ue - 1].0].kind;
                        if kind == K_BREAK || kind == K_SENT {
                            break;
                        }
                    }
                    let ta = us[u0].0;
                    let tb = us[ue - 1].1;
                    if !valid_phrase(&infos[u0..ue], &toks[tb - 1].norm, us[ue - 1].1 - us[ue - 1].0 > 1) {
                        continue;
                    }
                    let norms: Norms = (ta..tb).map(|t| toks[t].norm.clone()).collect();
                    let key = stem_key(&norms);
                    let nd = nodes.entry(key.clone()).or_insert_with(|| Node::new(&key));
                    nd.add(norms, display_of(&seg.text, toks, ta, tb));
                    nd.ext_docs.insert(d.idx);
                    occ.push((ta, tb, key));
                }
            }
            seg_occ.push((d.idx, occ));
        }
        for ti in 2..d.segs.len() {
            let seg = &d.segs[ti];
            let toks = &seg.toks;
            if toks.is_empty() || toks.len() > 8 {
                continue;
            }
            if toks.iter().all(|t| is_stop(&t.norm) || is_generic(&t.norm)) {
                continue;
            }
            let norms: Norms = toks.iter().map(|t| t.norm.clone()).collect();
            let key = stem_key(&norms);
            let nd = nodes.entry(key.clone()).or_insert_with(|| Node::new(&key));
            nd.add(norms, display_of(&seg.text, toks, 0, toks.len()));
            nd.tag_docs.insert(d.idx);
        }
    }
    // nested-fragment filter (C-value style)
    let eligible: BTreeSet<String> =
        nodes.iter().filter(|(_, nd)| nd.ext_docs.len() >= min_df).map(|(k, _)| k.clone()).collect();
    let mut free_docs: HashMap<String, BTreeSet<usize>> = HashMap::new();
    for k in &eligible {
        free_docs.insert(k.clone(), BTreeSet::new());
    }
    for (doc_idx, occ) in &seg_occ {
        let occ_e: Vec<&(usize, usize, String)> = occ.iter().filter(|o| eligible.contains(&o.2)).collect();
        let spans: Vec<(usize, usize)> = occ_e.iter().map(|o| (o.0, o.1)).collect();
        let flags = nested_flags(&spans);
        for (o, nested) in occ_e.iter().zip(flags) {
            if !nested {
                free_docs.get_mut(&o.2).unwrap().insert(*doc_idx);
            }
        }
    }
    let mut keep = BTreeMap::new();
    for (k, nd) in nodes {
        if nd.is_tag() || (eligible.contains(&k) && free_docs[&k].len() >= min_df) {
            keep.insert(k, nd);
        }
    }
    keep
}

// ---------------------------------------------------------------------------
// Acronyms (Schwartz & Hearst, 2003)
// ---------------------------------------------------------------------------

fn valid_short_form(sf: &[char]) -> bool {
    if sf.len() < 2 || sf.len() > 10 {
        return false;
    }
    if sf.iter().any(|&c| is_ws(c)) {
        return false;
    }
    if !is_word_char(sf[0]) {
        return false;
    }
    let upper = sf.iter().filter(|&&c| is_upper_char(c)).count();
    let letters = sf.iter().filter(|&&c| is_letter(c)).count();
    upper >= 2 && letters >= 1
}

fn best_long_form(sf: &[char], lf: &[char]) -> Option<Vec<char>> {
    let mut s = sf.len() as i64 - 1;
    let mut l = lf.len() as i64 - 1;
    while s >= 0 {
        let c = lower1(sf[s as usize]);
        if !is_word_char(c) {
            s -= 1;
            continue;
        }
        while (l >= 0 && lower1(lf[l as usize]) != c) || (s == 0 && l > 0 && is_word_char(lf[(l - 1) as usize])) {
            l -= 1;
        }
        if l < 0 {
            return None;
        }
        l -= 1;
        s -= 1;
    }
    // lf.rfind(" ", 0, l + 1) + 1
    let end = (l + 1).max(0) as usize;
    let mut start = 0usize;
    for i in (0..end.min(lf.len())).rev() {
        if lf[i] == ' ' {
            start = i + 1;
            break;
        }
    }
    Some(lf[start..].to_vec())
}

fn find_char(t: &[char], c: char, from: usize) -> Option<usize> {
    (from..t.len()).find(|&i| t[i] == c)
}

/// {(sf_key, lf_key): number of docs defining it}
pub fn find_acronyms(docs: &[Doc]) -> BTreeMap<(String, String), usize> {
    let mut pairs: BTreeMap<(String, String), usize> = BTreeMap::new();
    for d in docs {
        let mut found: BTreeSet<(String, String)> = BTreeSet::new();
        for si in 0..2 {
            let seg = &d.segs[si];
            let text = &seg.text;
            let toks = &seg.toks;
            let mut p_opt = find_char(text, '(', 0);
            while let Some(p) = p_opt {
                let q = match find_char(text, ')', p + 1) {
                    None => break,
                    Some(q) => q,
                };
                let inner = &text[p + 1..q];
                let nxt = find_char(text, '(', p + 1);
                if !inner.contains(&'(') {
                    let inner_s: String = inner.iter().collect();
                    let first = inner_s.split(';').next().unwrap().split(',').next().unwrap().to_string();
                    let sf: Vec<char> = strip_ws(&first).chars().collect();
                    if valid_short_form(&sf) {
                        let sf_core: &[char] =
                            if sf.last() == Some(&'s') && sf.len() > 2 { &sf[..sf.len() - 1] } else { &sf[..] };
                        let last = toks.iter().rposition(|t| t.end <= p);
                        if let Some(last) = last {
                            let mut s0 = last;
                            while s0 > 0 && toks[s0].kind != K_SENT {
                                s0 -= 1;
                            }
                            let max_words = (sf_core.len() + 5).min(2 * sf_core.len()) as i64;
                            let first_t = (s0 as i64).max(last as i64 - max_words + 1) as usize;
                            let window = &text[toks[first_t].start..toks[last].end];
                            if let Some(lf) = best_long_form(sf_core, window) {
                                if !lf.is_empty() {
                                    let lf_toks = analyze(&lf);
                                    let sf_toks = analyze(&sf);
                                    if lf_toks.len() >= 2 && lf.len() > sf.len() && !sf_toks.is_empty() {
                                        let sf_key =
                                            stem_key(&sf_toks.iter().map(|t| t.norm.clone()).collect::<Vec<_>>());
                                        let lf_key =
                                            stem_key(&lf_toks.iter().map(|t| t.norm.clone()).collect::<Vec<_>>());
                                        if sf_key != lf_key {
                                            found.insert((sf_key, lf_key));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                p_opt = nxt;
            }
        }
        for pr in found {
            *pairs.entry(pr).or_insert(0) += 1;
        }
    }
    pairs
}

pub fn merge_acronyms(
    nodes: &mut BTreeMap<String, Node>,
    pairs: &BTreeMap<(String, String), usize>,
) -> Vec<(String, String)> {
    let mut parent: HashMap<String, String> = HashMap::new();
    fn find(parent: &HashMap<String, String>, k: &str) -> String {
        let mut k = k.to_string();
        while let Some(p) = parent.get(&k) {
            k = p.clone();
        }
        k
    }
    let mut items: Vec<(&(String, String), &usize)> = pairs.iter().collect();
    items.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0 .0.cmp(&b.0 .0)).then_with(|| a.0 .1.cmp(&b.0 .1)));
    let mut merged: Vec<(String, String)> = Vec::new();
    for ((sf, lf), _) in items {
        if !nodes.contains_key(sf) || !nodes.contains_key(lf) {
            continue;
        }
        if parent.contains_key(sf) {
            continue;
        }
        let rs = find(&parent, sf);
        let rl = find(&parent, lf);
        if rs == rl || rs != *sf {
            continue;
        }
        parent.insert(sf.clone(), rl.clone());
        merged.push((sf.clone(), rl));
    }
    for (sf, _) in &merged {
        let tk = find(&parent, sf);
        let src = nodes.remove(sf).unwrap();
        let src_display = src.display();
        let target = nodes.get_mut(&tk).unwrap();
        for (norms, disp) in &src.variants {
            if !target.variants.contains_key(norms) {
                target.alias_norms.insert(norms.clone());
            }
            let d = target.variants.entry(norms.clone()).or_default();
            for (k, v) in disp {
                *d.entry(k.clone()).or_insert(0) += v;
            }
        }
        target.ext_docs.extend(src.ext_docs.iter().copied());
        target.tag_docs.extend(src.tag_docs.iter().copied());
        target.aliases.push(src_display);
        target.aliases.extend(src.aliases.iter().cloned());
    }
    merged.iter().map(|(sf, _)| (sf.clone(), find(&parent, sf))).collect()
}

/// A hit: (doc, segment, token, length).
pub type Hit = (usize, usize, usize, usize);

/// Per node: (#free title/abstract hits, #title/abstract hits, docs with a free hit or tag).
pub fn free_hits(hits: &[&Vec<Hit>]) -> (Vec<usize>, Vec<usize>, Vec<BTreeSet<usize>>) {
    let mut spans: BTreeMap<(usize, usize), Vec<(usize, usize, usize)>> = BTreeMap::new();
    for (k, hs) in hits.iter().enumerate() {
        for &(d, si, ti, l) in hs.iter() {
            if si <= 1 {
                spans.entry((d, si)).or_default().push((ti, ti + l, k));
            }
        }
    }
    let m = hits.len();
    let mut free = vec![0usize; m];
    let mut tot = vec![0usize; m];
    let mut fdocs = vec![BTreeSet::new(); m];
    for ((d, _), lst) in &spans {
        let sp: Vec<(usize, usize)> = lst.iter().map(|x| (x.0, x.1)).collect();
        let flags = nested_flags(&sp);
        for (x, nested) in lst.iter().zip(flags) {
            tot[x.2] += 1;
            if !nested {
                free[x.2] += 1;
                fdocs[x.2].insert(*d);
            }
        }
    }
    for (k, hs) in hits.iter().enumerate() {
        for &(d, si, _, _) in hs.iter() {
            if si >= 2 {
                fdocs[k].insert(d);
            }
        }
    }
    (free, tot, fdocs)
}

const HEARST_AFTER: [&[&str]; 4] = [&["such", "as"], &["including"], &["e", "g"], &["eg"]];

fn hearst_skip(w: &str) -> bool {
    matches!(w, "and" | "or" | "as" | "well" | "other")
}

/// Hearst (1992) patterns over candidate hits. Sorted [(hypernym, hyponym, doc)] without duplicates.
pub fn find_hyponyms(docs: &[Doc], hits: &[Vec<Hit>]) -> Vec<(usize, usize, usize)> {
    let mut by_seg: BTreeMap<(usize, usize), Vec<(usize, usize, usize)>> = BTreeMap::new();
    for (i, hs) in hits.iter().enumerate() {
        for &(d, si, ti, l) in hs {
            if si <= 1 {
                by_seg.entry((d, si)).or_default().push((ti, ti + l, i));
            }
        }
    }
    let mut links: BTreeSet<(usize, usize, usize)> = BTreeSet::new();
    for (&(d, si), lst) in &by_seg {
        let seg = &docs[d].segs[si];
        let toks = &seg.toks;
        let mut start_at: BTreeMap<usize, (usize, usize, usize)> = BTreeMap::new();
        let mut end_at: BTreeMap<usize, (usize, usize, usize)> = BTreeMap::new();
        for &(a, b, i) in lst {
            let better = match start_at.get(&a) {
                None => true,
                Some(&(a0, b0, _)) => (b - a) > (b0 - a0),
            };
            if better {
                start_at.insert(a, (a, b, i));
            }
            let better = match end_at.get(&b) {
                None => true,
                Some(&(a0, b0, _)) => (b - a) > (b0 - a0),
            };
            if better {
                end_at.insert(b, (a, b, i));
            }
        }
        for (&b, &(_, _, x)) in &end_at {
            for pat in HEARST_AFTER.iter() {
                let l = pat.len();
                if b + l > toks.len() || (0..l).any(|o| toks[b + o].norm != pat[o]) {
                    continue;
                }
                if seg.sent[b + l - 1] != seg.sent[b - 1] {
                    continue;
                }
                let mut p = b + l;
                while p < toks.len() && seg.sent[p] == seg.sent[b - 1] {
                    if hearst_skip(&toks[p].norm) {
                        p += 1;
                        continue;
                    }
                    match start_at.get(&p) {
                        None => break,
                        Some(&(_, pb, y)) => {
                            if y != x {
                                links.insert((x, y, d));
                            }
                            p = pb;
                        }
                    }
                }
                break;
            }
        }
        // "Y1, Y2 and other X"
        for (&a, &(_, _, x)) in &start_at {
            if a >= 2
                && (toks[a - 2].norm == "and" || toks[a - 2].norm == "or")
                && toks[a - 1].norm == "other"
                && seg.sent[a - 2] == seg.sent[a]
            {
                let mut p = a - 2;
                while p > 0 && seg.sent[p - 1] == seg.sent[a] {
                    let (pa, _, y) = match end_at.get(&p) {
                        None => break,
                        Some(&e) => e,
                    };
                    if y != x {
                        links.insert((x, y, d));
                    }
                    p = pa;
                    while p > 0
                        && (toks[p - 1].norm == "and" || toks[p - 1].norm == "or")
                        && seg.sent[p - 1] == seg.sent[a]
                    {
                        p -= 1;
                    }
                }
            }
        }
    }
    links.into_iter().collect()
}

pub fn analyze_tokens(s: &str) -> Vec<Tok> {
    analyze_str(s)
}
