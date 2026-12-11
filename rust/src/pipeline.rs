//! The bib2boolsearch pipeline (mirror of `run_pipeline` in bib2boolsearch.py).

use crate::bibtex::{parse_bibtex, Entry};
use crate::export::{augment_bib, render_query, zotero_script, DIALECTS};
use crate::extract::{
    extract_candidates, find_acronyms, find_hyponyms, free_hits, is_stop, merge_acronyms, Hit, Norms,
};
use crate::hdbscan::hdbscan;
use crate::model::{dot, fsum, is_rare_word, log2_approx, quantize_unit, sha256_hex, term_prev, StaticModel, QSCALE, QSCALE2};
use crate::pyjson::dumps_indent;
use crate::text::{analyze_str, build_index, find_all, s_stem, Doc};
use crate::unicode::{is_upper_char, lower_str};
use serde_json::{json, Map, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub const VERSION: &str = "1.0.0";
const DIST_EPS: f64 = 0.001;

/// (name, default, kind) in report order; kind: 'i' int, 'f' float, 's' string.
pub const PARAM_SPECS: [(&str, &str, char); 22] = [
    ("min_df", "2", 'i'),
    ("max_ngram", "4", 'i'),
    ("max_candidates", "250", 'i'),
    ("fragment_ratio", "0.25", 'f'),
    ("context_weight", "0.2", 'f'),
    ("short_context_weight", "0.5", 'f'),
    ("max_contexts", "20", 'i'),
    ("cooc_window", "2", 'i'),
    ("gate_quantile", "0.9", 'f'),
    ("neighbors", "10", 'i'),
    ("rrf_k", "10", 'f'),
    ("min_cluster_size", "2", 'i'),
    ("min_samples", "2", 'i'),
    ("cluster_selection", "eom", 's'),
    ("anchor_threshold", "0.4", 'f'),
    ("attach_threshold", "0.5", 'f'),
    ("repair_threshold", "0.5", 'f'),
    ("max_blocks", "3", 'i'),
    ("min_block_coverage", "0.3", 'f'),
    ("target_recall", "0.8", 'f'),
    ("max_block_similarity", "0.6", 'f'),
    ("tag_prefix", "", 's'),
];

#[derive(Clone, Debug)]
pub enum PVal {
    I(i64),
    F(f64),
    S(String),
}

#[derive(Clone, Debug)]
pub struct Params {
    pub values: Vec<(String, PVal)>,
}

fn min_int(name: &str) -> i64 {
    match name {
        "min_cluster_size" => 2,
        "max_contexts" | "cooc_window" => 0,
        _ => 1,
    }
}

impl Default for Params {
    fn default() -> Self {
        let mut values = Vec::new();
        for (k, v, t) in PARAM_SPECS.iter() {
            let pv = match t {
                'i' => PVal::I(v.parse().unwrap()),
                'f' => PVal::F(v.parse().unwrap()),
                _ => PVal::S(v.to_string()),
            };
            values.push((k.to_string(), pv));
        }
        Params { values }
    }
}

impl Params {
    fn spec(key: &str) -> Option<char> {
        PARAM_SPECS.iter().find(|(k, _, _)| *k == key).map(|(_, _, t)| *t)
    }

    /// Set from a string (CLI `--param key=value`).
    pub fn set_str(&mut self, key: &str, value: &str) -> Result<(), String> {
        let key = key.trim().replace('-', "_");
        let t = Self::spec(&key).ok_or_else(|| format!("unknown parameter '{}'", key))?;
        let pv = match t {
            'i' => PVal::I(value.trim().parse::<i64>().map_err(|_| format!("{}: expected an integer", key))?),
            'f' => PVal::F(value.trim().parse::<f64>().map_err(|_| format!("{}: expected a number", key))?),
            _ => PVal::S(value.to_string()),
        };
        self.set(&key, pv)
    }

    /// Set from a JSON value (WebAssembly API).
    pub fn set_json(&mut self, key: &str, v: &Value) -> Result<(), String> {
        let t = Self::spec(key).ok_or_else(|| format!("unknown parameter '{}'", key))?;
        if let Value::String(s) = v {
            if t != 's' {
                return self.set_str(key, s);
            }
        }
        let pv = match t {
            'i' => PVal::I(
                v.as_i64()
                    .or_else(|| v.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64))
                    .ok_or_else(|| format!("{}: expected an integer", key))?,
            ),
            'f' => PVal::F(v.as_f64().ok_or_else(|| format!("{}: expected a number", key))?),
            _ => PVal::S(v.as_str().ok_or_else(|| format!("{}: expected a string", key))?.to_string()),
        };
        self.set(key, pv)
    }

    fn set(&mut self, key: &str, pv: PVal) -> Result<(), String> {
        for (k, v) in self.values.iter_mut() {
            if k == key {
                *v = pv;
                return Ok(());
            }
        }
        Err(format!("unknown parameter '{}'", key))
    }

    pub fn validate(&self) -> Result<(), String> {
        for (k, v) in &self.values {
            match v {
                PVal::I(i) => {
                    if *i < min_int(k) {
                        return Err(format!("{} must be >= {}", k, min_int(k)));
                    }
                }
                PVal::F(f) => {
                    if !f.is_finite() {
                        return Err(format!("{} must be finite", k));
                    }
                }
                PVal::S(_) => {}
            }
        }
        let gq = self.f("gate_quantile");
        if !(0.0..=1.0).contains(&gq) {
            return Err("gate_quantile must be in [0, 1]".into());
        }
        if self.f("rrf_k") <= 0.0 {
            return Err("rrf_k must be > 0".into());
        }
        let cs = self.s("cluster_selection");
        if cs != "eom" && cs != "leaf" {
            return Err("cluster_selection must be 'eom' or 'leaf'".into());
        }
        Ok(())
    }

    pub fn i(&self, key: &str) -> usize {
        for (k, v) in &self.values {
            if k == key {
                if let PVal::I(i) = v {
                    return (*i).max(0) as usize;
                }
            }
        }
        panic!("param {}", key)
    }
    pub fn f(&self, key: &str) -> f64 {
        for (k, v) in &self.values {
            if k == key {
                if let PVal::F(f) = v {
                    return *f;
                }
            }
        }
        panic!("param {}", key)
    }
    pub fn s(&self, key: &str) -> String {
        for (k, v) in &self.values {
            if k == key {
                if let PVal::S(s) = v {
                    return s.clone();
                }
            }
        }
        panic!("param {}", key)
    }

    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        for (k, v) in &self.values {
            m.insert(
                k.clone(),
                match v {
                    PVal::I(i) => json!(i),
                    PVal::F(f) => json!(f),
                    PVal::S(s) => json!(s),
                },
            );
        }
        Value::Object(m)
    }
}

pub struct Output {
    pub report: Value,
    pub report_json: String,
    pub bib: String,
    pub zotero_js: String,
}

/// Python `round(x, 6)` (correctly rounded, ties to even).
pub fn r6(x: f64) -> f64 {
    format!("{:.6}", x).parse::<f64>().unwrap()
}

fn fcmp(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap()
}

fn contains_seq(big: &[String], small: &[String]) -> bool {
    let (l, s) = (big.len(), small.len());
    if s >= l {
        return false;
    }
    (0..=l - s).any(|i| big[i..i + s] == *small)
}

fn center(vecs: Vec<Vec<i64>>, dim: usize) -> Vec<Vec<i64>> {
    let live: Vec<&Vec<i64>> = vecs.iter().filter(|v| v.iter().any(|&x| x != 0)).collect();
    if live.len() < 3 {
        return vecs;
    }
    let mut total = vec![0i64; dim];
    for v in &live {
        for k in 0..dim {
            total[k] += v[k];
        }
    }
    let cnt = live.len() as f64;
    let mean: Vec<f64> = total.iter().map(|&t| t as f64 / cnt).collect();
    vecs.into_iter()
        .map(|v| {
            if v.iter().any(|&x| x != 0) {
                let d: Vec<f64> = (0..dim).map(|k| v[k] as f64 - mean[k]).collect();
                quantize_unit(&d)
            } else {
                v
            }
        })
        .collect()
}

fn neighbor_lists(s: &[Vec<f64>], quantile: f64, k: usize) -> (Vec<Vec<usize>>, f64) {
    let n = s.len();
    let mut vals = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            vals.push(s[i][j]);
        }
    }
    vals.sort_by(|a, b| fcmp(*a, *b));
    let gate = if vals.is_empty() { 0.0 } else { vals[(quantile * (vals.len() - 1) as f64).floor() as usize] };
    let mut lists = Vec::with_capacity(n);
    for i in 0..n {
        let mut cand: Vec<(f64, usize)> =
            (0..n).filter(|&j| j != i && s[i][j] > 0.0 && s[i][j] >= gate).map(|j| (-s[i][j], j)).collect();
        cand.sort_by(|a, b| fcmp(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
        lists.push(cand.iter().take(k).map(|x| x.1).collect());
    }
    (lists, gate)
}

fn cosine_sparse(a: &BTreeMap<String, f64>, b: &BTreeMap<String, f64>, na: f64, nb: f64) -> f64 {
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    let (a, b) = if a.len() > b.len() { (b, a) } else { (a, b) };
    let prods: Vec<f64> = a.iter().filter_map(|(f, va)| b.get(f).map(|vb| va * vb)).collect();
    if prods.is_empty() {
        return 0.0;
    }
    fsum(&prods) / (na * nb)
}

fn upper_count(s: &str) -> usize {
    s.chars().filter(|&c| is_upper_char(c)).count()
}

struct Corpus {
    input_info: Vec<Value>,
    all_entries: Vec<(usize, Entry)>,
    docs: Vec<Doc>,
    skipped: Vec<Value>,
    duplicates: Vec<Value>,
    dup_of: HashMap<usize, usize>,
}

/// Parse every input, build the documents and drop entries without title and
/// abstract and duplicates (same DOI, else same title tokens).
fn build_corpus(inputs: &[(String, String)], texts: &[Vec<char>], warnings: &mut Vec<String>) -> Corpus {
    let mut input_info = Vec::new();
    let mut all_entries: Vec<(usize, Entry)> = Vec::new();
    for (src, (name, text)) in inputs.iter().enumerate() {
        let entries = parse_bibtex(&texts[src], warnings);
        input_info.push(json!({"name": name, "sha256": sha256_hex(text.as_bytes()), "entries": entries.len()}));
        for e in entries {
            all_entries.push((src, e));
        }
    }
    let mut docs: Vec<Doc> = Vec::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut duplicates = Vec::new();
    let mut skipped = Vec::new();
    let mut dup_of: HashMap<usize, usize> = HashMap::new();
    for (eid, (_, e)) in all_entries.iter().enumerate() {
        let d = Doc::new(docs.len(), e, eid);
        if d.title.is_empty() && d.abstract_.is_empty() {
            skipped.push(json!(e.key));
            continue;
        }
        let ident = if !d.doi.is_empty() {
            format!("doi:{}", lower_str(&d.doi))
        } else {
            format!("title:{}", d.segs[0].toks.iter().map(|t| t.norm.as_str()).collect::<Vec<_>>().join(" "))
        };
        if let Some(&o) = seen.get(&ident) {
            duplicates.push(json!({"key": e.key, "duplicate_of": docs[o].key}));
            dup_of.insert(eid, o);
            continue;
        }
        seen.insert(ident, docs.len());
        docs.push(d);
    }
    Corpus { input_info, all_entries, docs, skipped, duplicates, dup_of }
}

/// Verify a given list of OR-blocks (e.g. a query edited by hand) against the
/// seed papers, exactly like the pipeline verifies its own query.  A term
/// matches a paper when its analysed token sequence occurs in the title, the
/// abstract or a keyword.  Returns {"query", "query_sha256", "verification"}.
pub fn verify_terms(inputs: &[(String, String)], blocks: &[Vec<String>]) -> Value {
    let texts: Vec<Vec<char>> = inputs.iter().map(|(_, t)| t.chars().collect()).collect();
    let mut warnings = Vec::new();
    let corpus = build_corpus(inputs, &texts, &mut warnings);
    let docs = &corpus.docs;
    let blocks: Vec<Vec<String>> =
        blocks.iter().map(|b| b.iter().filter(|t| !analyze_str(t).is_empty()).cloned().collect()).collect();
    let blocks: Vec<Vec<String>> = blocks.into_iter().filter(|b| !b.is_empty()).collect();
    let norms: Vec<Vec<Norms>> = blocks
        .iter()
        .map(|b| b.iter().map(|t| analyze_str(t).into_iter().map(|x| x.norm).collect()).collect())
        .collect();
    let mut query = Map::new();
    for dl in DIALECTS {
        query.insert(dl.to_string(), json!(render_query(&blocks, dl)));
    }
    let query_sha = sha256_hex(render_query(&blocks, "generic").as_bytes());
    let mut ver_docs = Vec::new();
    let mut matched = 0usize;
    for d in docs {
        let mut evid = Vec::new();
        let mut ok = !blocks.is_empty();
        for (b, terms) in blocks.iter().enumerate() {
            let mut hit = json!({"block": b, "term": null, "field": null});
            let mut found = false;
            for (t, nm) in terms.iter().zip(norms[b].iter()) {
                let h = d.find(nm);
                if !h.is_empty() {
                    hit = json!({"block": b, "term": t, "field": d.segs[h[0].0].field});
                    found = true;
                    break;
                }
            }
            if !found {
                ok = false;
            }
            evid.push(hit);
        }
        if ok {
            matched += 1;
        }
        ver_docs.push(json!({"key": d.key, "title": d.title, "matched": ok, "blocks": evid}));
    }
    let big_n = docs.len();
    json!({
        "query": Value::Object(query),
        "query_sha256": query_sha,
        "verification": {
            "total": big_n,
            "matched": matched,
            "seed_recall": if big_n > 0 { r6(matched as f64 / big_n as f64) } else { 0.0 },
            "documents": ver_docs,
        },
    })
}

pub fn run_pipeline(inputs: &[(String, String)], models: &mut [StaticModel], p: &Params) -> Result<Output, String> {
    p.validate()?;
    let mut warnings: Vec<String> = Vec::new();

    // ---- 1. parse --------------------------------------------------------
    let texts: Vec<Vec<char>> = inputs.iter().map(|(_, t)| t.chars().collect()).collect();
    let Corpus { input_info, all_entries, docs, skipped, duplicates, dup_of } =
        build_corpus(inputs, &texts, &mut warnings);
    let big_n = docs.len();

    // ---- 2. candidates ----------------------------------------------------
    let min_df = if big_n >= 4 { p.i("min_df") } else { 1 };
    let mut nodes = extract_candidates(&docs, p.i("max_ngram"), min_df);
    let acr = find_acronyms(&docs);
    let merged = merge_acronyms(&mut nodes, &acr);
    let cindex = build_index(&docs);
    let mut node_hits: BTreeMap<String, Vec<Hit>> = BTreeMap::new();
    for (key, nd) in &nodes {
        let mut hits: Vec<Hit> = Vec::new();
        for norms in nd.variants.keys() {
            for (d_idx, si, ti) in find_all(&docs, &cindex, norms) {
                hits.push((d_idx, si, ti, norms.len()));
            }
        }
        hits.sort();
        node_hits.insert(key.clone(), hits);
    }
    {
        let keys: Vec<String> = nodes.keys().cloned().collect();
        let hl: Vec<&Vec<Hit>> = keys.iter().map(|k| &node_hits[k]).collect();
        let (free_cnt, tot_cnt, _) = free_hits(&hl);
        for (idx, k) in keys.iter().enumerate() {
            let nd = &nodes[k];
            if !nd.is_tag() && tot_cnt[idx] > 0 && (free_cnt[idx] as f64) < p.f("fragment_ratio") * tot_cnt[idx] as f64 {
                if !models.is_empty() && nd.variant_list()[0].0.iter().any(|t| is_rare_word(t, models)) {
                    continue;
                }
                nodes.remove(k);
            }
        }
    }
    let mut ranked: Vec<String> = nodes.keys().cloned().collect();
    let ndocs = |k: &String| node_hits[k].iter().map(|h| h.0).collect::<BTreeSet<_>>().len();
    ranked.sort_by(|a, b| {
        ndocs(b)
            .cmp(&ndocs(a))
            .then_with(|| (nodes[b].is_tag() as i32).cmp(&(nodes[a].is_tag() as i32)))
            .then_with(|| nodes[b].ntok.cmp(&nodes[a].ntok))
            .then_with(|| a.cmp(b))
    });
    ranked.truncate(p.i("max_candidates"));
    ranked.sort();
    let keys = ranked;
    let nodes: Vec<crate::extract::Node> = keys.iter().map(|k| nodes[k].clone()).collect();
    let hits: Vec<Vec<Hit>> = keys.iter().map(|k| node_hits[k].clone()).collect();
    let n = nodes.len();
    let vlists: Vec<Vec<(Norms, String, usize)>> = nodes.iter().map(|nd| nd.variant_list()).collect();
    let displays: Vec<String> = nodes.iter().map(|nd| nd.display()).collect();
    let node_docs: Vec<Vec<usize>> =
        hits.iter().map(|hs| hs.iter().map(|h| h.0).collect::<BTreeSet<_>>().into_iter().collect()).collect();
    let df: Vec<usize> = node_docs.iter().map(|x| x.len()).collect();
    let free_docs: Vec<BTreeSet<usize>> = {
        let hl: Vec<&Vec<Hit>> = hits.iter().collect();
        free_hits(&hl).2
    };
    let hyponyms = find_hyponyms(&docs, &hits);

    // ---- 3. contexts + embeddings -----------------------------------------
    let mut ctx_texts: Vec<Vec<String>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut ctx: BTreeSet<(usize, i64, i64)> = BTreeSet::new();
        let mut text_docs: HashSet<usize> = HashSet::new();
        for &(d_idx, si, ti, _) in &hits[i] {
            if si <= 1 {
                text_docs.insert(d_idx);
                ctx.insert((d_idx, si as i64, docs[d_idx].segs[si].sent[ti]));
            }
        }
        for &(d_idx, si, _, _) in &hits[i] {
            if si >= 2 && !text_docs.contains(&d_idx) {
                ctx.insert((d_idx, -1, -1));
            }
        }
        let mut out = Vec::new();
        for &(d_idx, si, sent) in ctx.iter().take(p.i("max_contexts")) {
            let d = &docs[d_idx];
            if si < 0 {
                out.push(d.context_text());
            } else {
                let seg = &d.segs[si as usize];
                let idxs: Vec<usize> = (0..seg.sent.len()).filter(|&t| seg.sent[t] == sent).collect();
                let a = seg.toks[idxs[0]].start;
                let b = seg.toks[*idxs.last().unwrap()].end;
                out.push(seg.text[a..b].iter().collect());
            }
        }
        ctx_texts.push(out);
    }
    let mut short = Vec::with_capacity(n);
    let mut specific = Vec::with_capacity(n);
    for i in 0..n {
        let has_text = hits[i].iter().any(|h| h.1 <= 1);
        let tiny = nodes[i].ntok == 1 || displays[i].chars().count() <= 5;
        let acronym = upper_count(&displays[i]) >= 2;
        short.push(!has_text || (tiny && (nodes[i].is_tag() || acronym)));
        let rare = !models.is_empty() && vlists[i][0].0.iter().any(|t| is_rare_word(t, models));
        specific.push(nodes[i].ntok > 1 || nodes[i].is_tag() || acronym || rare);
    }

    let mut vectors: Vec<Vec<Vec<i64>>> = Vec::new();
    for m in models.iter_mut() {
        let dim = m.dim;
        let mut terms = Vec::with_capacity(n);
        let mut ctxs = Vec::with_capacity(n);
        for i in 0..n {
            let mut names: BTreeSet<String> = vlists[i].iter().map(|v| v.1.clone()).collect();
            for a in &nodes[i].aliases {
                names.insert(a.clone());
            }
            let mut tv = vec![0i64; dim];
            for disp in &names {
                let e = m.embed(disp);
                for k in 0..dim {
                    tv[k] += e[k];
                }
            }
            terms.push(quantize_unit(&tv.iter().map(|&x| x as f64).collect::<Vec<_>>()));
            let mut cv = vec![0i64; dim];
            for t in &ctx_texts[i] {
                let e = m.embed(t);
                for k in 0..dim {
                    cv[k] += e[k];
                }
            }
            ctxs.push(quantize_unit(&cv.iter().map(|&x| x as f64).collect::<Vec<_>>()));
        }
        let terms = center(terms, dim);
        let ctxs = center(ctxs, dim);
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let w = if short[i] { p.f("short_context_weight") } else { p.f("context_weight") };
            if !ctxs[i].iter().any(|&x| x != 0) || w == 0.0 {
                rows.push(terms[i].clone());
                continue;
            }
            let mix: Vec<f64> = (0..dim)
                .map(|k| {
                    let a = terms[i][k] as f64 / QSCALE;
                    let b = ctxs[i][k] as f64 / QSCALE;
                    (1.0 - w) * a + w * b
                })
                .collect();
            rows.push(quantize_unit(&mix));
        }
        vectors.push(rows);
        m.clear_cache();
    }

    // ---- 4. signals + RRF ---------------------------------------------------
    let mut signal_names: Vec<String> = models.iter().map(|m| m.name.clone()).collect();
    signal_names.push("cooc".into());
    let mut sims: Vec<Vec<Vec<f64>>> = Vec::new();
    for q in &vectors {
        let mut s = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in i..n {
                let v = dot(&q[i], &q[j]) as f64 / QSCALE2;
                s[i][j] = v;
                s[j][i] = v;
            }
        }
        sims.push(s);
    }
    let w = p.i("cooc_window");
    let mut feats: Vec<BTreeMap<String, usize>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut f: BTreeMap<String, usize> = BTreeMap::new();
        for &(d_idx, si, ti, l) in &hits[i] {
            if si > 1 {
                continue;
            }
            let seg = &docs[d_idx].segs[si];
            let sent = seg.sent[ti];
            for o in 1..=w {
                if o > ti {
                    break;
                }
                let pp = ti - o;
                if seg.sent[pp] != sent {
                    break;
                }
                let t = &seg.toks[pp].norm;
                if !is_stop(t) {
                    *f.entry(format!("L:{}", s_stem(t))).or_insert(0) += 1;
                }
            }
            for o in 0..w {
                let pp = ti + l + o;
                if pp >= seg.toks.len() || seg.sent[pp] != sent {
                    break;
                }
                let t = &seg.toks[pp].norm;
                if !is_stop(t) {
                    *f.entry(format!("R:{}", s_stem(t))).or_insert(0) += 1;
                }
            }
        }
        feats.push(f);
    }
    let mut fcount: HashMap<String, usize> = HashMap::new();
    for f in &feats {
        for k in f.keys() {
            *fcount.entry(k.clone()).or_insert(0) += 1;
        }
    }
    let wfeats: Vec<BTreeMap<String, f64>> = feats
        .iter()
        .map(|f| f.iter().map(|(k, &c)| (k.clone(), c as f64 / (fcount[k] as f64).sqrt())).collect())
        .collect();
    let norms_c: Vec<f64> =
        wfeats.iter().map(|f| fsum(&f.values().map(|v| v * v).collect::<Vec<_>>()).sqrt()).collect();
    let mut s_c = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in i + 1..n {
            let s = cosine_sparse(&wfeats[i], &wfeats[j], norms_c[i], norms_c[j]);
            s_c[i][j] = s;
            s_c[j][i] = s;
        }
    }
    sims.push(s_c);

    let k_nb = p.i("neighbors");
    let k_rrf = p.f("rrf_k");
    let mut lists_all = Vec::new();
    let mut gates = Vec::new();
    for s in &sims {
        let (lists, gate) = neighbor_lists(s, p.f("gate_quantile"), k_nb);
        lists_all.push(lists);
        gates.push(gate);
    }
    let mut r = vec![vec![0.0f64; n]; n];
    for lists in &lists_all {
        for i in 0..n {
            for (rk, &j) in lists[i].iter().enumerate() {
                r[i][j] += 1.0 / (k_rrf + (rk + 1) as f64);
            }
        }
    }
    let mut rmax = 0.0f64;
    for _ in &sims {
        rmax += 1.0 / (k_rrf + 1.0);
    }
    let denom = 2.0 * rmax;
    let mut f_ = vec![vec![0.0f64; n]; n];
    let mut dmat = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                f_[i][j] = (r[i][j] + r[j][i]) / denom;
                dmat[i][j] = (1.0 - f_[i][j]) + DIST_EPS;
            }
        }
    }
    let ff = &f_;

    // ---- 5. HDBSCAN -------------------------------------------------------
    let (labels, cinfo) =
        hdbscan(&dmat, p.i("min_cluster_size"), p.i("min_samples"), p.s("cluster_selection") == "leaf");
    let ncl = cinfo.len();
    let core_members: Vec<Vec<usize>> =
        (0..ncl).map(|c| (0..n).filter(|&i| labels[i] == c as i64).collect()).collect();
    let mut members = core_members.clone();
    let mut attached: BTreeMap<usize, usize> = BTreeMap::new();
    for t in 0..n {
        if labels[t] != -1 || ncl == 0 {
            continue;
        }
        let mut best_c: i64 = -1;
        let mut best_v = 0.0f64;
        for c in 0..ncl {
            let v = core_members[c].iter().map(|&i| ff[t][i]).fold(f64::NEG_INFINITY, f64::max);
            if v > best_v {
                best_c = c as i64;
                best_v = v;
            }
        }
        if best_c >= 0 && best_v >= p.f("attach_threshold") {
            attached.insert(t, best_c as usize);
            members[best_c as usize].push(t);
        }
    }
    for m in members.iter_mut() {
        m.sort();
    }
    let mut anchors = Vec::with_capacity(ncl);
    let mut gated: Vec<Vec<usize>> = Vec::with_capacity(ncl);
    for c in 0..ncl {
        let mut ms = members[c].clone();
        ms.sort_by(|&a, &b| {
            free_docs[b].len().cmp(&free_docs[a].len()).then_with(|| df[b].cmp(&df[a])).then_with(|| a.cmp(&b))
        });
        let a = ms[0];
        anchors.push(a);
        gated.push(members[c].iter().copied().filter(|&i| i == a || ff[i][a] >= p.f("anchor_threshold")).collect());
    }
    let mut group_of = vec![-1i64; n];
    for c in 0..ncl {
        for &i in &gated[c] {
            group_of[i] = c as i64;
        }
    }
    #[derive(Clone)]
    struct BitSet {
        words: Vec<u64>,
    }
    impl BitSet {
        fn from_docs(docs_set: &BTreeSet<usize>, big_n: usize) -> Self {
            let mut words = vec![0u64; (big_n + 63) / 64];
            for &d in docs_set {
                words[d >> 6] |= 1u64 << (d & 63);
            }
            BitSet { words }
        }
        fn and(&self, other: &Self) -> Self {
            BitSet {
                words: self.words.iter().zip(other.words.iter()).map(|(a, b)| a & b).collect(),
            }
        }
        fn count(&self) -> usize {
            self.words.iter().map(|w| w.count_ones() as usize).sum()
        }
    }

    // hyponyms attested in >= min_df seeds
    let mut link_docs: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for &(x, y, d) in &hyponyms {
        link_docs.entry((x, y)).or_default().push(d);
    }
    let collect_hypos =
        |hyper_set: &BTreeSet<usize>, own_c: usize, own_gated: &[usize]| -> BTreeMap<usize, (usize, usize, usize)> {
            let mut out: BTreeMap<usize, (usize, usize, usize)> = BTreeMap::new();
            let own_set: BTreeSet<usize> = own_gated.iter().copied().collect();
            for (&(x, y), ds) in &link_docs {
                let ds: Vec<usize> = ds.iter().copied().collect::<BTreeSet<_>>().into_iter().collect();
                if ds.len() < min_df || !hyper_set.contains(&x) {
                    continue;
                }
                let cy = group_of[y];
                if cy == own_c as i64 {
                    continue;
                }
                let ts: Vec<usize> = if cy >= 0 { gated[cy as usize].clone() } else { vec![y] };
                for t in ts {
                    if !out.contains_key(&t) && !own_set.contains(&t) && group_of[t] != own_c as i64 {
                        out.insert(t, (x, y, ds[0]));
                    }
                }
            }
            out
        };

    let node_p: Vec<f64> = (0..n).map(|i| term_prev(&vlists[i][0].0, &displays[i], models)).collect();
    let node_norms: Vec<Vec<Norms>> = (0..n).map(|i| vlists[i].iter().map(|v| v.0.clone()).collect()).collect();

    let minimal_terms = |node_list: &[usize]| -> Vec<Norms> {
        let vs: BTreeSet<Norms> = node_list.iter().flat_map(|&i| vlists[i].iter().map(|v| v.0.clone())).collect();
        let vs: Vec<Norms> = vs.into_iter().collect();
        vs.iter().filter(|x| !vs.iter().any(|y| contains_seq(x, y))).cloned().collect()
    };
    let block_prev = |node_list: &[usize]| -> f64 {
        let min_vs = minimal_terms(node_list);
        let mut norm_disp: HashMap<&Norms, &str> = HashMap::new();
        for &i in node_list {
            for (nm, dp, _) in &vlists[i] {
                norm_disp.entry(nm).or_insert(dp.as_str());
            }
        }
        let vals: Vec<f64> = min_vs.iter().map(|nm| term_prev(nm, norm_disp[nm], models)).collect();
        let s = fsum(&vals);
        if s > 1.0 {
            1.0
        } else {
            s
        }
    };

    // seed-repair expansion of a candidate block, guarding against plain common
    // words diluting a specific core or subsuming a longer base phrase
    let repair_t = p.f("repair_threshold");
    let expand_block = |base_nl: &[usize], a_c: usize, gated_c: &[usize]| -> (Vec<usize>, Vec<usize>) {
        let mut inb: BTreeSet<usize> = base_nl.iter().copied().collect();
        let mut covered: HashSet<usize> = HashSet::new();
        for &i in base_nl {
            covered.extend(node_docs[i].iter().copied());
        }
        let base_norms: Vec<&Norms> = base_nl.iter().flat_map(|&i| vlists[i].iter().map(|v| &v.0)).collect();
        let base_p = block_prev(base_nl);
        let mut maxf = vec![0.0f64; n];
        for t in 0..n {
            for &i in gated_c {
                if ff[t][i] > maxf[t] {
                    maxf[t] = ff[t][i];
                }
            }
        }
        let mut added = Vec::new();
        while covered.len() < big_n {
            let mut best: Option<usize> = None;
            let mut best_key: Option<(usize, f64, usize, i64)> = None;
            for t in 0..n {
                if inb.contains(&t) || maxf[t] < repair_t {
                    continue;
                }
                if !specific[t] && ff[t][a_c] < repair_t {
                    continue;
                }
                if !specific[t] || ff[t][a_c] == 0.0 {
                    if base_norms.iter().any(|bn| node_norms[t].iter().any(|tn| contains_seq(bn, tn))) {
                        continue;
                    }
                }
                if !specific[t] && node_p[t] > (1.5 * base_p).max(0.03) {
                    continue;
                }
                let gain = node_docs[t].iter().filter(|d| !covered.contains(d)).count();
                if gain == 0 {
                    continue;
                }
                let key = (gain, maxf[t], df[t], -(t as i64));
                let better = match &best_key {
                    None => true,
                    Some(bk) => {
                        key.0
                            .cmp(&bk.0)
                            .then_with(|| fcmp(key.1, bk.1))
                            .then_with(|| key.2.cmp(&bk.2))
                            .then_with(|| key.3.cmp(&bk.3))
                            == Ordering::Greater
                    }
                };
                if better {
                    best = Some(t);
                    best_key = Some(key);
                }
            }
            match best {
                None => break,
                Some(b) => {
                    inb.insert(b);
                    added.push(b);
                    covered.extend(node_docs[b].iter().copied());
                }
            }
        }
        (inb.into_iter().collect(), added)
    };

    let cover = |list: &[usize]| -> BTreeSet<usize> {
        let mut s = BTreeSet::new();
        for &i in list {
            s.extend(node_docs[i].iter().copied());
        }
        s
    };
    let cover_free = |list: &[usize]| -> BTreeSet<usize> {
        let mut s = BTreeSet::new();
        for &i in list {
            s.extend(free_docs[i].iter().copied());
        }
        s
    };

    struct CandBlock {
        parent: usize,
        nodes: Vec<usize>,
        node_set: HashSet<usize>,
        repaired: HashSet<usize>,
        hypo_add: BTreeMap<usize, (usize, usize, usize)>,
        gated: Vec<usize>,
        cov_cnt: usize,
        free_cnt: usize,
        cov_mask: BitSet,
        free_mask: BitSet,
        min_terms: Vec<Norms>,
        prev: f64,
    }

    let nf = big_n as f64;
    let mbc = p.f("min_block_coverage");
    let mut full_cov: Vec<usize> = Vec::with_capacity(ncl);
    let mut cands: Vec<CandBlock> = Vec::new();
    for c in 0..ncl {
        let gated_set: BTreeSet<usize> = gated[c].iter().copied().collect();
        let hypo_full = collect_hypos(&gated_set, c, &gated[c]);
        let mut base_full_set: BTreeSet<usize> = gated[c].iter().copied().collect();
        base_full_set.extend(hypo_full.keys().copied());
        let base_full: Vec<usize> = base_full_set.into_iter().collect();
        let (nodes_full, added_full) = expand_block(&base_full, anchors[c], &gated[c]);
        let cov_full = cover(&nodes_full);
        full_cov.push(cov_full.len());
        let min_full = minimal_terms(&nodes_full);
        if big_n > 0 && (cov_full.len() as f64 / nf) >= mbc {
            let cf_full = cover_free(&nodes_full);
            let prev = block_prev(&nodes_full);
            cands.push(CandBlock {
                parent: c,
                node_set: nodes_full.iter().copied().collect(),
                nodes: nodes_full,
                repaired: added_full.into_iter().collect(),
                hypo_add: hypo_full,
                gated: gated[c].clone(),
                cov_cnt: cov_full.len(),
                free_cnt: cf_full.len(),
                cov_mask: BitSet::from_docs(&cov_full, big_n),
                free_mask: BitSet::from_docs(&cf_full, big_n),
                min_terms: min_full.clone(),
                prev,
            });
        }

        // if the cluster mixes very common single words with narrower terms, also
        // evaluate a specific sub-block without the broad single words
        let broad: HashSet<usize> = gated[c]
            .iter()
            .copied()
            .filter(|&i| !specific[i] && vlists[i][0].0.len() == 1 && node_p[i] > 0.05)
            .collect();
        let narrow: Vec<usize> = gated[c].iter().copied().filter(|i| !broad.contains(i)).collect();
        if !broad.is_empty() && !narrow.is_empty() {
            let mut ns = narrow.clone();
            ns.sort_by(|&a, &b| {
                free_docs[b].len().cmp(&free_docs[a].len()).then_with(|| df[b].cmp(&df[a])).then_with(|| a.cmp(&b))
            });
            let a_sub = ns[0];
            let gated_sub: Vec<usize> = narrow
                .iter()
                .copied()
                .filter(|&i| i == a_sub || ff[i][a_sub] >= p.f("anchor_threshold"))
                .collect();
            let gated_sub_set: BTreeSet<usize> = gated_sub.iter().copied().collect();
            let hypo_sub = collect_hypos(&gated_sub_set, c, &gated[c]);
            let mut base_sub_set: BTreeSet<usize> = gated_sub.iter().copied().collect();
            base_sub_set.extend(hypo_sub.keys().copied());
            let base_sub: Vec<usize> = base_sub_set.into_iter().collect();
            let (nodes_sub, added_sub) = expand_block(&base_sub, a_sub, &gated_sub);
            let cov_sub = cover(&nodes_sub);
            let min_sub = minimal_terms(&nodes_sub);
            if big_n > 0 && (cov_sub.len() as f64 / nf) >= mbc && min_sub != min_full {
                let cf_sub = cover_free(&nodes_sub);
                let prev = block_prev(&nodes_sub);
                cands.push(CandBlock {
                    parent: c,
                    node_set: nodes_sub.iter().copied().collect(),
                    nodes: nodes_sub,
                    repaired: added_sub.into_iter().collect(),
                    hypo_add: hypo_sub,
                    gated: gated_sub,
                    cov_cnt: cov_sub.len(),
                    free_cnt: cf_sub.len(),
                    cov_mask: BitSet::from_docs(&cov_sub, big_n),
                    free_mask: BitSet::from_docs(&cf_sub, big_n),
                    min_terms: min_sub,
                    prev,
                });
            }
        }
    }

    let cents: Vec<Vec<Vec<i64>>> = (0..ncl)
        .map(|c| {
            vectors
                .iter()
                .map(|vm| {
                    let dim = vm.first().map(|v| v.len()).unwrap_or(0);
                    let mut acc = vec![0i64; dim];
                    for &i in &core_members[c] {
                        for k in 0..dim {
                            acc[k] += vm[i][k];
                        }
                    }
                    quantize_unit(&acc.iter().map(|&x| x as f64).collect::<Vec<_>>())
                })
                .collect()
        })
        .collect();
    let nmod = models.len();
    let cluster_sim = |a: usize, b: usize| -> f64 {
        if nmod == 0 {
            return 0.0;
        }
        let mut s = 0.0f64;
        for mi in 0..nmod {
            s += dot(&cents[a][mi], &cents[b][mi]) as f64 / QSCALE2;
        }
        s / nmod as f64
    };
    let lexically_nested_cands = |ca: &CandBlock, cb: &CandBlock| -> bool {
        for x in &ca.min_terms {
            for y in &cb.min_terms {
                if x == y || contains_seq(x, y) || contains_seq(y, x) {
                    return true;
                }
            }
        }
        false
    };

    // ---- 6. block selection -------------------------------------------------
    let all_docs: BTreeSet<usize> = (0..big_n).collect();
    let mut selected: Vec<usize> = Vec::new();
    if big_n > 0 && !cands.is_empty() {
        let tr = p.f("target_recall");
        let min_joint_recall = tr.min(mbc.max(0.6 * tr));
        let t2_score = |cc: usize, prod_p: f64| -> f64 {
            let r_cov = cc as f64 / nf;
            let sp = log2_approx(1.0 / if prod_p > 1e-12 { prod_p } else { 1e-12 });
            (r_cov * r_cov) * (sp / (sp + 8.0))
        };
        let mut single_t2: Vec<(f64, usize, usize)> = cands
            .iter()
            .enumerate()
            .map(|(idx, cd)| (t2_score(cd.cov_cnt, cd.prev), cd.free_cnt, idx))
            .collect();
        single_t2.sort_by(|a, b| fcmp(b.0, a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));
        let mut by_free: Vec<usize> = (0..cands.len()).collect();
        by_free.sort_by(|&a, &b| {
            cands[b].free_cnt.cmp(&cands[a].free_cnt).then_with(|| cands[b].cov_cnt.cmp(&cands[a].cov_cnt)).then_with(|| a.cmp(&b))
        });
        let mut by_cov: Vec<usize> = (0..cands.len()).collect();
        by_cov.sort_by(|&a, &b| {
            cands[b].cov_cnt.cmp(&cands[a].cov_cnt).then_with(|| cands[b].free_cnt.cmp(&cands[a].free_cnt)).then_with(|| a.cmp(&b))
        });
        let mut pool_set: BTreeSet<usize> = BTreeSet::new();
        for &(_, _, idx) in single_t2.iter().take(30) {
            pool_set.insert(idx);
        }
        for &idx in by_free.iter().take(15) {
            pool_set.insert(idx);
        }
        for &idx in by_cov.iter().take(15) {
            pool_set.insert(idx);
        }
        let pool_ids: Vec<usize> = pool_set.into_iter().collect();
        let pool: Vec<&CandBlock> = pool_ids.iter().map(|&idx| &cands[idx]).collect();
        let m = pool.len();

        let mut compat = vec![vec![false; m]; m];
        let max_sim = p.f("max_block_similarity");
        for i in 0..m {
            let ci = pool[i];
            for j in (i + 1)..m {
                let cj = pool[j];
                if ci.parent == cj.parent {
                    continue;
                }
                if ci.node_set.iter().any(|x| cj.node_set.contains(x)) {
                    continue;
                }
                if cluster_sim(ci.parent, cj.parent) > max_sim {
                    continue;
                }
                if !lexically_nested_cands(ci, cj) {
                    compat[i][j] = true;
                    compat[j][i] = true;
                }
            }
        }
        let single_map: Vec<f64> = pool.iter().map(|cd| t2_score(cd.cov_cnt, cd.prev)).collect();

        #[derive(Clone)]
        struct SelKey {
            sc: f64,
            neg_pp: f64,
            cc: usize,
            tie: Vec<i64>,
        }
        fn cmp_key(a: &SelKey, b: &SelKey) -> Ordering {
            fcmp(a.sc, b.sc)
                .then_with(|| fcmp(a.neg_pp, b.neg_pp))
                .then_with(|| a.cc.cmp(&b.cc))
                .then_with(|| a.tie.cmp(&b.tie))
        }
        struct BestPick {
            idxs: Vec<usize>,
            key: SelKey,
        }
        struct SearchCtx<'a> {
            pool: &'a [&'a CandBlock],
            compat: &'a [Vec<bool>],
            m: usize,
            max_b: usize,
            nf: f64,
            tr: f64,
            min_joint_recall: f64,
            best_t1: Option<BestPick>,
            best_t2: Option<BestPick>,
            best_fb: Option<BestPick>,
        }
        fn consider(ctx: &mut SearchCtx, idxs: &[usize], cc: usize, fc: usize, pp: f64) {
            let r_cov = cc as f64 / ctx.nf;
            let r_free = fc as f64 / ctx.nf;
            let sp = log2_approx(1.0 / if pp > 1e-12 { pp } else { 1e-12 });
            let tie: Vec<i64> = idxs.iter().map(|&x| -(x as i64)).collect();
            if r_cov >= ctx.tr && sp >= 4.0 {
                let k1 = SelKey { sc: (0.5 + 0.5 * r_free) * sp, neg_pp: -pp, cc, tie: tie.clone() };
                if ctx.best_t1.as_ref().map_or(true, |b| cmp_key(&k1, &b.key) == Ordering::Greater) {
                    ctx.best_t1 = Some(BestPick { idxs: idxs.to_vec(), key: k1 });
                }
            }
            let sc2 = (r_cov * r_cov) * (sp / (sp + 8.0));
            let k2 = SelKey { sc: sc2, neg_pp: -pp, cc, tie };
            if r_cov >= ctx.min_joint_recall {
                if ctx.best_t2.as_ref().map_or(true, |b| cmp_key(&k2, &b.key) == Ordering::Greater) {
                    ctx.best_t2 = Some(BestPick { idxs: idxs.to_vec(), key: k2.clone() });
                }
            }
            if idxs.len() == 1 {
                if ctx.best_fb.as_ref().map_or(true, |b| cmp_key(&k2, &b.key) == Ordering::Greater) {
                    ctx.best_fb = Some(BestPick { idxs: idxs.to_vec(), key: k2 });
                }
            }
        }
        fn search(ctx: &mut SearchCtx, start_idx: usize, chosen: &mut Vec<usize>, cm: Option<&BitSet>, fm: Option<&BitSet>, pp: f64) {
            for idx in start_idx..ctx.m {
                if chosen.iter().any(|&prev| !ctx.compat[prev][idx]) {
                    continue;
                }
                let cd = ctx.pool[idx];
                let cm_new = match cm {
                    None => cd.cov_mask.clone(),
                    Some(prev_cm) => prev_cm.and(&cd.cov_mask),
                };
                let cc_new = cm_new.count();
                let r_new = cc_new as f64 / ctx.nf;
                if !chosen.is_empty() && r_new < ctx.min_joint_recall && r_new < ctx.tr {
                    continue;
                }
                let fm_new = match fm {
                    None => cd.free_mask.clone(),
                    Some(prev_fm) => prev_fm.and(&cd.free_mask),
                };
                let fc_new = fm_new.count();
                let pp_new = if chosen.is_empty() { cd.prev } else { pp * cd.prev };
                chosen.push(idx);
                consider(ctx, chosen, cc_new, fc_new, pp_new);
                if chosen.len() < ctx.max_b && (r_new >= ctx.min_joint_recall || r_new >= ctx.tr) {
                    search(ctx, idx + 1, chosen, Some(&cm_new), Some(&fm_new), pp_new);
                }
                chosen.pop();
            }
        }

        let mut ctx = SearchCtx {
            pool: &pool,
            compat: &compat,
            m,
            max_b: p.i("max_blocks"),
            nf,
            tr,
            min_joint_recall,
            best_t1: None,
            best_t2: None,
            best_fb: None,
        };
        let mut chosen_buf = Vec::new();
        search(&mut ctx, 0, &mut chosen_buf, None, None, 1.0);
        let chosen_pool = ctx.best_t1.or(ctx.best_t2).or(ctx.best_fb).map(|b| b.idxs);
        if let Some(mut ordered) = chosen_pool {
            ordered.sort_by(|&a, &b| {
                pool[b]
                    .free_cnt
                    .cmp(&pool[a].free_cnt)
                    .then_with(|| fcmp(single_map[b], single_map[a]))
                    .then_with(|| a.cmp(&b))
            });
            selected = ordered.into_iter().map(|idx| pool_ids[idx]).collect();
        }
    }

    let mut in_block: BTreeMap<usize, usize> = BTreeMap::new();
    let mut block_nodes: Vec<Vec<usize>> = Vec::new();
    let mut provenance: HashMap<usize, &'static str> = HashMap::new();
    let mut hypo_evidence: HashMap<usize, Value> = HashMap::new();
    for (b, &ci) in selected.iter().enumerate() {
        let cd = &cands[ci];
        let c = cd.parent;
        block_nodes.push(cd.nodes.clone());
        for &i in &cd.nodes {
            in_block.insert(i, b);
            if cd.repaired.contains(&i) {
                provenance.insert(i, "repair");
            } else if cd.hypo_add.contains_key(&i) && labels[i] != c as i64 && attached.get(&i) != Some(&c) {
                provenance.insert(i, "hyponym");
                let (x, y, d) = cd.hypo_add[&i];
                hypo_evidence
                    .insert(i, json!({"hypernym": displays[x], "hyponym": displays[y], "key": docs[d].key}));
            } else {
                provenance.insert(i, if attached.contains_key(&i) { "attached" } else { "cluster" });
            }
        }
    }

    let by_df = |list: &[usize]| -> Vec<usize> {
        let mut o = list.to_vec();
        o.sort_by(|&a, &b| df[b].cmp(&df[a]).then_with(|| displays[a].cmp(&displays[b])).then_with(|| a.cmp(&b)));
        o
    };
    let mut blocks_out: Vec<Value> = Vec::new();
    let mut block_terms: Vec<Vec<(Norms, String, usize)>> = Vec::new();
    for b in 0..selected.len() {
        let order = by_df(&block_nodes[b]);
        let mut terms: Vec<(Norms, String, usize)> = Vec::new();
        let mut seen_norms: HashSet<Norms> = HashSet::new();
        for &i in &order {
            for (norms, disp, _) in &vlists[i] {
                if seen_norms.contains(norms) {
                    continue;
                }
                seen_norms.insert(norms.clone());
                terms.push((norms.clone(), disp.clone(), i));
            }
        }
        let mut kept = Vec::new();
        let mut pruned = Vec::new();
        for (norms, disp, i) in &terms {
            let sub = terms.iter().find(|(n2, _, _)| contains_seq(norms, n2)).map(|t| t.1.clone());
            match sub {
                None => kept.push((norms.clone(), disp.clone(), *i)),
                Some(s) => pruned.push(json!({"term": disp, "subsumed_by": s})),
            }
        }
        let c = cands[selected[b]].parent;
        let bc = cover(&block_nodes[b]);
        let missing: BTreeSet<usize> = all_docs.difference(&bc).copied().collect();
        let mut sugg: Vec<(usize, f64, usize, usize)> = Vec::new();
        for t in 0..n {
            if in_block.contains_key(&t) {
                continue;
            }
            let gain = node_docs[t].iter().filter(|d| missing.contains(d)).count();
            if gain == 0 {
                continue;
            }
            let score = block_nodes[b].iter().map(|&i| ff[t][i]).fold(f64::NEG_INFINITY, f64::max);
            if score <= 0.0 {
                continue;
            }
            sugg.push((gain, score, df[t], t));
        }
        sugg.sort_by(|x, y| {
            y.0.cmp(&x.0).then_with(|| fcmp(y.1, x.1)).then_with(|| y.2.cmp(&x.2)).then_with(|| x.3.cmp(&y.3))
        });
        blocks_out.push(json!({
            "id": b,
            "cluster": c,
            "label": "",
            "terms": kept.iter().map(|k| k.1.clone()).collect::<Vec<_>>(),
            "nodes": order.iter().map(|&i| json!({
                "term": displays[i],
                "provenance": provenance[&i],
                "df": df[i],
                "evidence": hypo_evidence.get(&i).cloned().unwrap_or(Value::Null),
            })).collect::<Vec<_>>(),
            "pruned": pruned,
            "coverage": bc.len(),
            "suggestions": sugg.iter().take(5).map(|&(g, sc, _, t)| json!({
                "term": displays[t], "recovers": g, "fused": r6(sc),
            })).collect::<Vec<_>>(),
        }));
        block_terms.push(kept);
    }

    // ---- 7. query + verification -----------------------------------------------
    let term_lists: Vec<Vec<String>> = block_terms.iter().map(|k| k.iter().map(|x| x.1.clone()).collect()).collect();
    let mut query = Map::new();
    for dl in DIALECTS {
        query.insert(dl.to_string(), json!(render_query(&term_lists, dl)));
    }
    let generic = render_query(&term_lists, "generic");
    let query_sha = sha256_hex(generic.as_bytes());
    let mut ver_docs = Vec::new();
    let mut matched = 0usize;
    for d in &docs {
        let mut evid = Vec::new();
        let mut ok = true;
        for (b, kept) in block_terms.iter().enumerate() {
            let mut hit = Value::Null;
            for (norms, disp, _) in kept {
                let h = d.find(norms);
                if !h.is_empty() {
                    hit = json!({"block": b, "term": disp, "field": d.segs[h[0].0].field});
                    break;
                }
            }
            if hit.is_null() {
                ok = false;
                hit = json!({"block": b, "term": null, "field": null});
            }
            evid.push(hit);
        }
        if block_terms.is_empty() {
            ok = false;
        }
        if ok {
            matched += 1;
        }
        ver_docs.push(json!({"key": d.key, "title": d.title, "matched": ok, "blocks": evid}));
    }

    // ---- 8. canonical tags (Zotero) ---------------------------------------------
    let centrality = |i: usize, group: &[usize]| -> f64 {
        let mut s = 0.0f64;
        for &j in group {
            if j != i {
                s += ff[i][j];
            }
        }
        s
    };
    let tag_prefix = p.s("tag_prefix");
    let mut concepts: Vec<(String, Option<usize>, usize, Vec<usize>)> = Vec::new();
    let mut concept_of_cluster: HashMap<usize, usize> = HashMap::new();
    let mut sel_by_cluster: HashMap<usize, usize> = HashMap::new();
    for (b, &ci) in selected.iter().enumerate() {
        sel_by_cluster.insert(cands[ci].parent, b);
    }
    let mut order_clusters: Vec<usize> = selected.iter().map(|&ci| cands[ci].parent).collect();
    order_clusters.extend((0..ncl).filter(|c| !sel_by_cluster.contains_key(c)));
    let mut labels_of_block: Vec<String> = vec![String::new(); selected.len()];
    for &c in &order_clusters {
        let bpos = sel_by_cluster.get(&c).copied();
        let group: Vec<usize> = if let Some(b) = bpos {
            let sel_node_set: HashSet<usize> = block_nodes[b].iter().copied().collect();
            let g1: Vec<usize> = core_members[c].iter().copied().filter(|i| sel_node_set.contains(i)).collect();
            if !g1.is_empty() {
                g1
            } else if !cands[selected[b]].gated.is_empty() {
                cands[selected[b]].gated.clone()
            } else {
                core_members[c].clone()
            }
        } else {
            let g = &core_members[c];
            if full_cov[c] < min_df || !g.iter().any(|&i| nodes[i].is_tag()) {
                continue; // other clusters only when grounded in an author keyword
            }
            g.clone()
        };
        let mut g = group.clone();
        g.sort_by(|&a, &b| {
            (nodes[b].is_tag() as i32)
                .cmp(&(nodes[a].is_tag() as i32))
                .then_with(|| df[b].cmp(&df[a]))
                .then_with(|| fcmp(centrality(b, &group), centrality(a, &group)))
                .then_with(|| displays[a].cmp(&displays[b]))
                .then_with(|| a.cmp(&b))
        });
        let canon = g[0];
        let tnodes = match bpos {
            Some(b) => block_nodes[b].clone(),
            None => members[c].clone(),
        };
        concept_of_cluster.insert(c, concepts.len());
        if let Some(b) = bpos {
            labels_of_block[b] = displays[canon].clone();
        }
        concepts.push((format!("{}{}", tag_prefix, displays[canon]), bpos, c, tnodes));
    }
    for (b, lab) in labels_of_block.iter().enumerate() {
        blocks_out[b]["label"] = json!(lab);
    }
    let mut assignments: Vec<Value> = Vec::new();
    for d in &docs {
        let mut tags = Vec::new();
        for (tag, _, _, tnodes) in &concepts {
            let mut ev = Value::Null;
            'outer: for i in by_df(tnodes) {
                for (norms, disp, _) in &vlists[i] {
                    let h = d.find(norms);
                    if !h.is_empty() {
                        ev = json!({"tag": tag, "term": disp, "field": d.segs[h[0].0].field});
                        break 'outer;
                    }
                }
            }
            if !ev.is_null() {
                tags.push(ev);
            }
        }
        assignments.push(json!({"key": d.key, "doi": d.doi, "title": d.title, "tags": tags}));
    }
    let concepts_out: Vec<Value> = concepts
        .iter()
        .map(|(tag, b, c, tnodes)| {
            let cnt = assignments
                .iter()
                .filter(|a| a["tags"].as_array().unwrap().iter().any(|t| t["tag"].as_str() == Some(tag.as_str())))
                .count();
            json!({
                "tag": tag,
                "block": b,
                "cluster": c,
                "terms": by_df(tnodes).iter().map(|&i| displays[i].clone()).collect::<Vec<_>>(),
                "documents": cnt,
            })
        })
        .collect();

    // ---- report ---------------------------------------------------------------
    let mut cand_out = Vec::with_capacity(n);
    for i in 0..n {
        let mut order: Vec<usize> = (0..n).filter(|&j| j != i && ff[i][j] > 0.0).collect();
        order.sort_by(|&a, &b| fcmp(ff[i][b], ff[i][a]).then_with(|| a.cmp(&b)));
        order.truncate(5);
        let nb: Vec<Value> = order
            .iter()
            .map(|&j| {
                let mut rk = Map::new();
                for (s, name) in signal_names.iter().enumerate() {
                    let pos = lists_all[s][i].iter().position(|&x| x == j);
                    rk.insert(name.clone(), pos.map_or(Value::Null, |q| json!(q + 1)));
                }
                json!({"term": displays[j], "fused": r6(ff[i][j]), "ranks": Value::Object(rk)})
            })
            .collect();
        let aliases: BTreeSet<String> = nodes[i].aliases.iter().cloned().collect();
        cand_out.push(json!({
            "id": i,
            "term": displays[i],
            "variants": vlists[i].iter().map(|v| v.1.clone()).collect::<Vec<_>>(),
            "aliases": aliases.into_iter().collect::<Vec<_>>(),
            "df": df[i],
            "tag": nodes[i].is_tag(),
            "cluster": labels[i],
            "block": in_block.get(&i),
            "neighbors": nb,
        }));
    }
    let clusters_out: Vec<Value> = (0..ncl)
        .map(|c| {
            json!({
                "id": c,
                "terms": core_members[c].iter().map(|&i| displays[i].clone()).collect::<Vec<_>>(),
                "attached": members[c].iter().filter(|i| attached.contains_key(i)).map(|&i| displays[i].clone()).collect::<Vec<_>>(),
                "coverage": full_cov[c],
                "stability": r6(cinfo[c].stability),
            })
        })
        .collect();
    let model_out: Vec<Value> = models
        .iter()
        .map(|m| json!({"name": m.name, "repo": m.repo, "revision": m.revision, "role": m.role, "dim": m.dim, "vocab": m.rows}))
        .collect();
    let report = json!({
        "tool": "bib2boolsearch",
        "version": VERSION,
        "inputs": input_info,
        "models": model_out,
        "params": p.to_json(),
        "corpus": {
            "documents": big_n,
            "with_abstract": docs.iter().filter(|d| !d.abstract_.is_empty()).count(),
            "with_keywords": docs.iter().filter(|d| !d.tags.is_empty()).count(),
            "skipped": skipped,
            "duplicates": duplicates,
            "effective_min_df": min_df,
        },
        "signals": (0..sims.len()).map(|s| json!({"name": signal_names[s], "gate": r6(gates[s])})).collect::<Vec<_>>(),
        "acronyms": merged.iter().map(|(sf, lf)| json!({"short": sf, "long": lf})).collect::<Vec<_>>(),
        "candidates": cand_out,
        "clusters": clusters_out,
        "blocks": blocks_out,
        "query": Value::Object(query),
        "query_sha256": query_sha,
        "verification": {
            "total": big_n,
            "matched": matched,
            "seed_recall": if big_n > 0 { r6(matched as f64 / big_n as f64) } else { 0.0 },
            "documents": ver_docs,
        },
        "zotero": {"concepts": concepts_out, "assignments": assignments},
        "warnings": warnings,
    });
    // augmented BibTeX: tags of a duplicate entry are those of the kept entry
    let mut tag_map: HashMap<usize, Vec<String>> = HashMap::new();
    let tags_of = |a: &Value| -> Vec<String> {
        a["tags"].as_array().unwrap().iter().map(|t| t["tag"].as_str().unwrap().to_string()).collect()
    };
    for (a, d) in report["zotero"]["assignments"].as_array().unwrap().iter().zip(docs.iter()) {
        tag_map.insert(d.entry_id, tags_of(a));
    }
    for (eid, &o) in &dup_of {
        tag_map.insert(*eid, tags_of(&report["zotero"]["assignments"][o]));
    }
    let bib = augment_bib(&texts, &all_entries, &tag_map);
    let zotero_js = zotero_script(report["zotero"]["assignments"].as_array().unwrap(), &query_sha, VERSION);
    let report_json = dumps_indent(&report) + "\n";
    Ok(Output { report, report_json, bib, zotero_js })
}
