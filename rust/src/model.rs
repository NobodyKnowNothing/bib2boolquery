//! Static embedding models (Model2Vec: WordPiece + sum of token vectors),
//! correctly rounded summation and fixed-point quantisation.

use crate::unicode::{gcat, is_other_cat, is_punct_cat, is_ws, lower_str, normalize, Form};
use serde_json::Value;
use std::collections::HashMap;

pub const QSCALE: f64 = (1u64 << 20) as f64;
pub const QSCALE2: f64 = (1u64 << 40) as f64;

/// Correctly rounded sum of floats (port of CPython's math.fsum, Shewchuk / msum).
pub fn fsum(values: &[f64]) -> f64 {
    let mut p: Vec<f64> = Vec::with_capacity(32);
    for &v in values {
        let mut x = v;
        let mut i = 0usize;
        for j in 0..p.len() {
            let mut y = p[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let yr = hi - x;
            let lo = y - yr;
            if lo != 0.0 {
                p[i] = lo;
                i += 1;
            }
            x = hi;
        }
        p.truncate(i);
        if x != 0.0 {
            assert!(x.is_finite(), "non-finite value in fsum");
            p.push(x);
        }
    }
    let mut n = p.len();
    let mut hi = 0.0f64;
    if n > 0 {
        n -= 1;
        hi = p[n];
        let mut lo = 0.0f64;
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = p[n];
            hi = x + y;
            let yr = hi - x;
            lo = y - yr;
            if lo != 0.0 {
                break;
            }
        }
        if n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            let yr = x - hi;
            if y == yr {
                hi = x;
            }
        }
    }
    hi
}

/// Normalise a float64 vector (correctly rounded norm) and quantise to int64 fixed point.
pub fn quantize_unit(acc: &[f64]) -> Vec<i64> {
    let sq: Vec<f64> = acc.iter().map(|x| x * x).collect();
    let ss = fsum(&sq);
    if ss == 0.0 {
        return vec![0; acc.len()];
    }
    let nrm = ss.sqrt();
    acc.iter().map(|x| ((x / nrm) * QSCALE).round_ties_even() as i64).collect()
}

pub fn dot(a: &[i64], b: &[i64]) -> i64 {
    let mut s = 0i64;
    for k in 0..a.len() {
        s += a[k] * b[k];
    }
    s
}

pub struct ModelSpec {
    pub name: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    pub role: &'static str,
    pub license: &'static str,
    pub tokenizer_sha256: &'static str,
    pub model_sha256: &'static str,
    /// Directory of a model shipped in this repository ("" = hosted on Hugging Face).
    pub path: &'static str,
    /// Download URL template with "{file}" ("" = the Hugging Face URL of repo@revision).
    pub url: &'static str,
    /// Entries with an id below this form the general-English vocabulary (0 = all).
    pub base_vocab: usize,
}

impl ModelSpec {
    pub fn file_url(&self, file: &str) -> String {
        if self.url.is_empty() {
            format!("https://huggingface.co/{}/resolve/{}/{}", self.repo, self.revision, file)
        } else {
            self.url.replace("{file}", file)
        }
    }
}

pub static MODEL_REGISTRY: [ModelSpec; 4] = [
    ModelSpec {
        name: "science",
        repo: "minishlab/potion-science-8M",
        revision: "b186d1c45c8205d552a00f7a0979896ca2dc9e87",
        role: "scientific",
        license: "MIT",
        tokenizer_sha256: "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
        model_sha256: "b74373190f7d7fcc76eba1caffc186c36e13bf40cd4094b7003c019942e28651",
        path: "",
        url: "",
        base_vocab: 0,
    },
    ModelSpec {
        name: "biomed",
        repo: "NeuML/pubmedbert-base-embeddings-8M",
        revision: "b6a0de4964b05d69fea61532cd6ae1241a3ee9fd",
        role: "biomedical",
        license: "Apache-2.0",
        tokenizer_sha256: "9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748",
        model_sha256: "d66b5853da8265a3a9f5c153634fe60c41d56fc3aa18f88d2fcb56071f8e3c66",
        path: "",
        url: "",
        base_vocab: 0,
    },
    ModelSpec {
        name: "general",
        repo: "minishlab/potion-base-8M",
        revision: "bf8b056651a2c21b8d2565580b8569da283cab23",
        role: "general",
        license: "MIT",
        tokenizer_sha256: "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
        model_sha256: "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
        path: "",
        url: "",
        base_vocab: 0,
    },
    // trained for this project on OpenAlex abstracts from every field (see models/scholar/)
    ModelSpec {
        name: "scholar",
        repo: "NobodyKnowNothing/bib2boolsearch",
        revision: "scholar-1",
        role: "all fields",
        license: "MIT",
        tokenizer_sha256: "50582db160b345d1e228764da54c2f2d317fcff7a9407ef821bf44aafd24a6fe",
        model_sha256: "12594e8efee504c7102af6c52dc1584e92a44e7a71f0d35ab28740a42d9824df",
        path: "models/scholar",
        url: "https://raw.githubusercontent.com/NobodyKnowNothing/bib2boolsearch/main/models/scholar/{file}",
        base_vocab: 30522,
    },
];

/// Models used when none are named (the website preselects the same set).
pub static DEFAULT_MODELS: [&str; 3] = ["science", "general", "scholar"];

pub fn find_spec(name: &str) -> Option<&'static ModelSpec> {
    MODEL_REGISTRY.iter().find(|m| m.name == name)
}

pub fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let h = Sha256::digest(data);
    let mut s = String::with_capacity(64);
    for b in h.iter() {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn is_cjk(c: char) -> bool {
    let o = c as u32;
    (0x4E00..=0x9FFF).contains(&o)
        || (0x3400..=0x4DBF).contains(&o)
        || (0x20000..=0x2A6DF).contains(&o)
        || (0x2A700..=0x2B73F).contains(&o)
        || (0x2B740..=0x2B81F).contains(&o)
        || (0x2B820..=0x2CEAF).contains(&o)
        || (0xF900..=0xFAFF).contains(&o)
        || (0x2F800..=0x2FA1F).contains(&o)
}

fn is_bert_punct(c: char) -> bool {
    let o = c as u32;
    if (33..=47).contains(&o) || (58..=64).contains(&o) || (91..=96).contains(&o) || (123..=126).contains(&o) {
        return true;
    }
    is_punct_cat(c)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // subnormal: value = frac * 2^-24
            let v = frac as f32 * (1.0f32 / 16777216.0f32);
            return if sign == 1 { -v } else { v };
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f80_0000 | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

pub struct StaticModel {
    pub name: String,
    pub repo: String,
    pub revision: String,
    pub role: String,
    pub vocab: HashMap<String, i64>,
    /// entries with an id below this form the general-English vocabulary
    pub base_vocab: i64,
    unk: Option<i64>,
    prefix: String,
    max_chars: usize,
    clean_text: bool,
    chinese: bool,
    lowercase: bool,
    strip_accents: bool,
    /// embedding matrix rows x dim (f32 widened exactly to f64 when summed)
    e: Vec<f32>,
    pub dim: usize,
    pub rows: usize,
    cache: HashMap<String, Vec<i64>>,
}

fn err<T>(name: &str, msg: &str) -> Result<T, String> {
    Err(format!("{}: {}", name, msg))
}

impl StaticModel {
    pub fn new(spec: &ModelSpec, tokenizer_bytes: &[u8], st: &[u8]) -> Result<StaticModel, String> {
        let name = spec.name;
        let tok: Value = serde_json::from_slice(tokenizer_bytes).map_err(|e| format!("{}: tokenizer.json: {}", name, e))?;
        let model = &tok["model"];
        if model["type"].as_str() != Some("WordPiece") {
            return err(name, "only WordPiece tokenizers are supported");
        }
        let normalizer = &tok["normalizer"];
        if normalizer["type"].as_str() != Some("BertNormalizer") {
            return err(name, "only BertNormalizer is supported");
        }
        if tok["pre_tokenizer"]["type"].as_str() != Some("BertPreTokenizer") {
            return err(name, "only BertPreTokenizer is supported");
        }
        let mut vocab = HashMap::new();
        if let Some(m) = model["vocab"].as_object() {
            for (k, v) in m {
                vocab.insert(k.clone(), v.as_i64().unwrap_or(-1));
            }
        }
        let base_vocab = if spec.base_vocab == 0 { vocab.len() as i64 } else { spec.base_vocab as i64 };
        let unk_token = model["unk_token"].as_str().unwrap_or("[UNK]");
        let unk = vocab.get(unk_token).copied();
        let prefix = model["continuing_subword_prefix"].as_str().unwrap_or("##").to_string();
        let max_chars = model["max_input_chars_per_word"].as_u64().unwrap_or(100) as usize;
        let b = |v: &Value, d: bool| v.as_bool().unwrap_or(d);
        let clean_text = b(&normalizer["clean_text"], true);
        let chinese = b(&normalizer["handle_chinese_chars"], true);
        let lowercase = b(&normalizer["lowercase"], true);
        let strip_accents = match normalizer["strip_accents"].as_bool() {
            None => lowercase,
            Some(x) => x,
        };
        if st.len() < 8 {
            return err(name, "truncated safetensors file");
        }
        let hlen = u64::from_le_bytes(st[..8].try_into().unwrap()) as usize;
        if 8 + hlen > st.len() {
            return err(name, "truncated safetensors header");
        }
        let header: Value = serde_json::from_slice(&st[8..8 + hlen]).map_err(|e| format!("{}: {}", name, e))?;
        let hobj = header.as_object().ok_or_else(|| format!("{}: bad safetensors header", name))?;
        let tname = if hobj.contains_key("embeddings") {
            "embeddings".to_string()
        } else {
            let mut two_d: Vec<&String> = hobj
                .iter()
                .filter(|(k, v)| *k != "__metadata__" && v["shape"].as_array().map(|a| a.len()) == Some(2))
                .map(|(k, _)| k)
                .collect();
            two_d.sort();
            if two_d.len() != 1 {
                return err(name, "cannot find the embedding matrix");
            }
            two_d[0].clone()
        };
        let info = &hobj[&tname];
        let shape = info["shape"].as_array().ok_or_else(|| format!("{}: bad shape", name))?;
        let rows = shape[0].as_u64().unwrap_or(0) as usize;
        let dim = shape[1].as_u64().unwrap_or(0) as usize;
        let offs = info["data_offsets"].as_array().ok_or_else(|| format!("{}: bad offsets", name))?;
        let a = offs[0].as_u64().unwrap_or(0) as usize;
        let bb = offs[1].as_u64().unwrap_or(0) as usize;
        let base = 8 + hlen;
        if base + bb > st.len() || a > bb {
            return err(name, "tensor data out of range");
        }
        let raw = &st[base + a..base + bb];
        let dtype = info["dtype"].as_str().unwrap_or("");
        let e: Vec<f32> = match dtype {
            "F32" => {
                if raw.len() != rows * dim * 4 {
                    return err(name, "tensor size mismatch");
                }
                raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
            }
            "F16" => {
                if raw.len() != rows * dim * 2 {
                    return err(name, "tensor size mismatch");
                }
                raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
            }
            other => return Err(format!("{}: unsupported dtype {}", name, other)),
        };
        Ok(StaticModel {
            name: name.to_string(),
            repo: spec.repo.to_string(),
            revision: spec.revision.to_string(),
            role: spec.role.to_string(),
            vocab,
            base_vocab,
            unk,
            prefix,
            max_chars,
            clean_text,
            chinese,
            lowercase,
            strip_accents,
            e,
            dim,
            rows,
            cache: HashMap::new(),
        })
    }

    pub fn normalize(&self, text: &str) -> String {
        let mut s = String::with_capacity(text.len());
        for c0 in text.chars() {
            let mut c = c0;
            if self.clean_text {
                let o = c as u32;
                if o == 0 || o == 0xFFFD || (!matches!(c, '\t' | '\n' | '\r') && is_other_cat(c)) {
                    continue;
                }
                if is_ws(c) {
                    c = ' ';
                }
            }
            if self.chinese && is_cjk(c) {
                s.push(' ');
                s.push(c);
                s.push(' ');
            } else {
                s.push(c);
            }
        }
        if self.strip_accents {
            s = normalize(&s, Form::Nfd).chars().filter(|&c| gcat(c) != "Mn").collect();
        }
        if self.lowercase {
            s = lower_str(&s);
        }
        s
    }

    pub fn token_ids(&self, text: &str) -> Vec<usize> {
        let mut words: Vec<Vec<char>> = Vec::new();
        let mut cur: Vec<char> = Vec::new();
        for c in self.normalize(text).chars() {
            if is_ws(c) {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
            } else if is_bert_punct(c) {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
                words.push(vec![c]);
            } else {
                cur.push(c);
            }
        }
        if !cur.is_empty() {
            words.push(cur);
        }
        let mut ids: Vec<usize> = Vec::new();
        let mut sub = String::new();
        for w in &words {
            if w.len() > self.max_chars {
                continue;
            }
            let mut pieces: Vec<i64> = Vec::new();
            let mut start = 0usize;
            let mut bad = false;
            while start < w.len() {
                let mut end = w.len();
                let mut found: Option<i64> = None;
                while start < end {
                    sub.clear();
                    if start > 0 {
                        sub.push_str(&self.prefix);
                    }
                    sub.extend(w[start..end].iter());
                    if let Some(&id) = self.vocab.get(&sub) {
                        found = Some(id);
                        break;
                    }
                    end -= 1;
                }
                match found {
                    None => {
                        bad = true;
                        break;
                    }
                    Some(id) => {
                        pieces.push(id);
                        start = end;
                    }
                }
            }
            if !bad {
                for id in pieces {
                    if Some(id) != self.unk && id >= 0 && (id as usize) < self.rows {
                        ids.push(id as usize);
                    }
                }
            }
            if ids.len() >= 512 {
                break;
            }
        }
        ids.truncate(512);
        ids
    }

    /// Quantised unit vector of a text: normalised sum of token vectors.
    pub fn embed(&mut self, text: &str) -> Vec<i64> {
        if let Some(v) = self.cache.get(text) {
            return v.clone();
        }
        let mut acc = vec![0.0f64; self.dim];
        for i in self.token_ids(text) {
            let row = &self.e[i * self.dim..(i + 1) * self.dim];
            for k in 0..self.dim {
                acc[k] += row[k] as f64;
            }
        }
        let v = quantize_unit(&acc);
        self.cache.insert(text.to_string(), v.clone());
        v
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }
}

/// True if some loaded model does not have the word as a single entry of its
/// general-English vocabulary (the first `base_vocab` entries; a model with a
/// domain vocabulary, such as `scholar`, appends its domain words after them).
pub fn is_rare_word(word: &str, models: &[StaticModel]) -> bool {
    if crate::unicode::is_ascii_digits(word) {
        return false;
    }
    for m in models {
        match m.vocab.get(&m.normalize(word)) {
            Some(&i) if i < m.base_vocab => {}
            _ => return true,
        }
    }
    false
}

/// Frequency-rank proxy of a word in the loaded models' general-English
/// vocabularies (lower WordPiece ID = more common; absent from base_vocab -> 30000).
pub fn word_rank(word: &str, models: &[StaticModel]) -> usize {
    if models.is_empty() {
        return 30000;
    }
    let mut best = 30000usize;
    for m in models {
        let base_the = *m.vocab.get("the").unwrap_or(&0);
        if let Some(&i) = m.vocab.get(&m.normalize(word)) {
            if i >= 0 && i < m.base_vocab {
                let r = if i > base_the { (i - base_the) as usize } else { 0 };
                if r < best {
                    best = r;
                }
            }
        }
    }
    best
}

pub fn word_prev(word: &str, models: &[StaticModel]) -> f64 {
    200.0 / (word_rank(word, models) + 200) as f64
}

/// Estimated corpus prevalence proxy for a term (lower = more specific).
pub fn term_prev(norms: &[String], display: &str, models: &[StaticModel]) -> f64 {
    if norms.len() == 1 {
        if display.chars().filter(|&c| crate::unicode::is_upper_char(c)).count() >= 2 {
            return 200.0 / 30200.0;
        }
        return word_prev(&norms[0], models);
    }
    let mut ws: Vec<&str> = norms.iter().map(|s| s.as_str()).filter(|w| !crate::extract::is_stop(w)).collect();
    if ws.is_empty() {
        ws = norms.iter().map(|s| s.as_str()).collect();
    }
    let mut ps: Vec<f64> = ws.iter().map(|w| word_prev(w, models)).collect();
    ps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut p = ps[0];
    for &pj in &ps[1..] {
        p = p * (0.25 * pj.sqrt());
    }
    p
}

/// Deterministic, transcendental-free base-2 logarithm for x >= 1.0.
pub fn log2_approx(x: f64) -> f64 {
    if x <= 1.0 {
        return 0.0;
    }
    let mut q = (x * 1024.0).floor() as u64;
    if q < 1 {
        q = 1;
    }
    let e = 63 - q.leading_zeros();
    let pow2 = 1u64 << e;
    (e as i32 - 10) as f64 + (q - pow2) as f64 / pow2 as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsum_exact() {
        assert_eq!(fsum(&[1e100, 1.0, -1e100, 1e-100]), 1.0);
        assert_eq!(fsum(&[0.1; 10]), 1.0);
        assert_eq!(fsum(&[1e-16, 1.0, 1e16]), 1.0000000000000002e16);
        assert_eq!(fsum(&[]), 0.0);
    }

    #[test]
    fn quantize() {
        assert_eq!(quantize_unit(&[3.0, 4.0]), vec![629146, 838861]);
        assert_eq!(quantize_unit(&[0.0, 0.0]), vec![0, 0]);
    }

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 5.960464477539063e-8);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
    }

    #[test]
    fn specificity_helpers() {
        assert_eq!(log2_approx(0.5), 0.0);
        assert_eq!(log2_approx(1.0), 0.0);
        assert_eq!(log2_approx(2.0), 1.0);
        assert_eq!(log2_approx(8.0), 3.0);
        assert_eq!(log2_approx(1024.0), 10.0);
        assert_eq!(word_rank("anything", &[]), 30000);
        assert_eq!(term_prev(&["llm".into()], "LLM", &[]), 200.0 / 30200.0);
    }
}
