//! bib2boolsearch: deterministic BibTeX/BibLaTeX -> Boolean search query.
//!
//! Rust implementation of the pipeline described in README.md; it produces
//! byte-identical reports, queries, augmented BibTeX and Zotero scripts to the
//! Python reference implementation (bib2boolsearch.py).

pub mod bibtex;
pub mod export;
pub mod extract;
pub mod hdbscan;
pub mod latex;
pub mod model;
pub mod pipeline;
pub mod pyjson;
pub mod text;
pub mod unicode;
pub mod unicode_tables;
pub mod wordlists;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

pub use model::{StaticModel, DEFAULT_MODELS, MODEL_REGISTRY};
pub use pipeline::{run_pipeline, Output, Params, VERSION};

/// Read input bytes like the Python implementation: UTF-8 with replacement, BOM stripped.
pub fn decode_text(data: &[u8]) -> String {
    let s = String::from_utf8_lossy(data).into_owned();
    match s.strip_prefix('\u{feff}') {
        Some(r) => r.to_string(),
        None => s,
    }
}

/// The model registry as JSON (name, repo, revision, role, license, files with SHA-256).
pub fn registry_json() -> serde_json::Value {
    serde_json::Value::Array(
        MODEL_REGISTRY
            .iter()
            .map(|m| {
                serde_json::json!({
                    "name": m.name,
                    "repo": m.repo,
                    "revision": m.revision,
                    "role": m.role,
                    "license": m.license,
                    "path": m.path,
                    "url": if m.path.is_empty() { m.file_url("{file}") } else { String::new() },
                    "default": DEFAULT_MODELS.contains(&m.name),
                    "files": {"tokenizer.json": m.tokenizer_sha256, "model.safetensors": m.model_sha256},
                })
            })
            .collect(),
    )
}

/// Load a pinned model from its two files, verifying their SHA-256.
pub fn load_model(name: &str, tokenizer: &[u8], safetensors: &[u8]) -> Result<StaticModel, String> {
    let spec = model::find_spec(name).ok_or_else(|| {
        format!(
            "unknown model '{}' (choose from {})",
            name,
            MODEL_REGISTRY.iter().map(|m| m.name).collect::<Vec<_>>().join(", ")
        )
    })?;
    let got = model::sha256_hex(tokenizer);
    if got != spec.tokenizer_sha256 {
        return Err(format!("{}/tokenizer.json: checksum {} does not match the pinned revision", name, got));
    }
    let got = model::sha256_hex(safetensors);
    if got != spec.model_sha256 {
        return Err(format!("{}/model.safetensors: checksum {} does not match the pinned revision", name, got));
    }
    StaticModel::new(spec, tokenizer, safetensors)
}
