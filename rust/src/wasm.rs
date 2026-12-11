//! WebAssembly API used by the static website (web/worker.js).

use crate::pipeline::verify_terms;
use crate::{decode_text, load_model, registry_json, run_pipeline, Params, StaticModel, VERSION};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

fn js_err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
pub fn version() -> String {
    VERSION.to_string()
}

/// Pinned model registry (JSON array).
#[wasm_bindgen]
pub fn registry() -> String {
    registry_json().to_string()
}

/// Default parameters (JSON object, report order).
#[wasm_bindgen]
pub fn default_params() -> String {
    Params::default().to_json().to_string()
}

/// Decode an uploaded file exactly like the CLIs (UTF-8 with replacement, BOM stripped).
#[wasm_bindgen]
pub fn decode_bytes(data: &[u8]) -> String {
    decode_text(data)
}

fn parse_inputs(inputs: &str) -> Result<Vec<(String, String)>, JsValue> {
    let inputs: Value = serde_json::from_str(inputs).map_err(js_err)?;
    let mut ins = Vec::new();
    for x in inputs.as_array().ok_or_else(|| js_err("inputs must be an array"))? {
        let name = x["name"].as_str().unwrap_or("input.bib").to_string();
        let text = x["text"].as_str().ok_or_else(|| js_err("input without text"))?.to_string();
        let text = text.strip_prefix('\u{feff}').map(|s| s.to_string()).unwrap_or(text);
        ins.push((name, text));
    }
    Ok(ins)
}

/// Verify hand-edited OR-blocks against the seeds.  `inputs` as for
/// `Engine.run`; `blocks`: [[term, ...], ...].  Returns JSON
/// {"query", "query_sha256", "verification"}.
#[wasm_bindgen]
pub fn verify(inputs: &str, blocks: &str) -> Result<String, JsValue> {
    let ins = parse_inputs(inputs)?;
    let blocks: Vec<Vec<String>> = serde_json::from_str(blocks).map_err(js_err)?;
    Ok(verify_terms(&ins, &blocks).to_string())
}

#[wasm_bindgen]
pub struct Engine {
    models: Vec<StaticModel>,
}

#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Engine {
        Engine { models: Vec::new() }
    }

    /// Load a pinned model from its files (SHA-256 verified).
    pub fn load_model(&mut self, name: &str, tokenizer: &[u8], safetensors: &[u8]) -> Result<(), JsValue> {
        let m = load_model(name, tokenizer, safetensors).map_err(js_err)?;
        self.models.retain(|x| x.name != name);
        self.models.push(m);
        Ok(())
    }

    pub fn has_model(&self, name: &str) -> bool {
        self.models.iter().any(|m| m.name == name)
    }

    /// Run the pipeline.  `inputs`: [{"name", "text"}]; `params`: {key: value};
    /// `models`: ordered model names (all must be loaded).  Returns JSON
    /// {"report": <report JSON text>, "bib": ..., "zotero_js": ...}.
    pub fn run(&mut self, inputs: &str, params: &str, models: &str) -> Result<String, JsValue> {
        let ins = parse_inputs(inputs)?;
        let params_v: Value = serde_json::from_str(params).map_err(js_err)?;
        let names: Value = serde_json::from_str(models).map_err(js_err)?;
        let mut p = Params::default();
        if let Some(obj) = params_v.as_object() {
            for (k, v) in obj {
                p.set_json(k, v).map_err(js_err)?;
            }
        }
        let mut chosen: Vec<StaticModel> = Vec::new();
        for n in names.as_array().ok_or_else(|| js_err("models must be an array"))? {
            let n = n.as_str().ok_or_else(|| js_err("model names must be strings"))?;
            let pos = self
                .models
                .iter()
                .position(|m| m.name == n)
                .ok_or_else(|| js_err(format!("model '{}' is not loaded", n)))?;
            chosen.push(self.models.remove(pos));
        }
        let res = run_pipeline(&ins, &mut chosen, &p);
        self.models.extend(chosen);
        let out = res.map_err(js_err)?;
        Ok(json!({"report": out.report_json, "bib": out.bib, "zotero_js": out.zotero_js}).to_string())
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}
