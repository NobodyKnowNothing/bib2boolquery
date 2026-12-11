//! Native command-line interface (same options and outputs as bib2boolsearch.py,
//! except that models are never downloaded: they are read from --model-dir, from
//! the checkout (a model shipped in the repository) or from the cache filled by
//! the Python CLI).

use bib2boolsearch::pipeline::verify_terms;
use bib2boolsearch::pyjson::dumps_indent;
use bib2boolsearch::{decode_text, load_model, run_pipeline, Params, DEFAULT_MODELS, MODEL_REGISTRY};
use std::path::{Path, PathBuf};
use std::process::exit;

const USAGE: &str = "usage: bib2boolsearch [-h] [-o REPORT] [--format {generic,pubmed,scopus,wos}] [--models MODELS]
                      [--model-dir NAME=DIR] [--cache-dir CACHE_DIR] [--offline] [--param KEY=VALUE]
                      [--bib-out BIB_OUT] [--zotero-js ZOTERO_JS] [--verify-terms BLOCKS.json]
                      inputs [inputs ...]";

fn die(msg: &str) -> ! {
    eprintln!("{}\nbib2boolsearch: error: {}", USAGE, msg);
    exit(2)
}

fn default_cache_dir() -> PathBuf {
    if let Ok(x) = std::env::var("XDG_CACHE_HOME") {
        if !x.is_empty() {
            return Path::new(&x).join("bib2boolsearch");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    Path::new(&home).join(".cache").join("bib2boolsearch")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut inputs: Vec<String> = Vec::new();
    let mut report: Option<String> = None;
    let mut format = "generic".to_string();
    let mut models_arg = DEFAULT_MODELS.join(",");
    let mut model_dirs: Vec<(String, String)> = Vec::new();
    let mut cache_dir = default_cache_dir();
    let mut params = Params::default();
    let mut bib_out: Option<String> = None;
    let mut zotero_js: Option<String> = None;
    let mut verify: Option<String> = None;
    let mut i = 0;
    let need = |i: usize, name: &str| -> String {
        if i + 1 >= args.len() {
            die(&format!("argument {}: expected one argument", name));
        }
        args[i + 1].clone()
    };
    while i < args.len() {
        let a = args[i].as_str();
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (a, None),
        };
        let take = |i: &mut usize| -> String {
            match &inline {
                Some(v) => v.clone(),
                None => {
                    let v = need(*i, flag);
                    *i += 1;
                    v
                }
            }
        };
        match flag {
            "-h" | "--help" => {
                println!("{}", USAGE);
                return;
            }
            "-o" | "--report" => report = Some(take(&mut i)),
            "--format" => {
                format = take(&mut i);
                if !["generic", "pubmed", "scopus", "wos"].contains(&format.as_str()) {
                    die(&format!("argument --format: invalid choice: '{}'", format));
                }
            }
            "--models" => models_arg = take(&mut i),
            "--model-dir" => {
                let v = take(&mut i);
                match v.split_once('=') {
                    Some((k, d)) => model_dirs.push((k.to_string(), d.to_string())),
                    None => die("--model-dir expects NAME=DIR"),
                }
            }
            "--cache-dir" => cache_dir = PathBuf::from(take(&mut i)),
            "--offline" => {}
            "--param" => {
                let v = take(&mut i);
                let (k, val) = v.split_once('=').unwrap_or_else(|| die("argument --param: expected key=value"));
                if let Err(e) = params.set_str(k, val) {
                    die(&format!("argument --param: {}", e));
                }
            }
            "--bib-out" => bib_out = Some(take(&mut i)),
            "--zotero-js" => zotero_js = Some(take(&mut i)),
            "--verify-terms" => verify = Some(take(&mut i)),
            _ if a.starts_with('-') && a.len() > 1 => die(&format!("unrecognized arguments: {}", a)),
            _ => inputs.push(a.to_string()),
        }
        i += 1;
    }
    if inputs.is_empty() {
        die("the following arguments are required: inputs");
    }
    let read_inputs = || -> Vec<(String, String)> {
        let mut ins = Vec::new();
        for pth in &inputs {
            let data = std::fs::read(pth).unwrap_or_else(|e| {
                eprintln!("bib2boolsearch: {}: {}", pth, e);
                exit(1)
            });
            let base = Path::new(pth).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            ins.push((base, decode_text(&data)));
        }
        ins
    };
    if let Some(vf) = verify {
        let blocks: Vec<Vec<String>> = std::fs::read(&vf)
            .map_err(|e| format!("{}: {}", vf, e))
            .and_then(|d| {
                serde_json::from_slice(&d).map_err(|_| "--verify-terms expects a JSON list of lists of strings".into())
            })
            .unwrap_or_else(|e: String| {
                eprintln!("bib2boolsearch: {}", e);
                exit(1)
            });
        let res = verify_terms(&read_inputs(), &blocks);
        let text = dumps_indent(&res) + "\n";
        match &report {
            Some(p) => std::fs::write(p, &text).unwrap_or_else(|e| {
                eprintln!("bib2boolsearch: cannot write {}: {}", p, e);
                exit(1)
            }),
            None => print!("{}", text),
        }
        let v = &res["verification"];
        eprintln!(
            "# seed recall {}/{}  sha256={}",
            v["matched"],
            v["total"],
            &res["query_sha256"].as_str().unwrap()[..16]
        );
        return;
    }
    let names: Vec<String> = if ["", "none"].contains(&models_arg.trim()) {
        vec![]
    } else {
        models_arg.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()
    };
    let mut models = Vec::new();
    for name in &names {
        let spec = MODEL_REGISTRY.iter().find(|m| m.name == name.as_str());
        let dir: PathBuf = match model_dirs.iter().find(|(k, _)| k == name) {
            Some((_, d)) => PathBuf::from(d),
            None => match spec {
                // a model shipped in this repository is read from the checkout the CLI was built from
                Some(s) if !s.path.is_empty() && Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(s.path).is_dir() => {
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(s.path)
                }
                Some(s) => cache_dir.join(s.repo.replace('/', "__")).join(s.revision),
                None => PathBuf::from("."),
            },
        };
        let read = |f: &str| -> Vec<u8> {
            std::fs::read(dir.join(f)).unwrap_or_else(|e| {
                eprintln!(
                    "bib2boolsearch: cannot read {}: {} (the Rust CLI does not download models: use --model-dir, \
                     or run the Python CLI once to fill the cache)",
                    dir.join(f).display(),
                    e
                );
                exit(1)
            })
        };
        if spec.is_none() {
            eprintln!("bib2boolsearch: unknown model '{}'", name);
            exit(1);
        }
        match load_model(name, &read("tokenizer.json"), &read("model.safetensors")) {
            Ok(m) => models.push(m),
            Err(e) => {
                eprintln!("bib2boolsearch: {}", e);
                exit(1)
            }
        }
    }
    let ins = read_inputs();
    let out = match run_pipeline(&ins, &mut models, &params) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("bib2boolsearch: {}", e);
            exit(1)
        }
    };
    let write = |path: &Option<String>, data: &str| {
        if let Some(p) = path {
            if let Err(e) = std::fs::write(p, data) {
                eprintln!("bib2boolsearch: cannot write {}: {}", p, e);
                exit(1)
            }
        }
    };
    write(&report, &out.report_json);
    write(&bib_out, &out.bib);
    write(&zotero_js, &out.zotero_js);
    let r = &out.report;
    println!("{}", r["query"][format.as_str()].as_str().unwrap());
    let sha = r["query_sha256"].as_str().unwrap();
    eprintln!(
        "# seed recall {}/{}  blocks={}  candidates={}  sha256={}",
        r["verification"]["matched"],
        r["verification"]["total"],
        r["blocks"].as_array().unwrap().len(),
        r["candidates"].as_array().unwrap().len(),
        &sha[..16]
    );
}
