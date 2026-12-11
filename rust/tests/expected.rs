//! The Rust pipeline must reproduce the committed expected outputs (produced by
//! the Python reference implementation) byte for byte.

use bib2boolsearch::{decode_text, run_pipeline, Params};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn check(input: &str, name: &str) {
    let path = root().join(input);
    let text = decode_text(&std::fs::read(&path).unwrap());
    let base = path.file_name().unwrap().to_string_lossy().into_owned();
    let out = run_pipeline(&[(base, text)], &mut [], &Params::default()).unwrap();
    let exp = |ext: &str| std::fs::read_to_string(root().join(format!("tests/expected/{}.nomodels.{}", name, ext))).unwrap();
    assert_eq!(out.report_json, exp("json"), "{}: report", name);
    assert_eq!(out.bib, exp("bib"), "{}: augmented BibTeX", name);
    assert_eq!(out.zotero_js, exp("js"), "{}: Zotero script", name);
}

#[test]
fn edge_cases_match_reference() {
    check("tests/fixtures/edge_cases.bib", "edge_cases");
}

#[test]
fn llm_screening_matches_reference() {
    check("examples/llm_screening.bib", "llm_screening");
}

#[test]
fn deterministic_and_empty_input() {
    let out = run_pipeline(&[("e.bib".into(), String::new())], &mut [], &Params::default()).unwrap();
    assert_eq!(out.report["corpus"]["documents"], 0);
    assert_eq!(out.report["query"]["generic"], "");
    let a = run_pipeline(&[("x.bib".into(), "@article{a, title={Graph neural networks}}".into())], &mut [], &Params::default()).unwrap();
    let b = run_pipeline(&[("x.bib".into(), "@article{a, title={Graph neural networks}}".into())], &mut [], &Params::default()).unwrap();
    assert_eq!(a.report_json, b.report_json);
}

#[test]
fn params_are_validated() {
    let mut p = Params::default();
    p.set_str("min_cluster_size", "1").unwrap();
    assert!(run_pipeline(&[], &mut [], &p).is_err());
    assert!(Params::default().set_str("nope", "1").is_err());
}
