//! The `scholar` model ships with the repository (models/scholar): load it from
//! the checkout and check its general-English vocabulary boundary.

use bib2boolsearch::model::{find_spec, is_rare_word};
use bib2boolsearch::{load_model, DEFAULT_MODELS, MODEL_REGISTRY};
use std::path::PathBuf;

#[test]
fn registry_is_consistent() {
    for name in DEFAULT_MODELS.iter() {
        assert!(find_spec(name).is_some(), "{}", name);
    }
    let mut names: Vec<_> = MODEL_REGISTRY.iter().map(|m| m.name).collect();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), MODEL_REGISTRY.len());
}

#[test]
fn scholar_loads_from_the_checkout() {
    let spec = find_spec("scholar").unwrap();
    assert_eq!(
        spec.file_url("model.safetensors"),
        "https://raw.githubusercontent.com/NobodyKnowNothing/bib2boolsearch/main/models/scholar/model.safetensors"
    );
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join(spec.path);
    let m = load_model("scholar", &std::fs::read(dir.join("tokenizer.json")).unwrap(),
                       &std::fs::read(dir.join("model.safetensors")).unwrap()).unwrap();
    assert_eq!(m.base_vocab, 30522);
    assert!(m.vocab.len() as i64 > m.base_vocab);
    for w in ["resilience", "hegemony", "epistemology", "homeostasis", "gentrification"] {
        assert!(m.vocab[w] >= m.base_vocab, "{}", w);
        assert_eq!(m.token_ids(w).len(), 1, "{}", w);
    }
    let models = vec![m];
    assert!(is_rare_word("resilience", &models));
    assert!(!is_rare_word("network", &models));
    assert!(!is_rare_word("2024", &models));
}
