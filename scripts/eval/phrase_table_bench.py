"""Prototype pinned precomputed transformer phrase lookup table (Option 2 in Step 6).

  python phrase_table_bench.py TEXTS.json FEATS_DIR STATIC_MODEL SEARCH_TOPICS.json
      [--groups GROUPS.json] [--json-out OUT.json]

Builds exact SHA-256-verified lookup tables of offline large-teacher phrase embeddings
(500k and all phrases; 128d int8, 256d int8, 256d fp16) in the same PCA space as the
static scholar fallback. Measures disk/compressed sizes, phrase coverage on examples/*.bib
and the 24-review search benchmark, and Hybrid Search Recall (table hit -> exact teacher
vector; miss -> static fallback).
"""
import argparse
import gzip
import hashlib
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import bib2boolsearch as B  # noqa: E402
from common import load_model  # noqa: E402
from search_benchmark import bibtex, split as split_refs  # noqa: E402


class HybridPhraseModel:
    """Drop-in StaticModel wrapper: looks up normalized phrase in a pinned precomputed
    teacher table first, and falls back to static `scholar` in the same PCA space."""
    def __init__(self, name, phrase_map, table_vecs, fallback_static):
        self.name = name
        self.spec = {"repo": "pinned-phrase-table", "revision": "local", "role": "hybrid"}
        self.repo = "pinned-phrase-table"
        self.revision = "local"
        self.role = "hybrid"
        self.vocab = fallback_static.vocab
        self.base_vocab = fallback_static.base_vocab
        self.rows = getattr(fallback_static, "rows", len(fallback_static.vocab))
        self.dim = fallback_static.dim
        self.phrase_map = phrase_map
        self.table_vecs = table_vecs
        self.fallback = fallback_static
        self.cache = {}
        self.hits = 0
        self.misses = 0

    def normalize(self, text):
        return self.fallback.normalize(text)

    def embed(self, text):
        v = self.cache.get(text)
        if v is not None:
            return v
        key = B.lower_str(text).strip()
        idx = self.phrase_map.get(key)
        if idx is not None:
            self.hits += 1
            v = B.quantize_unit(self.table_vecs[idx].astype(np.float64))
        else:
            self.misses += 1
            v = self.fallback.embed(text)
        self.cache[text] = v
        return v


def project_pca(Y, dim, seed=0):
    Y = Y.astype(np.float32)
    Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed)
    samp = Y[rng.choice(len(Y), min(200000, len(Y)), replace=False)].astype(np.float64)
    mu = samp.mean(0)
    ev, V = np.linalg.eigh(np.cov((samp - mu).T))
    V = V[:, ::-1][:, :dim]
    out = np.empty((len(Y), dim), np.float32)
    for b in range(0, len(Y), 65536):
        Z = (Y[b:b + 65536].astype(np.float64) - mu) @ V
        out[b:b + 65536] = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    return out


def measure_table_size(phrases, vecs, dtype_tag):
    text_bytes = ("\n".join(phrases)).encode("utf-8")
    if dtype_tag == "int8":
        amax = np.max(np.abs(vecs), axis=1, keepdims=True)
        q = np.clip(np.rint(vecs / np.maximum(amax, 1e-12) * 127.0), -127, 127).astype(np.int8)
        raw = text_bytes + b"\0" + q.tobytes() + amax.astype(np.float16).tobytes()
    else:
        raw = text_bytes + b"\0" + vecs.astype(np.float16).tobytes()
    gz = gzip.compress(raw, compresslevel=6)
    return {
        "rows": len(phrases),
        "dim": int(vecs.shape[1]),
        "dtype": dtype_tag,
        "raw_mb": round(len(raw) / (1024 * 1024), 2),
        "gzip_mb": round(len(gz) / (1024 * 1024), 2),
        "sha256_prefix": hashlib.sha256(raw).hexdigest()[:16],
    }


def extract_terms(bib_items):
    docs = []
    w = []
    for src, txt in bib_items:
        for idx, e in enumerate(B.parse_bibtex(txt, w)):
            d = B.Doc(idx, e, src)
            if d.title or d.abstract:
                docs.append(d)
    nodes = B.extract_candidates(docs, B.DEFAULT_PARAMS, w)
    return [nd.display() for nd in nodes.values()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts")
    ap.add_argument("feats")
    ap.add_argument("static_model")
    ap.add_argument("search_topics")
    ap.add_argument("--dual-feats", default="")
    ap.add_argument("--groups", default="")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    with open(a.texts, encoding="utf-8") as fh:
        phrases = json.load(fh)["phrases"]
    P = np.load(os.path.join(a.feats, "phrases.npy"))[:len(phrases)].astype(np.float32)
    P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    if a.dual_feats:
        P2 = np.load(os.path.join(a.dual_feats, "phrases.npy"))[:len(phrases)].astype(np.float32)
        P2 /= np.maximum(np.linalg.norm(P2, axis=1, keepdims=True), 1e-12)
        P = np.concatenate([P, P2], axis=1)
        del P2
    static_m = load_model(a.static_model)

    p256 = project_pca(P, 256)
    p128 = p256[:, :128]
    p128 = p128 / np.maximum(np.linalg.norm(p128, axis=1, keepdims=True), 1e-12)

    configs = [
        ("500k_128d_int8", 500000, p128[:500000], "int8"),
        ("500k_256d_int8", 500000, p256[:500000], "int8"),
        ("500k_256d_fp16", 500000, p256[:500000], "fp16"),
        (f"all_{len(phrases)//1000}k_128d_int8", len(phrases), p128, "int8"),
        (f"all_{len(phrases)//1000}k_256d_int8", len(phrases), p256, "int8"),
        (f"all_{len(phrases)//1000}k_256d_fp16", len(phrases), p256, "fp16"),
    ]
    sizes = [measure_table_size(phrases[:n], vecs, dt) | {"name": nm} for nm, n, vecs, dt in configs]

    phrase_map_all = {p: i for i, p in enumerate(phrases)}
    phrase_map_500k = {p: i for i, p in enumerate(phrases[:500000])}

    # Measure candidate hit rate on examples/*.bib
    ex_cov = {}
    ex_dir = os.path.join(ROOT, "examples")
    for fn in sorted(os.listdir(ex_dir)):
        if not fn.endswith(".bib"):
            continue
        terms = extract_terms([(fn, B.read_text(os.path.join(ex_dir, fn)))])
        lows = [B.lower_str(t) for t in terms]
        ex_cov[fn] = {
            "n_terms": len(lows),
            "hit_500k": round(sum(t in phrase_map_500k for t in lows) / max(1, len(lows)), 4),
            "hit_all": round(sum(t in phrase_map_all for t in lows) / max(1, len(lows)), 4),
        }

    # Measure candidate hit rate & Hybrid Search Recall on 24-review search benchmark
    with open(a.search_topics, encoding="utf-8") as fh:
        topics = json.load(fh)
    hyb_all = HybridPhraseModel("hybrid_all", phrase_map_all, p256, static_m)
    sr_s, hr_s, sr_h, hr_h = [], [], [], []
    per_topic_hits = []
    for key, t in topics.items():
        seeds, held = split_refs(t["relevant"])
        bib = bibtex(seeds)
        static_m.cache = {}
        rep_s, _, _ = B.run_pipeline([("seeds.bib", bib)], [static_m], {})
        sr_s.append(rep_s["verification"]["seed_recall"])
        hr_s.append(B.verify_terms([("held.bib", bibtex(held))], [b["terms"] for b in rep_s["blocks"]])["verification"]["seed_recall"])

        hyb_all.cache = {}
        h0, m0 = hyb_all.hits, hyb_all.misses
        rep_h, _, _ = B.run_pipeline([("seeds.bib", bib)], [hyb_all], {})
        dh, dm = hyb_all.hits - h0, hyb_all.misses - m0
        per_topic_hits.append(dh / max(1, dh + dm))
        sr_h.append(rep_h["verification"]["seed_recall"])
        hr_h.append(B.verify_terms([("held.bib", bibtex(held))], [b["terms"] for b in rep_h["blocks"]])["verification"]["seed_recall"])

    out = {
        "table_sizes": sizes,
        "examples_coverage": ex_cov,
        "search_benchmark": {
            "mean_term_hit_rate_24_reviews": round(statistics.mean(per_topic_hits), 4),
            "static_seed_recall": round(statistics.mean(sr_s), 4),
            "static_held_recall": round(statistics.mean(hr_s), 4),
            "hybrid_seed_recall": round(statistics.mean(sr_h), 4),
            "hybrid_held_recall": round(statistics.mean(hr_h), 4),
        },
    }
    print(json.dumps(out, indent=2), flush=True)
    if a.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
