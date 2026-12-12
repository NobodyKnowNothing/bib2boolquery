"""Two-stage reranking benchmark: static Stage-1 retrieval + transformer Stage-2 reranking,
plus 24-review end-to-end pipeline comparison with transformer term embeddings.

  python rerank_benchmark.py GROUPS.json STATIC_MODEL [--split-test SPLIT.json]
      [--biomed BIOMED.json] [--search-topics TOPICS.json] [--json-out OUT.json]
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import bib2boolsearch as B  # noqa: E402
from common import load_model  # noqa: E402
from search_benchmark import bibtex, split as split_refs  # noqa: E402
from thesaurus_benchmark import embed as static_embed, load_sets, ranks, scores  # noqa: E402


def encode_hf(model, tok, texts, device, maxlen=32, bs=512):
    order = np.argsort([len(t) for t in texts], kind="stable")
    X = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for b in range(0, len(texts), bs):
            idx = order[b:b + bs]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=maxlen,
                      return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            h = model(**enc).last_hidden_state[:, 0].float()
            h = torch.nn.functional.normalize(h, dim=1)
            X[idx] = h.cpu().numpy()
    return X


class TransformerTermModel:
    """Drop-in StaticModel wrapper for bib2boolsearch: preserves vocab/base_vocab for
    rare-word checks and uses a real transformer to embed terms and contexts."""
    def __init__(self, name, model_id, hf_model, hf_tok, device, static_ref):
        self.name = name
        self.spec = {"repo": model_id, "revision": "hf", "role": "transformer"}
        self.repo = model_id
        self.revision = "hf"
        self.role = "transformer"
        self.vocab = static_ref.vocab
        self.base_vocab = static_ref.base_vocab
        self.rows = getattr(static_ref, "rows", len(static_ref.vocab))
        self.dim = hf_model.config.hidden_size
        self.hf_model = hf_model
        self.hf_tok = hf_tok
        self.device = device
        self._static_ref = static_ref
        self.cache = {}

    def normalize(self, text):
        return self._static_ref.normalize(text)

    def embed(self, text):
        v = self.cache.get(text)
        if v is not None:
            return v
        with torch.inference_mode():
            enc = self.hf_tok([text], padding=True, truncation=True, max_length=128, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            h = self.hf_model(**enc).last_hidden_state[:, 0].float()[0].cpu().numpy().astype(np.float64)
        v = B.quantize_unit(h)
        self.cache[text] = v
        return v


def two_stage_ranks(S_static, S_rerank, qi, kid, k, blend=0.0):
    """Retrieve top-K per query from S_static (excluding own variants), rerank those K
    with S_rerank (or blend * S_static + (1 - blend) * S_rerank), put rest behind K."""
    S1 = S_static.copy()
    mask = kid[None, :] == kid[qi][:, None]
    S1[mask] = -np.inf
    n_q, n_c = S1.shape
    R = np.full((n_q, n_c), np.inf, dtype=np.float64)
    for r in range(n_q):
        valid = np.where(~mask[r])[0]
        if len(valid) == 0:
            continue
        order1 = valid[np.argsort(-S1[r, valid], kind="stable")]
        topk = order1[:k]
        rest = order1[k:]
        s2 = S_rerank[r, topk] if blend == 0.0 else (blend * S1[r, topk] + (1.0 - blend) * S_rerank[r, topk])
        order2 = topk[np.argsort(-s2, kind="stable")]
        R[r, order2] = np.arange(1, len(order2) + 1, dtype=np.float64)
        R[r, rest] = np.arange(len(order2) + 1, len(order2) + 1 + len(rest), dtype=np.float64)
    return R


def run_search_eval(topics_path, static_m, extra_models, reranker_id, device):
    with open(topics_path, encoding="utf-8") as fh:
        topics = json.load(fh)
    tok = AutoTokenizer.from_pretrained(reranker_id, use_fast=True)
    hf = AutoModel.from_pretrained(reranker_id, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()
    tm = TransformerTermModel("reranker", reranker_id, hf, tok, device, static_m)

    configs = {
        "static_only": [static_m],
        "default_static": extra_models + [static_m],
        "transformer_only": [tm],
        "default_transformer": extra_models + [tm],
    }
    summary = {}
    for cname, models in configs.items():
        for m in models:
            m.cache = {}
        sr, hr, sb = [], [], 0
        t0 = time.time()
        for key, t in topics.items():
            seeds, held = split_refs(t["relevant"])
            rep, _, _ = B.run_pipeline([("seeds.bib", bibtex(seeds))], models, {})
            blocks = [b["terms"] for b in rep["blocks"]]
            sr.append(rep["verification"]["seed_recall"])
            hr.append(B.verify_terms([("held.bib", bibtex(held))], blocks)["verification"]["seed_recall"])
            sb += int(len(blocks) == 1)
        summary[cname] = {
            "seed_recall": round(statistics.mean(sr), 4),
            "held_recall": round(statistics.mean(hr), 4),
            "single_block": f"{sb}/{len(topics)}",
            "runtime_s": round(time.time() - t0, 2),
        }
    del hf
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups")
    ap.add_argument("static_model")
    ap.add_argument("--split-test", default="")
    ap.add_argument("--biomed", default="")
    ap.add_argument("--search-topics", default="")
    ap.add_argument("--rerankers", nargs="+", default=[
        "BAAI/bge-small-en-v1.5",
        "BAAI/bge-base-en-v1.5",
        "BAAI/bge-large-en-v1.5",
        "mixedbread-ai/mxbai-embed-large-v1",
    ])
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100, 200])
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    static_m = load_model(a.static_model)
    sets = load_sets(a.groups, split_path=a.split_test or None, biomed_path=a.biomed or None)
    core_names = [n for n in sets if not n.startswith("MeSH C ") and not n.startswith("MeSH E+G ")]
    all_names = list(sets)

    static_data = {}
    stage1_recall = {k: {} for k in a.ks}
    static_scores = {}
    for sname, (labels, kid, queries) in sets.items():
        qi = np.array([q[0] for q in queries])
        X = static_embed(static_m, labels)
        S1 = X[qi] @ X.T
        R1 = ranks(S1, qi, kid)
        static_scores[sname] = scores(R1, queries)
        static_data[sname] = (labels, kid, queries, qi, S1)
        best_r = np.array([min(R1[r][j] for j in tg) for r, (_, tg) in enumerate(queries)])
        for k in a.ks:
            stage1_recall[k][sname] = float(np.mean(best_r <= k))

    print("Stage-1 Recall@K Ceilings:", file=sys.stderr)
    for k in a.ks:
        cm = float(np.mean([stage1_recall[k][n] for n in core_names]))
        print(f"  K={k:3d}: core_mean={cm:.3f} | " + " ".join(f"{n.split(' (')[0]}={stage1_recall[k][n]:.3f}" for n in all_names),
              file=sys.stderr, flush=True)

    results = {
        "static_model": static_m.name,
        "mode": "split_test" if a.split_test else "full",
        "sets": all_names,
        "stage1_recall_at_k": stage1_recall,
        "static_baseline": {
            "per_set": {n: {"mrr": round(static_scores[n][0], 6), "r10": round(static_scores[n][1], 6)} for n in all_names},
            "core_mean_mrr": round(float(np.mean([static_scores[n][0] for n in core_names])), 6),
            "core_mean_r10": round(float(np.mean([static_scores[n][1] for n in core_names])), 6),
        },
        "reranked": {},
    }

    rows_print = []
    for mid in a.rerankers:
        print(f"Encoding sets with reranker {mid}...", file=sys.stderr, flush=True)
        tok = AutoTokenizer.from_pretrained(mid, use_fast=True)
        hf = AutoModel.from_pretrained(mid, torch_dtype=dtype).to(device).eval()
        S2_by_set = {}
        for sname, (labels, _, _, qi, _) in static_data.items():
            Xh = encode_hf(hf, tok, labels, device)
            S2_by_set[sname] = Xh[qi] @ Xh.T
        del hf
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for k in a.ks:
            for blend in (0.0, 0.2):
                tag = f"{mid.split('/')[-1]}@K{k}" + ("+blend0.2" if blend > 0 else "")
                per_set = {}
                for sname, (_, kid, queries, qi, S1) in static_data.items():
                    R = two_stage_ranks(S1, S2_by_set[sname], qi, kid, k, blend=blend)
                    mrr, r10 = scores(R, queries)
                    per_set[sname] = {"mrr": round(mrr, 6), "r10": round(r10, 6)}
                cm_mrr = float(np.mean([per_set[n]["mrr"] for n in core_names]))
                cm_r10 = float(np.mean([per_set[n]["r10"] for n in core_names]))
                results["reranked"][tag] = {
                    "per_set": per_set,
                    "core_mean_mrr": round(cm_mrr, 6),
                    "core_mean_r10": round(cm_r10, 6),
                }
                rows_print.append((tag, per_set, cm_mrr, cm_r10))

    print("| method | " + " | ".join(n.split(" (")[0] for n in all_names) + " | core mean (6) |")
    print("|---" * (len(all_names) + 2) + "|")
    sb = results["static_baseline"]
    print(f"| static ({static_m.name}) | " +
          " | ".join(f"{sb['per_set'][n]['mrr']:.3f} / {sb['per_set'][n]['r10']:.2f}" for n in all_names) +
          f" | {sb['core_mean_mrr']:.3f} / {sb['core_mean_r10']:.2f} |")
    for tag, ps, cm_mrr, cm_r10 in rows_print:
        print(f"| {tag} | " +
              " | ".join(f"{ps[n]['mrr']:.3f} / {ps[n]['r10']:.2f}" for n in all_names) +
              f" | {cm_mrr:.3f} / {cm_r10:.2f} |")

    if a.search_topics:
        extra = [load_model("science"), load_model("general")]
        # Use best large reranker (bge-large-en-v1.5 or mxbai) for 24-review pipeline check
        best_mid = a.rerankers[-1]
        print(f"\nRunning 24-review search benchmark with {best_mid}...", file=sys.stderr, flush=True)
        results["search_benchmark"] = run_search_eval(a.search_topics, static_m, extra, best_mid, device)
        print("\n| pipeline | seed recall | held-out recall | single-block | runtime_s |")
        print("|---|---:|---:|---:|---:|")
        for k, v in results["search_benchmark"].items():
            print(f"| {k} | {v['seed_recall']:.2f} | {v['held_recall']:.2f} | {v['single_block']} | {v['runtime_s']:.2f} |")

    if a.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
