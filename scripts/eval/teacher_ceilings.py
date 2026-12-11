"""Measure raw Hugging Face transformer ceilings on the thesaurus synonym benchmarks.

  python teacher_ceilings.py GROUPS.json MODEL_ID [MODEL_ID ...] [--split-test SPLIT.json]
      [--biomed BIOMED_GROUPS.json] [--json-out OUT.json] [--max-length 32] [--batch 512]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from thesaurus_benchmark import load_sets, ranks, scores  # noqa: E402


def encode_labels(model, tok, labels, device, maxlen=32, bs=512):
    order = np.argsort([len(t) for t in labels], kind="stable")
    X = np.zeros((len(labels), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for b in range(0, len(labels), bs):
            idx = order[b:b + bs]
            enc = tok([labels[i] for i in idx], padding=True, truncation=True, max_length=maxlen,
                      return_tensors="pt")
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            h = model(**enc).last_hidden_state[:, 0].float()
            h = torch.nn.functional.normalize(h, dim=1)
            X[idx] = h.cpu().numpy()
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--split-test", default="")
    ap.add_argument("--biomed", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--max-length", type=int, default=32)
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sets = load_sets(a.groups, split_path=a.split_test or None, biomed_path=a.biomed or None)

    core_names = [n for n in sets if not n.startswith("MeSH C ") and not n.startswith("MeSH E+G ")]
    all_names = list(sets)
    res = {}

    for mid in a.models:
        print(f"Loading teacher {mid} on {device}...", file=sys.stderr, flush=True)
        tok = AutoTokenizer.from_pretrained(mid, use_fast=True)
        model = AutoModel.from_pretrained(mid, torch_dtype=dtype).to(device).eval()
        for sname, (labels, kid, queries) in sets.items():
            qi = np.array([q[0] for q in queries])
            X = encode_labels(model, tok, labels, device, maxlen=a.max_length, bs=a.batch)
            R = ranks(X[qi] @ X.T, qi, kid)
            res[(sname, mid)] = scores(R, queries)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("MRR / recall@10 (Transformer Teacher Ceilings)\n")
    print("| teacher | " + " | ".join(n.split(" (")[0] for n in all_names) + " | core mean (6) |")
    print("|---" * (len(all_names) + 2) + "|")
    json_out = {"mode": "split_test" if a.split_test else "full", "sets": all_names, "core_sets": core_names, "models": {}}
    for r in a.models:
        v = [res[(n, r)] for n in all_names]
        vc = [res[(n, r)] for n in core_names]
        cm_mrr, cm_r10 = float(np.mean([x for x, _ in vc])), float(np.mean([y for _, y in vc]))
        print(f"| {r} | " + " | ".join(f"{x:.3f} / {y:.2f}" for x, y in v) +
              f" | {cm_mrr:.3f} / {cm_r10:.2f} |")
        json_out["models"][r] = {
            "per_set": {n: {"mrr": round(res[(n, r)][0], 6), "r10": round(res[(n, r)][1], 6)} for n in all_names},
            "core_mean_mrr": round(cm_mrr, 6),
            "core_mean_r10": round(cm_r10, 6),
        }
    if a.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(json_out, fh, indent=2)


if __name__ == "__main__":
    main()
