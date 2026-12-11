"""Synonym-retrieval benchmark for the embedding models.

  python thesaurus_benchmark.py GROUPS.json MODEL [MODEL ...] [--fuse a+b+c ...]
      [--split-test SPLIT.json] [--biomed BIOMED_GROUPS.json] [--json-out OUT.json]

MODEL is a registry name (science, biomed, general, scholar) or NAME=DIR.  GROUPS.json comes
from fetch_thesauri.py; complexity_groups.json (50 hand-made OR-sets of complex-systems terms)
is added as a sixth set.

With --split-test SPLIT.json, queries come strictly from the unseen 30% held-out test concepts
in SPLIT.json while ranking against the FULL thesaurus candidate pool (2,000-14,000 labels).
"""
import argparse
import json
import os
import random
import re
import sys

import numpy as np

from common import B, load_model

HERE = os.path.dirname(os.path.abspath(__file__))


def stem_key(s):
    return " ".join(sorted(B.s_stem(t) for t in re.split(r"[^0-9a-z]+", B.lower_str(s)) if t))


def embed(m, texts):
    X = np.zeros((len(texts), m.dim))
    for i, t in enumerate(texts):
        ids = m.token_ids(t)
        if ids:
            X[i] = m.E[ids].sum(0)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n


def build_set(groups, all_cands=None, max_queries=2500, seed=0):
    labels, idx, members = [], {}, []
    if all_cands:
        for lab in all_cands:
            k = B.lower_str(lab)
            if k not in idx:
                idx[k] = len(labels)
                labels.append(lab)
                members.append(set())
    for g in groups:
        ids = []
        for lab in g:
            k = B.lower_str(lab)
            if k not in idx:
                idx[k] = len(labels)
                labels.append(lab)
                members.append(set())
            ids.append(idx[k])
        for i in ids:
            members[i].update(ids)
    keys = [stem_key(lab) for lab in labels]
    kid = {k: n for n, k in enumerate(sorted(set(keys)))}
    kid = np.array([kid[k] for k in keys])
    queries = [(i, [j for j in members[i] if j != i and keys[j] != keys[i]]) for i in range(len(labels))]
    queries = [q for q in queries if q[1]]
    random.Random(seed).shuffle(queries)
    return labels, kid, queries[:max_queries]


def load_sets(path, split_path=None, biomed_path=None, max_queries=2500, seed=0):
    sets = {}
    if split_path:
        with open(split_path, encoding="utf-8") as fh:
            sp = json.load(fh)
        for name, groups in sp["test_groups"].items():
            sets[name] = build_set(groups, sp["all_candidates"][name], max_queries=max_queries, seed=seed)
    else:
        with open(path, encoding="utf-8") as fh:
            G = json.load(fh)
        for name, groups in G.items():
            sets[name] = build_set(groups, None, max_queries=max_queries, seed=seed)
    with open(os.path.join(HERE, "complexity_groups.json"), encoding="utf-8") as fh:
        sets["Complexity science (hand-made OR-sets)"] = build_set(json.load(fh), None, max_queries=max_queries, seed=seed)
    if biomed_path:
        with open(biomed_path, encoding="utf-8") as fh:
            BG = json.load(fh)
        for name, groups in BG.items():
            sets[name] = build_set(groups, None, max_queries=max_queries, seed=seed)
    return sets


def ranks(S, qi, kid):
    """Rank (1 = best) of every candidate per query; the query's own variants get inf."""
    S = S.copy()
    S[kid[None, :] == kid[qi][:, None]] = -np.inf
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty_like(S)
    np.put_along_axis(R, order, np.broadcast_to(np.arange(1, S.shape[1] + 1, dtype=float), S.shape), axis=1)
    R[S == -np.inf] = np.inf
    return R


def scores(R, queries):
    best = np.array([min(R[r][j] for j in tg) for r, (_, tg) in enumerate(queries)])
    return float(np.mean(1.0 / best)), float(np.mean(best <= 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--fuse", action="append", default=[])
    ap.add_argument("--split-test", default="")
    ap.add_argument("--biomed", default="")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    models = {}
    for arg in a.models:
        m = load_model(arg)
        models[m.name] = m
    sets = load_sets(a.groups, split_path=a.split_test or None, biomed_path=a.biomed or None)
    rows = list(models) + a.fuse
    res = {}
    for sname, (labels, kid, queries) in sets.items():
        qi = np.array([q[0] for q in queries])
        Rs = {}
        for name, m in models.items():
            X = embed(m, labels)
            Rs[name] = ranks(X[qi] @ X.T, qi, kid)
            res[(sname, name)] = scores(Rs[name], queries)
        for fu in a.fuse:
            Fz = sum(1.0 / (10.0 + Rs[n]) for n in fu.split("+"))
            res[(sname, fu)] = scores(ranks(Fz, qi, kid), queries)
        print(f"{sname}: {len(labels)} labels, {len(queries)} queries", file=sys.stderr, flush=True)

    # Primary 6 sets (5 thesauri + Complexity) for the core mean, plus biomed if present
    core_names = [n for n in sets if not n.startswith("MeSH C ") and not n.startswith("MeSH E+G ")]
    all_names = list(sets)
    print("MRR / recall@10\n")
    print("| model | " + " | ".join(n.split(" (")[0] for n in all_names) + " | core mean (6) |")
    print("|---" * (len(all_names) + 2) + "|")
    json_out = {"mode": "split_test" if a.split_test else "full", "sets": all_names, "core_sets": core_names, "models": {}}
    for r in rows:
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
