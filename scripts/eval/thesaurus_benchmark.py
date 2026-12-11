"""Synonym-retrieval benchmark for the embedding models.

  python thesaurus_benchmark.py GROUPS.json MODEL [MODEL ...] [--fuse a+b+c ...]

MODEL is a registry name (science, biomed, general, scholar) or NAME=DIR.  GROUPS.json comes
from fetch_thesauri.py; complexity_groups.json (50 hand-made OR-sets of complex-systems terms)
is added as a sixth set.

For every label q of a concept with two or more labels, the other labels of that concept are
the targets and all labels of the same thesaurus are the candidates (2,000-14,000 per
thesaurus; at most 2,500 random queries per thesaurus).  Labels that are trivial variants of
q (same set of S-stemmed words: plurals, hyphen vs. space) are masked, as the pipeline merges
those anyway.  Similarity is the cosine of the pipeline's term embeddings (normalised sum of
token vectors, no context).  Reported: MRR of the best-ranked target / recall@10.  --fuse
ranks by reciprocal rank fusion (k = 10) of several models, like the pipeline's ensemble.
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


def load_sets(path, max_queries=2500, seed=0):
    G = json.load(open(path, encoding="utf-8"))
    G["Complexity science (hand-made OR-sets)"] = json.load(open(os.path.join(HERE, "complexity_groups.json")))
    sets = {}
    for name, groups in G.items():
        labels, idx, members = [], {}, []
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
        sets[name] = (labels, kid, queries[:max_queries])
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
    a = ap.parse_args()
    models = {}
    for arg in a.models:
        m = load_model(arg)
        models[m.name] = m
    sets = load_sets(a.groups)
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
    names = list(sets)
    print("MRR / recall@10\n")
    print("| model | " + " | ".join(n.split(" (")[0] for n in names) + " | mean |")
    print("|---" * (len(names) + 2) + "|")
    for r in rows:
        v = [res[(n, r)] for n in names]
        print(f"| {r} | " + " | ".join(f"{x:.3f} / {y:.2f}" for x, y in v) +
              f" | {np.mean([x for x, _ in v]):.3f} / {np.mean([y for _, y in v]):.2f} |")


if __name__ == "__main__":
    main()
