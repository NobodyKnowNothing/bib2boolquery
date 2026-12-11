"""Leakage-free concept split of the benchmark thesauri (70% train / 30% held-out test).

  python split_thesauri.py GROUPS.json OUT_SPLIT.json [--test-exclude OUT_EXCLUDE.json] [--test-frac 0.30] [--seed 42]

Concepts sharing any S-stemmed label key (even across different thesauri) are grouped via
Union-Find and assigned together so zero stem keys overlap between train and test.
Any component touching complexity_groups.json is forced into TEST so complexity_groups
remains 100% zero-shot.
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import bib2boolsearch as B  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def stem_key(s):
    return " ".join(sorted(B.s_stem(t) for t in re.split(r"[^0-9a-z]+", B.lower_str(s)) if t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups")
    ap.add_argument("out")
    ap.add_argument("--test-exclude", default="")
    ap.add_argument("--test-frac", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    with open(a.groups, encoding="utf-8") as fh:
        G = json.load(fh)
    comp_path = os.path.join(HERE, "complexity_groups.json")
    with open(comp_path, encoding="utf-8") as fh:
        comp = json.load(fh)
    comp_stems = {stem_key(lab) for g in comp for lab in g if stem_key(lab)}

    concepts = []  # (th_name, labels, stem_set)
    for th_name, gs in G.items():
        for g in gs:
            sks = {stem_key(lab) for lab in g if stem_key(lab)}
            concepts.append((th_name, g, sks))

    n = len(concepts)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    by_stem = defaultdict(list)
    for i, (_, _, sks) in enumerate(concepts):
        for sk in sks:
            by_stem[sk].append(i)
    for idxs in by_stem.values():
        first = idxs[0]
        for x in idxs[1:]:
            union(first, x)

    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    forced_test = set()
    by_primary = defaultdict(list)
    for root, members in sorted(comps.items()):
        all_sks = set().union(*(concepts[i][2] for i in members))
        if all_sks & comp_stems:
            forced_test.add(root)
            continue
        # Primary thesaurus for stratification (prefer multi-stem concepts if any)
        th_counts = Counter(concepts[i][0] for i in members)
        primary = sorted(th_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        has_syn = any(len(concepts[i][2]) > 1 for i in members)
        by_primary[(primary, has_syn)].append(root)

    rng = random.Random(a.seed)
    test_roots = set(forced_test)
    train_roots = set()
    for key in sorted(by_primary):
        roots = list(by_primary[key])
        rng.shuffle(roots)
        n_test = int(round(a.test_frac * len(roots)))
        test_roots.update(roots[:n_test])
        train_roots.update(roots[n_test:])

    train_groups = {th: [] for th in G}
    test_groups = {th: [] for th in G}
    all_candidates = {}
    for th, gs in G.items():
        seen = {}
        for g in gs:
            for lab in g:
                k = B.lower_str(lab)
                if k not in seen:
                    seen[k] = lab
        all_candidates[th] = list(seen.values())

    for root, members in comps.items():
        dst = test_groups if root in test_roots else train_groups
        for i in members:
            th, g, _ = concepts[i]
            dst[th].append(g)

    train_stems = {stem_key(lab) for gs in train_groups.values() for g in gs for lab in g if stem_key(lab)}
    test_stems = {stem_key(lab) for gs in test_groups.values() for g in gs for lab in g if stem_key(lab)}
    assert not (train_stems & test_stems), f"leakage between train and test: {len(train_stems & test_stems)}"
    assert not (train_stems & comp_stems), f"leakage with complexity: {len(train_stems & comp_stems)}"

    stats = {}
    for th in G:
        tr_syn = sum(len({stem_key(x) for x in g if stem_key(x)}) > 1 for g in train_groups[th])
        te_syn = sum(len({stem_key(x) for x in g if stem_key(x)}) > 1 for g in test_groups[th])
        stats[th] = {
            "total_concepts": len(G[th]),
            "candidates": len(all_candidates[th]),
            "train_concepts": len(train_groups[th]),
            "train_syn_concepts": tr_syn,
            "test_concepts": len(test_groups[th]),
            "test_syn_concepts": te_syn,
        }
        print(f"{th}: train={len(train_groups[th])} ({tr_syn} syn), "
              f"test={len(test_groups[th])} ({te_syn} syn), cands={len(all_candidates[th])}", file=sys.stderr)

    out_obj = {
        "train_groups": train_groups,
        "test_groups": test_groups,
        "all_candidates": all_candidates,
        "stats": stats,
        "seed": a.seed,
        "test_frac": a.test_frac,
        "forced_complexity_components": len(forced_test),
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out_obj, fh, ensure_ascii=False)
    if a.test_exclude:
        excl = [g for gs in test_groups.values() for g in gs] + comp
        with open(a.test_exclude, "w", encoding="utf-8") as fh:
            json.dump(excl, fh, ensure_ascii=False)


if __name__ == "__main__":
    main()
