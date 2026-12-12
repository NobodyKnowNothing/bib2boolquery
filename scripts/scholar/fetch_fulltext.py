"""Fetch and chunk ungated full-text / book-like corpora for Law, Philosophy, History, Humanities.

  python fetch_fulltext.py OUT.jsonl [--per-domain 50000] [--seed 20261211]

Sources (all public, gated=False on Hugging Face):
  - EU & US Law: pile-of-law/pile-of-law (eurlex, federal_register, scotus_oral)
                 + common-pile/caselaw_access_project_filtered
  - Academic Books (History, Classics, Humanities, Social Sciences, Law): common-pile/doab_filtered
  - Philosophy: timaeus/pile-philpapers
  - History / Classics / Pre-1929 Books: common-pile/pre_1929_books_filtered

Long texts are split into ~180-240 word abstract-sized passages (up to 12 evenly spaced chunks per book)
so document-frequency statistics match scholarly abstracts.
"""
import argparse
import gzip
import html
import json
import lzma
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

EN = set("the of and in to a is for that with on as are this by we be was were from an which these their our "
         "or at it".split())
EN_WORD_RE = re.compile(r"[a-z]+")
TAG_RE = re.compile(r"<[^>]+>")
MD_RE = re.compile(r"[#*`_~]{2,}")
WS_RE = re.compile(r"\s+")


def clean_passage(s):
    if not s:
        return ""
    if "<" in s or "&" in s:
        s = TAG_RE.sub(" ", html.unescape(s))
    s = MD_RE.sub(" ", s)
    return WS_RE.sub(" ", s).strip()


def is_clean_english(text):
    if len(text) < 200:
        return False
    alpha = sum(c.isalpha() or c == " " for c in text)
    if alpha < 0.78 * len(text):
        return False
    low = EN_WORD_RE.findall(text.lower())
    return len(low) >= 40 and sum(w in EN for w in low) >= 0.22 * len(low)


def chunk_text(text, chunk_words=200, max_chunks=12):
    words = text.split()
    if len(words) < 50:
        return []
    chunks = []
    for i in range(0, len(words), chunk_words):
        part = words[i:i + chunk_words]
        if len(part) >= 50:
            chunks.append(" ".join(part))
    if len(chunks) > max_chunks:
        step = len(chunks) / max_chunks
        chunks = [chunks[int(j * step)] for j in range(max_chunks)]
    return chunks


def emit_text(text, doc_id, field, subfield, fo, counts, target, rng):
    if counts[subfield] >= target:
        return True
    cleaned = clean_passage(text)
    chunks = chunk_text(cleaned)
    rng.shuffle(chunks)
    for k, ch in enumerate(chunks):
        if counts[subfield] >= target:
            return True
        if not is_clean_english(ch):
            continue
        rec = {
            "id": f"ft:{subfield}:{doc_id}:{k}",
            "title": "",
            "abstract": ch,
            "year": None,
            "field": field,
            "subfield": subfield,
            "topic": "fulltext",
        }
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[subfield] += 1
    return counts[subfield] >= target


def process_gz_dolma(repo, prefix, field, subfield, target, fo, counts, tmp_dir, rng, max_files=6):
    api = HfApi()
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset")
                   if f.startswith(prefix) and f.endswith(".json.gz"))
    rng.shuffle(files)
    for fn in files[:max_files]:
        if counts[subfield] >= target:
            break
        lp = hf_hub_download(repo, fn, repo_type="dataset", local_dir=tmp_dir)
        try:
            with gzip.open(lp, "rt", encoding="utf-8", errors="ignore") as gz:
                for idx, line in enumerate(gz):
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    txt = obj.get("text") or obj.get("content") or ""
                    if emit_text(txt, obj.get("id") or f"{fn}:{idx}", field, subfield, fo, counts, target, rng):
                        break
        finally:
            if os.path.exists(lp):
                os.remove(lp)
        print(f"  {subfield} ({fn}): {counts[subfield]}/{target}", file=sys.stderr, flush=True)


def process_pile_of_law(files, field, subfield, target, fo, counts, tmp_dir, rng):
    per_file = max(1, (target + len(files) - 1) // len(files))
    for i_f, fn in enumerate(files):
        if counts[subfield] >= target:
            break
        sub_target = min(target, counts[subfield] + per_file)
        lp = hf_hub_download("pile-of-law/pile-of-law", fn, repo_type="dataset", local_dir=tmp_dir)
        try:
            with lzma.open(lp, "rt", encoding="utf-8", errors="ignore") as xz:
                for idx, line in enumerate(xz):
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    txt = obj.get("text") or obj.get("content") or ""
                    if emit_text(txt, f"{os.path.basename(fn)}:{idx}", field, subfield, fo, counts, sub_target, rng):
                        break
        finally:
            if os.path.exists(lp):
                os.remove(lp)
        print(f"  {subfield} ({fn}): {counts[subfield]}/{target}", file=sys.stderr, flush=True)


def process_philpapers(field, subfield, target, fo, counts, tmp_dir, rng):
    api = HfApi()
    files = sorted(f for f in api.list_repo_files("timaeus/pile-philpapers", repo_type="dataset")
                   if f.endswith(".parquet"))
    rng.shuffle(files)
    for fn in files:
        if counts[subfield] >= target:
            break
        lp = hf_hub_download("timaeus/pile-philpapers", fn, repo_type="dataset", local_dir=tmp_dir)
        try:
            pf = pq.ParquetFile(lp)
            for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
                texts = batch.to_pydict()["text"]
                for idx, txt in enumerate(texts):
                    if emit_text(txt, f"{os.path.basename(fn)}:{idx}", field, subfield, fo, counts, target, rng):
                        break
                if counts[subfield] >= target:
                    break
        finally:
            if os.path.exists(lp):
                os.remove(lp)
        print(f"  {subfield} ({fn}): {counts[subfield]}/{target}", file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--per-domain", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "_tmp_ft")
    os.makedirs(tmp_dir, exist_ok=True)
    rng = random.Random(a.seed)
    counts = Counter()
    t0 = time.time()

    tasks = [
        (0, process_pile_of_law, (
            [
                "data/train.eurlex.jsonl.xz",
                "data/train.echr.jsonl.xz",
                "data/train.euro_parl.jsonl.xz",
                "data/train.constitutions.jsonl.xz",
                "data/train.scotus_oral.jsonl.xz",
                "data/train.federal_register.jsonl.xz",
            ],
            "Social Sciences", "Law (fulltext)", int(a.per_domain * 0.7),
        )),
        (1, process_gz_dolma, (
            "common-pile/caselaw_access_project_filtered", "CAP-Dolma-",
            "Social Sciences", "Caselaw (fulltext)", int(a.per_domain * 0.5), 2,
        )),
        (2, process_gz_dolma, (
            "common-pile/doab_filtered", "doab-",
            "Arts and Humanities", "Academic Books DOAB (fulltext)", int(a.per_domain * 1.2), 3,
        )),
        (3, process_philpapers, (
            "Arts and Humanities", "Philosophy PhilPapers (fulltext)", int(a.per_domain * 0.8),
        )),
        (4, process_gz_dolma, (
            "common-pile/pre_1929_books_filtered", "public_library_1929_dolma-",
            "Arts and Humanities", "Historical Books Pre-1929 (fulltext)", int(a.per_domain * 0.8), 3,
        )),
    ]

    def _run_domain(idx, fn, fixed_args):
        part_path = os.path.join(tmp_dir, f"part_{idx}.jsonl")
        local_tmp = os.path.join(tmp_dir, f"dl_{idx}")
        os.makedirs(local_tmp, exist_ok=True)
        local_counts = Counter()
        local_rng = random.Random(a.seed + idx)
        with open(part_path, "w", encoding="utf-8") as pfo:
            if fn is process_gz_dolma:
                repo, prefix, field, subfield, target, max_files = fixed_args
                fn(repo, prefix, field, subfield, target, pfo, local_counts, local_tmp, local_rng, max_files=max_files)
            else:
                fn(*fixed_args, pfo, local_counts, local_tmp, local_rng)
        return part_path, local_counts

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda t: _run_domain(*t), tasks))

    with open(a.out, "w", encoding="utf-8") as fo:
        for part_path, local_counts in results:
            counts.update(local_counts)
            with open(part_path, encoding="utf-8") as pfi:
                for line in pfi:
                    fo.write(line)

    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)
    total = sum(counts.values())
    stats_path = os.path.splitext(a.out)[0] + "_stats.json"
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump({"total": total, "by_source": dict(counts)}, fh, indent=2)
    print(f"Wrote {total} full-text passages in {time.time() - t0:.0f}s: {dict(counts)}", file=sys.stderr)


if __name__ == "__main__":
    main()
