"""Build stratified 195k and balanced 1M OpenAlex corpora from hilbium/openalex-works (CC0).

  python fetch_corpus_hf.py OUT_DIR [--max-shards 150] [--seed 20261211]

Writes:
  OUT_DIR/corpus_195k.jsonl  (matches scripts/scholar/fetch_corpus.py stratification)
  OUT_DIR/corpus_1m.jsonl    (balanced ~1M corpus with boosted Law, Philosophy, Classics, History, SSH)
  OUT_DIR/corpus_stats.json  (field & subfield counts for both corpora)
"""
import argparse
import html
import json
import os
import random
import re
import shutil
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

COMPLEXITY_TOPICS = {
    "T10064", "T11270", "T11810", "T14299", "T11187", "T10244", "T12469", "T13377", "T11252",
    "T12090", "T12592", "T12162", "T11195", "T12659", "T11500", "T10456", "T11152", "T12261",
    "T12643", "T11980", "T10249", "T10591", "T11239", "T12953", "T11137", "T10747",
}
EXTRA_FIELDS = {
    "Social Sciences",
    "Arts and Humanities",
    "Psychology",
    "Economics, Econometrics and Finance",
    "Business, Management and Accounting",
    "Decision Sciences",
}
BOOST_SUBFIELDS = {
    "Law",
    "Philosophy",
    "Classics",
    "History",
    "History and Philosophy of Science",
    "Archeology",
    "Literature and Literary Theory",
    "Linguistics and Language",
    "Political Science and International Relations",
    "Sociology and Political Science",
    "Anthropology",
    "Cultural Studies",
    "Religious Studies",
    "Visual Arts and Performing Arts",
    "Gender Studies",
    "Education",
}
EN = set("the of and in to a is for that with on as are this by we be was were from an which these their our "
         "or at it".split())
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
EN_WORD_RE = re.compile(r"[a-z]+")


def clean_text(s):
    if not s:
        return ""
    if "<" in s or "&" in s:
        s = TAG_RE.sub(" ", html.unescape(s))
    return WS_RE.sub(" ", s).strip()


def is_english_text(text):
    low = EN_WORD_RE.findall(text.lower())
    return len(low) >= 30 and sum(w in EN for w in low) >= 0.20 * len(low)


def fetch_all_subfields():
    subs = {}
    for page in (1, 2):
        url = f"https://api.openalex.org/subfields?per-page=200&page={page}&select=id,display_name,field"
        with urllib.request.urlopen(url, timeout=60) as r:
            for s in json.load(r)["results"]:
                sid = s["id"].split("/")[-1]
                subs[sid] = {
                    "name": s["display_name"],
                    "field": (s.get("field") or {}).get("display_name") or "",
                }
    return subs


def download_shard(shard_name, tmp_dir):
    return hf_hub_download("hilbium/openalex-works", shard_name, repo_type="dataset", local_dir=tmp_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--max-shards", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    tmp_dir = os.path.join(a.out, "_tmp_shards")
    os.makedirs(tmp_dir, exist_ok=True)

    subs_meta = fetch_all_subfields()
    print(f"Loaded {len(subs_meta)} OpenAlex subfields", file=sys.stderr, flush=True)

    # Quotas per subfield & topic
    q195_sub = {sid: (1500 if info["field"] in EXTRA_FIELDS else 500) for sid, info in subs_meta.items()}
    q195_top = {t: 1000 for t in COMPLEXITY_TOPICS}

    q1m_sub = {}
    for sid, info in subs_meta.items():
        if info["name"] in BOOST_SUBFIELDS:
            q1m_sub[sid] = 8000
        elif info["field"] in EXTRA_FIELDS:
            q1m_sub[sid] = 5000
        else:
            q1m_sub[sid] = 2800
    q1m_top = {t: 3000 for t in COMPLEXITY_TOPICS}

    c195_sub, c195_top = Counter(), Counter()
    c1m_sub, c1m_top = Counter(), Counter()
    seen_195, seen_1m = set(), set()
    field_195, field_1m = Counter(), Counter()
    subname_195, subname_1m = Counter(), Counter()

    api = HfApi()
    shards = sorted(f for f in api.list_repo_files("hilbium/openalex-works", repo_type="dataset")
                    if f.endswith(".parquet"))
    rng = random.Random(a.seed)
    rng.shuffle(shards)
    shards = shards[:a.max_shards]

    p195 = os.path.join(a.out, "corpus_195k.jsonl")
    p1m = os.path.join(a.out, "corpus_1m.jsonl")
    cols = ["id", "title", "abstract", "has_abstract", "language", "publication_year",
            "primary_topic", "is_paratext", "is_retracted"]

    t0 = time.time()
    with open(p195, "w", encoding="utf-8") as f195, open(p1m, "w", encoding="utf-8") as f1m:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(download_shard, shards[0], tmp_dir)
            for si, shard in enumerate(shards):
                local_path = fut.result()
                if si + 1 < len(shards):
                    fut = pool.submit(download_shard, shards[si + 1], tmp_dir)
                try:
                    pf = pq.ParquetFile(local_path)
                    for batch in pf.iter_batches(batch_size=65536, columns=cols):
                        mask = pc.and_kleene(
                            pc.and_kleene(
                                pc.equal(pc.fill_null(batch["has_abstract"], False), True),
                                pc.equal(batch["language"], "en"),
                            ),
                            pc.and_kleene(
                                pc.invert(pc.fill_null(batch["is_paratext"], False)),
                                pc.invert(pc.fill_null(batch["is_retracted"], False)),
                            ),
                        )
                        fbatch = batch.filter(mask)
                        if fbatch.num_rows == 0:
                            continue
                        d = fbatch.to_pydict()
                        n_rows = fbatch.num_rows
                        for i in range(n_rows):
                            pt = d["primary_topic"][i]
                            if not pt:
                                continue
                            tid = (pt.get("id") or "").split("/")[-1]
                            sf = pt.get("subfield") or {}
                            fd = pt.get("field") or {}
                            sid = (sf.get("id") or "").split("/")[-1]
                            sname = sf.get("display_name") or ""
                            fname = fd.get("display_name") or ""
                            tname = pt.get("display_name") or ""
                            if not sid:
                                continue

                            need_195_top = tid in q195_top and c195_top[tid] < q195_top[tid]
                            need_195_sub = sid in q195_sub and c195_sub[sid] < q195_sub[sid]
                            need_1m_top = tid in q1m_top and c1m_top[tid] < q1m_top[tid]
                            need_1m_sub = sid in q1m_sub and c1m_sub[sid] < q1m_sub[sid]
                            if not (need_195_top or need_195_sub or need_1m_top or need_1m_sub):
                                continue

                            ab = clean_text(d["abstract"][i])
                            if len(ab.split()) < 30:
                                continue
                            title = clean_text(d["title"][i])
                            if not is_english_text(title + ". " + ab):
                                continue

                            wid = (d["id"][i] or "").split("/")[-1]
                            if not wid:
                                continue
                            rec_line = json.dumps({
                                "id": wid,
                                "title": title,
                                "abstract": ab,
                                "year": d["publication_year"][i],
                                "field": fname,
                                "subfield": sname,
                                "topic": tname,
                            }, ensure_ascii=False) + "\n"

                            if (need_195_top or need_195_sub) and wid not in seen_195:
                                seen_195.add(wid)
                                f195.write(rec_line)
                                if need_195_top:
                                    c195_top[tid] += 1
                                if need_195_sub:
                                    c195_sub[sid] += 1
                                field_195[fname] += 1
                                subname_195[sname] += 1

                            if (need_1m_top or need_1m_sub) and wid not in seen_1m:
                                seen_1m.add(wid)
                                f1m.write(rec_line)
                                if need_1m_top:
                                    c1m_top[tid] += 1
                                if need_1m_sub:
                                    c1m_sub[sid] += 1
                                field_1m[fname] += 1
                                subname_1m[sname] += 1
                finally:
                    if os.path.exists(local_path):
                        os.remove(local_path)

                f195.flush()
                f1m.flush()
                full_195 = sum(c195_sub[s] >= q195_sub[s] for s in q195_sub)
                full_1m = sum(c1m_sub[s] >= q1m_sub[s] for s in q1m_sub)
                if si % 5 == 0 or si == len(shards) - 1:
                    print(
                        f"shard {si + 1}/{len(shards)} ({time.time() - t0:.0f}s): "
                        f"195k={len(seen_195)} (subs {full_195}/{len(q195_sub)}), "
                        f"1M={len(seen_1m)} (subs {full_1m}/{len(q1m_sub)})",
                        file=sys.stderr, flush=True,
                    )
                if len(seen_1m) >= 1_000_000 and full_195 >= len(q195_sub) - 3 and full_1m >= len(q1m_sub) - 15:
                    print("Reached target 195k and 1M quotas early!", file=sys.stderr, flush=True)
                    break

    shutil.rmtree(tmp_dir, ignore_errors=True)
    stats = {
        "shards_scanned": si + 1,
        "corpus_195k_docs": len(seen_195),
        "corpus_1m_docs": len(seen_1m),
        "195k_by_field": dict(field_195.most_common()),
        "1m_by_field": dict(field_1m.most_common()),
        "195k_highlight_subfields": {k: subname_195[k] for k in sorted(BOOST_SUBFIELDS)},
        "1m_highlight_subfields": {k: subname_1m[k] for k in sorted(BOOST_SUBFIELDS)},
        "195k_complexity_topics": sum(c195_top.values()),
        "1m_complexity_topics": sum(c1m_top.values()),
    }
    with open(os.path.join(a.out, "corpus_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
