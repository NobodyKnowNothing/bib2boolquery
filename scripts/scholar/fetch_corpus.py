"""Download the training corpus of the `scholar` model from OpenAlex (CC0).

  python fetch_corpus.py OUT_DIR

A stratified random sample of English works with abstracts:
  - 500 works from each of the 252 OpenAlex subfields (all 26 fields; seed 20261211),
  - 1000 more from each subfield of Social Sciences, Arts and Humanities, Psychology,
    Economics, Business and Decision Sciences (seed 777),
  - 1000 from each of 26 OpenAlex topics on complex systems (seed 20261211).
Writes OUT_DIR/corpus.jsonl: one {"id", "title", "abstract", "year", "field", "subfield",
"topic"} per work, deduplicated, abstracts of at least 30 words (~195,000 works).
Resumable: finished jobs are listed in OUT_DIR/done.txt.  Set OPENALEX_API_KEY to send a key.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

COMPLEXITY_TOPICS = ["T10064", "T11270", "T11810", "T14299", "T11187", "T10244", "T12469", "T13377", "T11252",
                     "T12090", "T12592", "T12162", "T11195", "T12659", "T11500", "T10456", "T11152", "T12261",
                     "T12643", "T11980", "T10249", "T10591", "T11239", "T12953", "T11137", "T10747"]
EXTRA_FIELDS = {"Social Sciences", "Arts and Humanities", "Psychology", "Economics, Econometrics and Finance",
                "Business, Management and Accounting", "Decision Sciences"}
SELECT = "id,title,abstract_inverted_index,publication_year,primary_topic,type"


def get(endpoint, params):
    if os.environ.get("OPENALEX_API_KEY"):
        params = dict(params, api_key=os.environ["OPENALEX_API_KEY"])
    url = f"https://api.openalex.org/{endpoint}?" + urllib.parse.urlencode(params)
    for i in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - retry anything (rate limits, timeouts)
            print("retry", i, e, file=sys.stderr)
            time.sleep(2 * (i + 1))
    raise RuntimeError(url)


def abstract(inv):
    pos = [(p, w) for w, ps in (inv or {}).items() for p in ps]
    return " ".join(w for _, w in sorted(pos))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    subs = []
    for page in (1, 2):
        subs += get("subfields", {"per-page": "200", "page": str(page), "select": "id,display_name,field"})["results"]
    jobs = []
    for s in subs:
        sid = s["id"].split("/")[-1]
        jobs.append((f"primary_topic.subfield.id:{sid}", 500, "20261211", "sub" + sid))
        if s["field"]["display_name"] in EXTRA_FIELDS:
            jobs.append((f"primary_topic.subfield.id:{sid}", 1000, "777", "extra" + sid))
    jobs += [(f"primary_topic.id:{t}", 1000, "20261211", "top" + t) for t in COMPLEXITY_TOPICS]
    done_path, raw_path = os.path.join(out, "done.txt"), os.path.join(out, "raw.jsonl")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    with open(raw_path, "a", encoding="utf-8") as fo:
        for flt, n, seed, key in jobs:
            if key in done:
                continue
            got = 0
            for page in range(1, -(-n // 200) + 1):
                res = get("works", {"filter": flt + ",has_abstract:true,language:en", "sample": str(n), "seed": seed,
                                    "per-page": "200", "page": str(page), "select": SELECT})["results"]
                for x in res:
                    pt = x.get("primary_topic") or {}
                    fo.write(json.dumps({"id": x["id"].split("/")[-1], "title": x.get("title") or "",
                                         "abstract": abstract(x.get("abstract_inverted_index")),
                                         "year": x.get("publication_year"),
                                         "field": (pt.get("field") or {}).get("display_name") or "",
                                         "subfield": (pt.get("subfield") or {}).get("display_name") or "",
                                         "topic": pt.get("display_name") or ""}, ensure_ascii=False) + "\n")
                got += len(res)
                if len(res) < 200:
                    break
            fo.flush()
            with open(done_path, "a") as fd:
                fd.write(key + "\n")
            print(key, got, file=sys.stderr, flush=True)
    seen, kept = set(), 0
    with open(raw_path, encoding="utf-8") as fi, open(os.path.join(out, "corpus.jsonl"), "w", encoding="utf-8") as fo:
        for line in fi:
            r = json.loads(line)
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            if len(r["abstract"].split()) >= 30:
                fo.write(line)
                kept += 1
    print(f"{len(seen)} works, {kept} with abstracts of >= 30 words -> corpus.jsonl", file=sys.stderr)


if __name__ == "__main__":
    main()
