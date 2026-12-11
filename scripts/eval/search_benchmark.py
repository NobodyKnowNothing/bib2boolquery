"""End-to-end search benchmark: do the queries find relevant papers they were not built from?

  python search_benchmark.py fetch OUT_DIR
  python search_benchmark.py run OUT_DIR CONFIG=model,model ... [--openalex] [--param key=value ...]

`fetch` downloads, for each review article in search_topics.json (24 reviews from sociology,
politics, economics, law, psychology, anthropology, history, urban and gender studies,
education and complex-systems research), the English references with an abstract of at least
40 words from OpenAlex: the papers known to be relevant to the review's topic.

`run` splits each topic's relevant papers deterministically (SHA-1 of the OpenAlex id) into
seeds and held-out papers, builds the query from the seeds with each configuration (a model
ensemble; `none` = no models) and reports
  - seed recall: share of seeds the query matches (title/abstract, as in the pipeline),
  - held-out recall: share of the held-out relevant papers the query matches,
  - with --openalex: the number of OpenAlex works the query matches in title and abstract
    (size of the result set to screen) and held-out recall in OpenAlex itself.
Results are written to OUT_DIR/results.json; OpenAlex counts are cached in OUT_DIR.
"""
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.parse
import urllib.request

from common import B, load_model

HERE = os.path.dirname(os.path.abspath(__file__))


def get(endpoint, params):
    if os.environ.get("OPENALEX_API_KEY"):
        params = dict(params, api_key=os.environ["OPENALEX_API_KEY"])
    url = f"https://api.openalex.org/{endpoint}?" + urllib.parse.urlencode(params)
    for i in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            print("retry", i, e, file=sys.stderr)
            time.sleep(3 * (i + 1))
    raise RuntimeError(url)


def fetch(out):
    topics = {}
    for key, wid in json.load(open(os.path.join(HERE, "search_topics.json"))).items():
        rev = get(f"works/{wid}", {"select": "id,title,referenced_works"})
        refs = [r.split("/")[-1] for r in rev["referenced_works"]]
        works = []
        for b in range(0, len(refs), 50):
            works += get("works", {"filter": "openalex_id:" + "|".join(refs[b:b + 50]), "per-page": "50",
                                   "select": "id,title,abstract_inverted_index,publication_year,language"})["results"]
        rel = []
        for w in works:
            ab = " ".join(t for _, t in sorted((p, t) for t, ps in (w.get("abstract_inverted_index") or {}).items()
                                               for p in ps))
            if w.get("language") == "en" and len(ab.split()) >= 40 and w.get("title"):
                rel.append({"id": w["id"].split("/")[-1], "title": w["title"], "abstract": ab,
                            "year": w.get("publication_year")})
        topics[key] = {"review": wid, "review_title": rev["title"], "relevant": rel}
        print(f"{key}: {len(refs)} references, {len(rel)} with abstracts", file=sys.stderr, flush=True)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "topics.json"), "w", encoding="utf-8") as fh:
        json.dump(topics, fh, ensure_ascii=False)


def bibtex(recs):
    esc = lambda s: s.replace("{", "(").replace("}", ")").replace("\\", " ")  # noqa: E731
    return "\n".join("@article{%s,\n  title = {%s},\n  abstract = {%s},\n  year = {%s}\n}\n"
                     % (r["id"], esc(r["title"]), esc(r["abstract"]), r.get("year") or "") for r in recs)


def split(rel):
    seeds, held = [], []
    for r in sorted(rel, key=lambda r: r["id"]):
        (seeds if int(hashlib.sha1(r["id"].encode()).hexdigest(), 16) % 2 == 0 else held).append(r)
    return seeds, held


class OpenAlexCounts:
    def __init__(self, path):
        self.path = path
        self.cache = json.load(open(path)) if os.path.exists(path) else {}

    def __call__(self, query, ids=None):
        key = query + "||" + ",".join(ids or [])
        if key not in self.cache:
            flt = "title_and_abstract.search:" + query
            if ids:
                flt = "openalex_id:" + "|".join(ids) + "," + flt
            self.cache[key] = get("works", {"filter": flt, "per-page": "1", "select": "id"})["meta"]["count"]
            with open(self.path, "w") as fh:
                json.dump(self.cache, fh)
        return self.cache[key]


def run(out, configs, use_openalex, params):
    topics = json.load(open(os.path.join(out, "topics.json"), encoding="utf-8"))
    counts = OpenAlexCounts(os.path.join(out, "openalex_cache.json"))
    res_path = os.path.join(out, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    loaded = {}
    for cname, names in configs.items():
        for n in names:
            if n not in loaded:
                loaded[n] = load_model(n)
        models = [loaded[n] for n in names]
        for m in models:
            m.cache = {}
        rows = {}
        for key, t in topics.items():
            seeds, held = split(t["relevant"])
            rep, _, _ = B.run_pipeline([("seeds.bib", bibtex(seeds))], models, params)
            blocks = [b["terms"] for b in rep["blocks"]]
            q = rep["query"]["generic"]
            row = {"query": q, "n_seeds": len(seeds), "n_held": len(held), "blocks": len(blocks),
                   "seed_recall": rep["verification"]["seed_recall"],
                   "held_recall": B.verify_terms([("held.bib", bibtex(held))], blocks)["verification"]["seed_recall"]}
            if use_openalex and q:
                row["openalex_hits"] = counts(q)
                row["openalex_held_recall"] = counts(q, [r["id"] for r in held]) / len(held)
            rows[key] = row
            print(f"{cname} | {key} | seeds {row['seed_recall']:.2f} held {row['held_recall']:.2f} "
                  f"hits {row.get('openalex_hits')} | {q[:120]}", file=sys.stderr, flush=True)
        results[cname] = rows
        with open(res_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=1)
    print("| configuration | seed recall | held-out recall | OpenAlex held-out recall | median OpenAlex hits |"
          " single-block queries |")
    print("|---|---|---|---|---|---|")
    for cname in configs:
        rows = list(results[cname].values())
        mean = lambda k: statistics.mean(r[k] for r in rows) if all(k in r for r in rows) else float("nan")  # noqa
        hits = [r["openalex_hits"] for r in rows if "openalex_hits" in r]
        print(f"| {cname} | {mean('seed_recall'):.2f} | {mean('held_recall'):.2f} | "
              f"{mean('openalex_held_recall'):.2f} | {statistics.median(hits) if hits else float('nan'):,.0f} | "
              f"{sum(r['blocks'] == 1 for r in rows)}/{len(rows)} |")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("fetch", "run"):
        sys.exit(__doc__)
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2])
        return
    configs, params, args = {}, {}, sys.argv[3:]
    while args:
        a = args.pop(0)
        if a == "--param":
            k, v = B._parse_param(args.pop(0))
            params[k] = v
        elif a != "--openalex":
            k, v = a.split("=", 1)
            configs[k] = [n for n in v.split(",") if n and n != "none"]
    run(sys.argv[2], configs, "--openalex" in sys.argv, params)


if __name__ == "__main__":
    main()
