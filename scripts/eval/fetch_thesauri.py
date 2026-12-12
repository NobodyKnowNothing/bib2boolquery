"""Download the thesauri of the synonym benchmark and extract their synonym groups.

  python fetch_thesauri.py OUT_DIR [--with-biomed] [--force]        (needs rdflib)

Writes OUT_DIR/groups.json: {thesaurus: [[label, label, ...] per concept]} with the English
preferred and alternative labels of every concept of
  - STW Thesaurus for Economics (ZBW, CC BY 4.0),
  - ELSST, the European Language Social Science Thesaurus (CESSDA, CC BY-SA 4.0),
  - the UNESCO Thesaurus (CC BY-SA 3.0 IGO),
  - EuroVoc (Publications Office of the EU, reuse authorised),
  - MeSH trees F (psychology, psychiatry), I (anthropology, education, sociology, social
    phenomena) and K (humanities) (NLM, public domain).
With --with-biomed, also writes OUT_DIR/biomed_groups.json containing:
  - MeSH C (diseases)
  - MeSH E+G (techniques, processes)
Qualifiers in brackets are dropped; MeSH inverted forms ("Abortion, Illegal") are skipped.
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import rdflib
from rdflib.namespace import SKOS

UA = {"User-Agent": "bib2boolsearch-benchmark"}


def fetch(url, timeout=60, retries=3):
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:
            print(f"retry {i} ({url[:70]}): {e}", file=sys.stderr, flush=True)
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))


def clean(s):
    return re.sub(r"\s+", " ", re.sub(r"\s*\([^)]*\)", "", s)).strip()


def skos_groups(data):
    g = rdflib.Graph()
    g.parse(data=data, format="turtle")
    lab = defaultdict(set)
    for p in (SKOS.prefLabel, SKOS.altLabel):
        for c, _, lit in g.triples((None, p, None)):
            if getattr(lit, "language", None) in ("en", "en-GB", "en-US"):
                lab[str(c)].add(clean(str(lit)))
    return [sorted(v) for v in lab.values()]


EUROVOC = """PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?c ?p ?a WHERE {
  ?c skos:inScheme <http://eurovoc.europa.eu/100141> .
  ?c skos:prefLabel ?p . FILTER(lang(?p)="en")
  OPTIONAL { ?c skos:altLabel ?a . FILTER(lang(?a)="en") }
}"""
MESH = """PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?d ?dl ?tl FROM <http://id.nlm.nih.gov/mesh> WHERE {
  ?d meshv:treeNumber ?tnr . ?tnr rdfs:label ?tn .
  FILTER(STRSTARTS(?tn, "%s"))
  ?d rdfs:label ?dl . ?d (meshv:concept|meshv:preferredConcept) ?c .
  ?c (meshv:term|meshv:preferredTerm) ?t . ?t meshv:prefLabel ?tl .
} LIMIT 1000 OFFSET %d"""


def _fetch_mesh_prefix(prefix, max_offset):
    out = []
    off = 0
    while off < max_offset:
        q = urllib.parse.urlencode({"query": MESH % (prefix, off), "format": "JSON"})
        rows = json.loads(fetch("https://id.nlm.nih.gov/mesh/sparql?" + q, timeout=30, retries=3))["results"]["bindings"]
        for x in rows:
            for lab in (x["dl"]["value"], x["tl"]["value"]):
                if "," not in lab:
                    out.append((x["d"]["value"], clean(lab)))
        if len(rows) < 1000:
            break
        off += 1000
    return prefix, out


def fetch_mesh(prefixes, max_offset=4000):
    me = defaultdict(set)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for prefix, items in pool.map(lambda p: _fetch_mesh_prefix(p, max_offset), prefixes):
            for uri, lab in items:
                me[uri].add(lab)
            print(f"  MeSH {prefix}: {len(items)} labels (concepts so far: {len(me)})", file=sys.stderr, flush=True)
    return [sorted(v) for _, v in sorted(me.items()) if v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--with-biomed", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    groups_path = os.path.join(a.out, "groups.json")
    if a.force or not os.path.exists(groups_path):
        groups = {}
        with zipfile.ZipFile(io.BytesIO(fetch("https://zbw.eu/stw/version/latest/download/stw.ttl.zip", timeout=300))) as z:
            groups["STW (economics)"] = skos_groups(z.read([n for n in z.namelist() if n.endswith(".ttl")][0]))
        groups["ELSST (social sciences)"] = skos_groups(
            fetch("https://thesauri.cessda.eu/rest/v1/elsst-7/data?format=text/turtle", timeout=300))
        groups["UNESCO (culture, history, education, social and human sciences)"] = skos_groups(
            fetch("https://vocabularies.unesco.org/exports/thesaurus/latest/unesco-thesaurus.ttl", timeout=300))
        ev = defaultdict(set)
        data = fetch("http://publications.europa.eu/webapi/rdf/sparql?" +
                     urllib.parse.urlencode({"query": EUROVOC, "format": "text/csv"}), timeout=300).decode("utf-8")
        for r in csv.DictReader(io.StringIO(data)):
            ev[r["c"]].add(clean(r["p"]))
            if r["a"]:
                ev[r["c"]].add(clean(r["a"]))
        groups["EuroVoc (law, politics, EU policy)"] = [sorted(v) for v in ev.values()]
        groups["MeSH F/I/K (psychology, social phenomena, humanities)"] = fetch_mesh(("F0", "I0", "K0"), max_offset=20000)
        for k, v in groups.items():
            print(f"{k}: {len(v)} concepts, {sum(len(x) > 1 for x in v)} with synonyms", file=sys.stderr)
        with open(groups_path, "w", encoding="utf-8") as fh:
            json.dump(groups, fh, ensure_ascii=False, indent=0)
    else:
        print(f"Reusing existing {groups_path}", file=sys.stderr)

    biomed_path = os.path.join(a.out, "biomed_groups.json")
    if a.with_biomed and (a.force or not os.path.exists(biomed_path)):
        c_prefixes = [f"C{i:02d}" for i in range(1, 27)]
        eg_prefixes = [f"E{i:02d}" for i in range(1, 8)] + [f"G{i:02d}" for i in range(1, 18)]
        biomed = {
            "MeSH C (diseases)": fetch_mesh(c_prefixes, max_offset=4000),
            "MeSH E+G (techniques, processes)": fetch_mesh(eg_prefixes, max_offset=4000),
        }
        for k, v in biomed.items():
            print(f"{k}: {len(v)} concepts, {sum(len(x) > 1 for x in v)} with synonyms", file=sys.stderr)
        with open(biomed_path, "w", encoding="utf-8") as fh:
            json.dump(biomed, fh, ensure_ascii=False, indent=0)


if __name__ == "__main__":
    main()
