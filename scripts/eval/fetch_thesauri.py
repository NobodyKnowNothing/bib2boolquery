"""Download the thesauri of the synonym benchmark and extract their synonym groups.

  python fetch_thesauri.py OUT_DIR        (needs rdflib)

Writes OUT_DIR/groups.json: {thesaurus: [[label, label, ...] per concept]} with the English
preferred and alternative labels of every concept of
  - STW Thesaurus for Economics (ZBW, CC BY 4.0),
  - ELSST, the European Language Social Science Thesaurus (CESSDA, CC BY-SA 4.0),
  - the UNESCO Thesaurus (CC BY-SA 3.0 IGO),
  - EuroVoc (Publications Office of the EU, reuse authorised),
  - MeSH trees F (psychology, psychiatry), I (anthropology, education, sociology, social
    phenomena) and K (humanities) (NLM, public domain).
Qualifiers in brackets are dropped; MeSH inverted forms ("Abortion, Illegal") are skipped.
"""
import csv
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict

import rdflib
from rdflib.namespace import SKOS

UA = {"User-Agent": "bib2boolsearch-benchmark"}


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return r.read()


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
SELECT ?d ?dl ?tl ?tn FROM <http://id.nlm.nih.gov/mesh> WHERE {
  ?d meshv:treeNumber ?tnr . ?tnr rdfs:label ?tn .
  FILTER(STRSTARTS(?tn, "%s"))
  ?d rdfs:label ?dl . ?d (meshv:concept|meshv:preferredConcept) ?c .
  ?c (meshv:term|meshv:preferredTerm) ?t . ?t meshv:prefLabel ?tl .
} LIMIT 1000 OFFSET %d"""


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    groups = {}
    with zipfile.ZipFile(io.BytesIO(fetch("https://zbw.eu/stw/version/latest/download/stw.ttl.zip"))) as z:
        groups["STW (economics)"] = skos_groups(z.read([n for n in z.namelist() if n.endswith(".ttl")][0]))
    groups["ELSST (social sciences)"] = skos_groups(
        fetch("https://thesauri.cessda.eu/rest/v1/elsst-7/data?format=text/turtle"))
    groups["UNESCO (culture, history, education, social and human sciences)"] = skos_groups(
        fetch("https://vocabularies.unesco.org/exports/thesaurus/latest/unesco-thesaurus.ttl"))
    ev = defaultdict(set)
    data = fetch("http://publications.europa.eu/webapi/rdf/sparql?" +
                 urllib.parse.urlencode({"query": EUROVOC, "format": "text/csv"})).decode("utf-8")
    for r in csv.DictReader(io.StringIO(data)):
        ev[r["c"]].add(clean(r["p"]))
        if r["a"]:
            ev[r["c"]].add(clean(r["a"]))
    groups["EuroVoc (law, politics, EU policy)"] = [sorted(v) for v in ev.values()]
    me = defaultdict(set)
    for prefix in ("F0", "I0", "K0"):
        off = 0
        while True:
            q = urllib.parse.urlencode({"query": MESH % (prefix, off), "format": "JSON"})
            rows = json.loads(fetch("https://id.nlm.nih.gov/mesh/sparql?" + q))["results"]["bindings"]
            for x in rows:
                for lab in (x["dl"]["value"], x["tl"]["value"]):
                    if "," not in lab:
                        me[x["d"]["value"]].add(clean(lab))
            if len(rows) < 1000:
                break
            off += 1000
    groups["MeSH F/I/K (psychology, social phenomena, humanities)"] = [sorted(v) for v in me.values() if v]
    for k, v in groups.items():
        print(f"{k}: {len(v)} concepts, {sum(len(x) > 1 for x in v)} with synonyms", file=sys.stderr)
    with open(os.path.join(out, "groups.json"), "w", encoding="utf-8") as fh:
        json.dump(groups, fh, ensure_ascii=False, indent=0)


if __name__ == "__main__":
    main()
