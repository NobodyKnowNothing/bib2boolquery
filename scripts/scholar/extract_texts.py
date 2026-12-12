"""Training texts: recurring 1-4 word phrases and sentences of the corpus.

  python extract_texts.py CORPUS.jsonl OUT.json [EXCLUDE.json ...] [options]

Phrases are runs of up to four words between stopwords (bib2boolsearch's own stopword list,
like the candidate terms of the pipeline).  Labels in the EXCLUDE files (lists of synonym
groups, as written by scripts/eval/fetch_thesauri.py) are left out, so that the benchmark
measures unseen phrases.
"""
import argparse
import html
import json
import os
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import bib2boolsearch as B  # noqa: E402

EN = set("the of and in to a is for that with on as are this by we be was were from an which these their our "
         "or at it".split())
WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
TAG_RE = re.compile(r"<[^>]+>")
SENT_CHUNK_RE = re.compile(r"[.,;:!?()\[\]\"“”]+")
BAD_TOKS = frozenset({"jats", "http", "https", "www", "doi", "xml", "html", "xref", "italic", "bold", "sub", "sup",
                      "fig", "table", "eq", "ref", "cid", "amp", "lt", "gt"})


def strip_markup(s):
    if "<" in s or "&" in s:
        s = TAG_RE.sub(" ", html.unescape(s))
    return s


def label_key(label):
    return " ".join(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", B.lower_str(label)))


def is_clean_phrase(words):
    if not words or any(w in BAD_TOKS or len(w) < 2 for w in words):
        return False
    if words[0] in B.MODIFIERS or words[0] in B.COMPOUND_SUFFIXES or words[-1] in B.COMPOUND_SUFFIXES:
        return False
    if all(w in B.GENERIC or w in B.MODIFIERS or w.isdigit() for w in words):
        return False
    if len(words) == 1:
        w = words[0]
        if len(w) < 3 or any(w.endswith(sfx) for sfx in B.ADVERB_SUFFIXES):
            return False
    if len(words[-1]) >= 5 and words[-1].endswith("ed") and not words[-1].endswith("eed") and "-" not in words[-1]:
        return False
    return True


def _extract_chunk(lines, clean_modifiers):
    local_df = Counter()
    local_docs = 0
    for line in lines:
        r = json.loads(line)
        text = strip_markup((r.get("title") or "") + ". " + (r.get("abstract") or ""))
        low = B.lower_str(text)
        toks = WORD.findall(low)
        if sum(t in EN for t in toks) < 0.2 * max(1, len(toks)):
            continue
        local_docs += 1
        seen = set()
        for chunk in SENT_CHUNK_RE.split(low):
            run = []
            for w in WORD.findall(chunk) + ["the"]:
                if w in B.STOPWORDS or w.isdigit():
                    for n in range(1, 5):
                        for i in range(len(run) - n + 1):
                            sub = run[i:i + n]
                            if clean_modifiers:
                                while sub and sub[0] in B.MODIFIERS:
                                    sub = sub[1:]
                                if not sub or not is_clean_phrase(sub):
                                    continue
                            seen.add(" ".join(sub))
                    run = []
                else:
                    run.append(w)
        local_df.update(seen)
    return local_docs, local_df


def _iter_chunks(fh, size=8192):
    chunk = []
    for line in fh:
        chunk.append(line)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("excludes", nargs="*")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--min-df-single", type=int, default=2)
    ap.add_argument("--min-df-multi", type=int, default=3)
    ap.add_argument("--max-phrases", type=int, default=600000)
    ap.add_argument("--sentences", type=int, default=200000)
    ap.add_argument("--clean-modifiers", action="store_true")
    ap.add_argument("--boost-vocab", default="", help="vocab.json whose added domain words prioritize rare phrases")
    a = ap.parse_args()

    exclude_paths = list(a.excludes) + list(a.exclude)
    labels = set()
    for path in exclude_paths:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        groups = [g for gs in data.values() for g in gs] if isinstance(data, dict) else data
        labels.update(label_key(lab) for g in groups for lab in g)

    added_words = set()
    if a.boost_vocab:
        with open(a.boost_vocab, encoding="utf-8") as fh:
            added_words = set(json.load(fh).get("added", []))

    df, sents = Counter(), []
    docs = 0
    if a.sentences == 0:
        next_log = 200000
        with open(a.corpus, encoding="utf-8") as fh:
            with ProcessPoolExecutor(max_workers=4) as pool:
                futs = []
                for chunk in _iter_chunks(fh, 8192):
                    futs.append(pool.submit(_extract_chunk, chunk, a.clean_modifiers))
                    if len(futs) >= 8:
                        d, ldf = futs.pop(0).result()
                        docs += d
                        df.update(ldf)
                        while docs >= next_log:
                            print(f"[extract_texts] {docs} docs...", file=sys.stderr, flush=True)
                            next_log += 200000
                for f in futs:
                    d, ldf = f.result()
                    docs += d
                    df.update(ldf)
                    while docs >= next_log:
                        print(f"[extract_texts] {docs} docs...", file=sys.stderr, flush=True)
                        next_log += 200000
    else:
        with open(a.corpus, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                text = strip_markup((r.get("title") or "") + ". " + (r.get("abstract") or ""))
                low = B.lower_str(text)
                toks = WORD.findall(low)
                if sum(t in EN for t in toks) < 0.2 * max(1, len(toks)):
                    continue
                docs += 1
                if docs % 200000 == 0:
                    print(f"[extract_texts] {docs} docs...", file=sys.stderr, flush=True)
                seen = set()
                for chunk in SENT_CHUNK_RE.split(low):
                    run = []
                    for w in WORD.findall(chunk) + ["the"]:
                        if w in B.STOPWORDS or w.isdigit():
                            for n in range(1, 5):
                                for i in range(len(run) - n + 1):
                                    sub = run[i:i + n]
                                    if a.clean_modifiers:
                                        while sub and sub[0] in B.MODIFIERS:
                                            sub = sub[1:]
                                        if not sub or not is_clean_phrase(sub):
                                            continue
                                    seen.add(" ".join(sub))
                            run = []
                        else:
                            run.append(w)
                df.update(seen)
                for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
                    if 8 <= len(s.split()) <= 60:
                        sents.append(s.strip())

    def keep_item(p, c):
        if len(p) < 3 or p in labels:
            return False
        return c >= (a.min_df_multi if " " in p else a.min_df_single)

    if added_words:
        # Prioritize phrases containing domain vocabulary words (slightly boosted effective score)
        # while keeping stable deterministic tie-breaking by (-score, -df, phrase).
        def score(p, c):
            has_domain = any(w in added_words for w in p.replace("-", " ").split())
            return (c * (3 if has_domain else 1), c)

        phr = sorted(((score(p, c), p) for p, c in df.items() if keep_item(p, c)),
                     key=lambda x: (-x[0][0], -x[0][1], x[1]))
    else:
        phr = sorted(((c, p) for p, c in df.items() if keep_item(p, c)),
                     key=lambda x: (-x[0], x[1]))

    phrases = [p for _, p in phr[:a.max_phrases]]
    if a.sentences > 0:
        random.Random(0).shuffle(sents)
        sents_out = sents[:a.sentences]
    else:
        sents_out = []

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"phrases": phrases, "sentences": sents_out}, fh)
    print(f"{docs} docs -> {len(phrases)} phrases (of {len(phr)} eligible), "
          f"{len(sents_out)} sentences, {len(labels)} labels excluded", file=sys.stderr)


if __name__ == "__main__":
    main()
