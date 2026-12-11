"""Training texts: recurring 1-4 word phrases and sentences of the corpus.

  python extract_texts.py CORPUS.jsonl OUT.json [EXCLUDE.json ...]

Phrases are runs of up to four words between stopwords (bib2boolsearch's own stopword list,
like the candidate terms of the pipeline) that occur in at least 2 abstracts (one word) or 3
abstracts (several words); the 600,000 most frequent are kept.  Sentences: 200,000 random ones
of 8-60 words.  Labels in the EXCLUDE files (lists of synonym groups, as written by
scripts/eval/build_groups.py) are left out, so that the benchmark measures unseen phrases.
"""
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import bib2boolsearch as B  # noqa: E402

EN = set("the of and in to a is for that with on as are this by we be was were from an which these their our "
         "or at it".split())
WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def label_key(label):
    return " ".join(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", B.lower_str(label)))


def main():
    corpus, out, excludes = sys.argv[1], sys.argv[2], sys.argv[3:]
    labels = set()
    for path in excludes:
        data = json.load(open(path, encoding="utf-8"))
        groups = [g for gs in data.values() for g in gs] if isinstance(data, dict) else data
        labels.update(label_key(lab) for g in groups for lab in g)
    df, sents = Counter(), []
    for line in open(corpus, encoding="utf-8"):
        r = json.loads(line)
        text = (r["title"] or "") + ". " + (r["abstract"] or "")
        low = B.lower_str(text)
        toks = WORD.findall(low)
        if sum(t in EN for t in toks) < 0.2 * max(1, len(toks)):
            continue
        seen = set()
        for chunk in re.split(r"[.,;:!?()\[\]\"“”]+", low):
            run = []
            for w in WORD.findall(chunk) + ["the"]:
                if w in B.STOPWORDS or w.isdigit():
                    for n in range(1, 5):
                        for i in range(len(run) - n + 1):
                            seen.add(" ".join(run[i:i + n]))
                    run = []
                else:
                    run.append(w)
        df.update(seen)
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
            if 8 <= len(s.split()) <= 60:
                sents.append(s.strip())
    phr = sorted(((c, p) for p, c in df.items()
                  if (c >= 3 if " " in p else c >= 2) and p not in labels and len(p) >= 3),
                 key=lambda x: (-x[0], x[1]))
    phrases = [p for _, p in phr[:600000]]
    random.Random(0).shuffle(sents)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"phrases": phrases, "sentences": sents[:200000]}, fh)
    print(f"{len(phrases)} phrases, {min(len(sents), 200000)} sentences, {len(labels)} labels excluded", file=sys.stderr)


if __name__ == "__main__":
    main()
