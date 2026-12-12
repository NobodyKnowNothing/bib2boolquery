"""Pick the whole words to append to the teacher's WordPiece vocabulary.

  python build_vocab.py TEACHER_TOKENIZER.json CORPUS.jsonl N_ADD OUT.json

Words of three or more letters [a-z] (after BERT normalisation and pre-tokenisation) that are
not in the vocabulary, occur in at least 5 abstracts, ordered by document frequency.  Abstracts
that are not English (fewer than 20% English function words) are skipped: OpenAlex language
tags are imperfect.
"""
import json
import re
import sys
from collections import Counter

from tokenizers import Tokenizer

EN = set("the of and in to a is for that with on as are this by we be was were from an which these their our "
         "or at it".split())


def main():
    teacher_tok, corpus, n_add, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    tok = Tokenizer.from_file(teacher_tok)
    vocab, norm, pre = tok.get_vocab(), tok.normalizer, tok.pre_tokenizer
    df, docs = Counter(), 0
    with open(corpus, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            text = (r["title"] or "") + ". " + (r["abstract"] or "")
            low = re.findall(r"[a-z]+", text.lower())
            if sum(w in EN for w in low) < 0.2 * len(low):
                continue
            docs += 1
            if docs % 200000 == 0:
                print(f"[build_vocab] processed {docs} docs...", file=sys.stderr, flush=True)
            df.update({w for w, _ in pre.pre_tokenize_str(norm.normalize_str(text))})
    cands = sorted(((c, w) for w, c in df.items() if re.fullmatch(r"[a-z]{3,}", w) and w not in vocab and c >= 5),
                   key=lambda x: (-x[0], x[1]))
    added = [w for _, w in cands[:n_add]]
    with open(out, "w") as fh:
        json.dump({"docs": docs, "added": added, "df": {w: df[w] for w in added}}, fh)
    print(f"{docs} abstracts, {len(cands)} candidate words, {len(added)} added", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
