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
from concurrent.futures import ProcessPoolExecutor

from tokenizers import Tokenizer

EN = set("the of and in to a is for that with on as are this by we be was were from an which these their our "
         "or at it".split())
WORD_LOW_RE = re.compile(r"[a-z]+")

_TOK = None
_NORM = None
_PRE = None


def _init_worker(teacher_tok):
    global _TOK, _NORM, _PRE
    _TOK = Tokenizer.from_file(teacher_tok)
    _NORM = _TOK.normalizer
    _PRE = _TOK.pre_tokenizer


def _process_chunk(lines):
    local_df = Counter()
    local_docs = 0
    for line in lines:
        r = json.loads(line)
        text = (r["title"] or "") + ". " + (r["abstract"] or "")
        low = WORD_LOW_RE.findall(text.lower())
        if sum(w in EN for w in low) < 0.2 * len(low):
            continue
        local_docs += 1
        local_df.update({w for w, _ in _PRE.pre_tokenize_str(_NORM.normalize_str(text))})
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
    teacher_tok, corpus, n_add, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    tok = Tokenizer.from_file(teacher_tok)
    vocab = tok.get_vocab()
    df, docs = Counter(), 0
    next_log = 200000
    with open(corpus, encoding="utf-8") as fh:
        with ProcessPoolExecutor(max_workers=4, initializer=_init_worker, initargs=(teacher_tok,)) as pool:
            futs = []
            for chunk in _iter_chunks(fh, 8192):
                futs.append(pool.submit(_process_chunk, chunk))
                if len(futs) >= 8:
                    d, ldf = futs.pop(0).result()
                    docs += d
                    df.update(ldf)
                    while docs >= next_log:
                        print(f"[build_vocab] processed {docs} docs...", file=sys.stderr, flush=True)
                        next_log += 200000
            for f in futs:
                d, ldf = f.result()
                docs += d
                df.update(ldf)
                while docs >= next_log:
                    print(f"[build_vocab] processed {docs} docs...", file=sys.stderr, flush=True)
                    next_log += 200000

    cands = sorted(((c, w) for w, c in df.items() if re.fullmatch(r"[a-z]{3,}", w) and w not in vocab and c >= 5),
                   key=lambda x: (-x[0], x[1]))
    added = [w for _, w in cands[:n_add]]
    with open(out, "w") as fh:
        json.dump({"docs": docs, "added": added, "df": {w: df[w] for w in added}}, fh)
    print(f"{docs} abstracts, {len(cands)} candidate words, {len(added)} added", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
