"""Extended tokenizer + the teacher's embedding of every token on its own (training init).

  python init_tokens.py TEACHER VOCAB.json OUT_DIR

The vocabulary is the teacher's WordPiece vocabulary (ids unchanged, so the first 30,522
entries are BERT's general-English vocabulary) followed by the words of VOCAB.json.  Each
token is run through the teacher on its own ([CLS] token [SEP]; appended words as their
WordPiece pieces) and the [CLS] output is saved (raw.npy, float16); [unusedN] tokens are
marked in skip.npy.  Writes OUT_DIR/tokenizer.json, raw.npy, skip.npy.
"""
import json
import os
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    teacher, vocab_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    torch.set_num_threads(os.cpu_count())
    os.makedirs(out, exist_ok=True)
    hf_tok = AutoTokenizer.from_pretrained(teacher, use_fast=True)
    tj = json.loads(hf_tok.backend_tokenizer.to_str())
    assert tj["model"]["type"] == "WordPiece"
    assert tj["normalizer"]["type"] == "BertNormalizer" and tj["pre_tokenizer"]["type"] == "BertPreTokenizer"
    base = tj["model"]["vocab"]
    vocab = dict(base)
    for w in json.load(open(vocab_path))["added"]:
        if w not in vocab:
            vocab[w] = len(vocab)
    n = len(vocab)
    id2tok = [None] * n
    for t, i in vocab.items():
        id2tok[i] = t
    model = AutoModel.from_pretrained(teacher).eval()
    seqs = [[hf_tok.cls_token_id, i, hf_tok.sep_token_id] if i < len(base) else hf_tok(t)["input_ids"]
            for i, t in enumerate(id2tok)]
    skip = np.array([bool(re.fullmatch(r"\[unused\d+\]", t)) for t in id2tok])
    order = np.argsort([len(s) for s in seqs], kind="stable")
    H = np.zeros((n, model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for b in range(0, n, 512):
            idx = [i for i in order[b:b + 512] if not skip[i]]
            if not idx:
                continue
            L = max(len(seqs[i]) for i in idx)
            ids = torch.full((len(idx), L), hf_tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
                mask[r, :len(seqs[i])] = 1
            h = model(input_ids=ids, attention_mask=mask, token_type_ids=torch.zeros_like(ids)).last_hidden_state
            H[idx] = h[:, 0].float().numpy()
            if (b // 512) % 20 == 0:
                print(f"{b}/{n} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    np.save(os.path.join(out, "raw.npy"), H.astype(np.float16))
    np.save(os.path.join(out, "skip.npy"), skip)
    tj["model"]["vocab"] = vocab
    with open(os.path.join(out, "tokenizer.json"), "w", encoding="utf-8") as fh:
        json.dump(tj, fh, ensure_ascii=False)
    print(f"vocabulary {n} ({n - len(base)} words appended)", file=sys.stderr)


if __name__ == "__main__":
    main()
