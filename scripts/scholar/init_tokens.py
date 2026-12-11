"""Extended tokenizer + the teacher's embedding of every token on its own (training init).

  python init_tokens.py TEACHER VOCAB.json OUT_DIR [--batch 1024]

The vocabulary is the teacher's WordPiece vocabulary (ids unchanged, so the first 30,522
entries are BERT's general-English vocabulary) followed by the words of VOCAB.json.  Each
token is run through the teacher on its own ([CLS] token [SEP]; appended words as their
WordPiece pieces) and the [CLS] output is saved (raw.npy, float16); [unusedN] tokens are
marked in skip.npy.  Writes OUT_DIR/tokenizer.json, raw.npy, skip.npy.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher")
    ap.add_argument("vocab")
    ap.add_argument("out")
    ap.add_argument("--batch", type=int, default=0)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    bs = a.batch or (1024 if device.type == "cuda" else 512)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    os.makedirs(a.out, exist_ok=True)
    hf_tok = AutoTokenizer.from_pretrained(a.teacher, use_fast=True)
    tj = json.loads(hf_tok.backend_tokenizer.to_str())
    assert tj["model"]["type"] == "WordPiece"
    assert tj["normalizer"]["type"] == "BertNormalizer" and tj["pre_tokenizer"]["type"] == "BertPreTokenizer"
    base = tj["model"]["vocab"]
    vocab = dict(base)
    with open(a.vocab, encoding="utf-8") as fh:
        added = json.load(fh)["added"]
    for w in added:
        if w not in vocab:
            vocab[w] = len(vocab)
    n = len(vocab)
    id2tok = [None] * n
    for t, i in vocab.items():
        id2tok[i] = t
    model = AutoModel.from_pretrained(a.teacher, torch_dtype=dtype).to(device).eval()
    seqs = [[hf_tok.cls_token_id, i, hf_tok.sep_token_id] if i < len(base) else hf_tok(t)["input_ids"]
            for i, t in enumerate(id2tok)]
    skip = np.array([bool(re.fullmatch(r"\[unused\d+\]", t)) for t in id2tok])
    order = np.argsort([len(s) for s in seqs], kind="stable")
    H = np.zeros((n, model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    print(f"init_tokens: {a.teacher} on {device} ({dtype}), {n} tokens, bs={bs}", file=sys.stderr, flush=True)
    with torch.inference_mode():
        for b in range(0, n, bs):
            idx = [i for i in order[b:b + bs] if not skip[i]]
            if not idx:
                continue
            L = max(len(seqs[i]) for i in idx)
            ids = torch.full((len(idx), L), hf_tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
                mask[r, :len(seqs[i])] = 1
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            h = model(input_ids=ids, attention_mask=mask, token_type_ids=torch.zeros_like(ids)).last_hidden_state
            H[idx] = h[:, 0].float().cpu().numpy()
            if (b // bs) % 20 == 0:
                print(f"{b}/{n} {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
    np.save(os.path.join(a.out, "raw.npy"), H.astype(np.float16))
    np.save(os.path.join(a.out, "skip.npy"), skip)
    tj["model"]["vocab"] = vocab
    with open(os.path.join(a.out, "tokenizer.json"), "w", encoding="utf-8") as fh:
        json.dump(tj, fh, ensure_ascii=False)
    print(f"vocabulary {n} ({n - len(base)} words appended) in {time.time() - t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
