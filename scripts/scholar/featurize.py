"""Teacher embeddings of the training texts ([CLS] pooling, bfloat16 on CUDA or CPU).

  python featurize.py TEACHER TEXTS.json OUT_DIR [--phrases-only] [--batch-phrases 2048]

Writes OUT_DIR/phrases.npy and (unless --phrases-only or empty) OUT_DIR/sentences.npy (float16).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher")
    ap.add_argument("texts")
    ap.add_argument("out")
    ap.add_argument("--phrases-only", action="store_true")
    ap.add_argument("--batch-phrases", type=int, default=0)
    ap.add_argument("--batch-sentences", type=int, default=0)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    bs_p = a.batch_phrases or (2048 if device.type == "cuda" else 512)
    bs_s = a.batch_sentences or (256 if device.type == "cuda" else 64)

    with open(a.texts, encoding="utf-8") as fh:
        texts = json.load(fh)
    tok = AutoTokenizer.from_pretrained(a.teacher, use_fast=True)
    model = AutoModel.from_pretrained(a.teacher, torch_dtype=torch.bfloat16).to(device).eval()

    def run(items, maxlen, bs, label):
        order = np.argsort([len(t) for t in items], kind="stable")
        X = np.zeros((len(items), model.config.hidden_size), dtype=np.float16)
        t0 = time.time()
        print(f"featurize {label}: {len(items)} items on {device}, bs={bs}, maxlen={maxlen}",
              file=sys.stderr, flush=True)
        with torch.inference_mode():
            for b in range(0, len(items), bs):
                idx = order[b:b + bs]
                enc = tok([items[i] for i in idx], padding=True, truncation=True, max_length=maxlen,
                          return_tensors="pt")
                enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
                X[idx] = model(**enc).last_hidden_state[:, 0].float().cpu().numpy().astype(np.float16)
                done = min(b + bs, len(items))
                if (b // bs) % 100 == 0 or done == len(items):
                    dt = time.time() - t0
                    eta = (dt / max(1, done)) * (len(items) - done)
                    print(f"{label}: {done}/{len(items)} ({dt:.1f}s, eta {eta:.0f}s)", file=sys.stderr, flush=True)
        return X

    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "phrases.npy"), run(texts["phrases"], 32, bs_p, "phrases"))
    if not a.phrases_only and texts.get("sentences"):
        np.save(os.path.join(a.out, "sentences.npy"), run(texts["sentences"], 128, bs_s, "sentences"))


if __name__ == "__main__":
    main()
