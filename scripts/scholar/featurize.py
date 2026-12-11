"""Teacher embeddings of the training texts ([CLS] pooling, bfloat16 on CPU).

  python featurize.py TEACHER TEXTS.json OUT_DIR

Writes OUT_DIR/phrases.npy and OUT_DIR/sentences.npy (float16, one row per text).
"""
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    teacher, texts_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    torch.set_num_threads(os.cpu_count())
    texts = json.load(open(texts_path, encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(teacher)
    model = AutoModel.from_pretrained(teacher).eval().to(torch.bfloat16)

    def run(items, maxlen, bs):
        order = np.argsort([len(t) for t in items], kind="stable")
        X = np.zeros((len(items), model.config.hidden_size), dtype=np.float16)
        t0 = time.time()
        with torch.inference_mode():
            for b in range(0, len(items), bs):
                idx = order[b:b + bs]
                enc = tok([items[i] for i in idx], padding=True, truncation=True, max_length=maxlen,
                          return_tensors="pt")
                X[idx] = model(**enc).last_hidden_state[:, 0].float().numpy().astype(np.float16)
                if (b // bs) % 100 == 0:
                    print(f"{b}/{len(items)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        return X

    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "phrases.npy"), run(texts["phrases"], 32, 512))
    np.save(os.path.join(out, "sentences.npy"), run(texts["sentences"], 128, 64))


if __name__ == "__main__":
    main()
