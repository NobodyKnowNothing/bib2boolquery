"""Phrase-level token learning for a static (Model2Vec-style) embedding model.

  python train_static.py INIT_DIR TEXTS.json FEATS_DIR OUT_DIR [--epochs 4] [--sentences N]

bib2boolsearch embeds a term as normalize(sum of the vectors of its WordPiece tokens).  This
trains exactly that function: token vectors E and per-token weights w are fitted so that
normalize(sum_t w_t E_t) of each training phrase or sentence matches the teacher's embedding
of the same text (unit length, centred, PCA to --dim), with a cosine loss.  E starts from the
teacher's embedding of each token on its own (init_tokens.py), projected the same way.  The
best checkpoint on 20,000 held-out texts is kept.  Writes OUT_DIR/model.safetensors (the
"embeddings" tensor, rows w_t * E_t, float16) and OUT_DIR/tokenizer.json.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import save_file
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("init")
    ap.add_argument("texts")
    ap.add_argument("feats")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--sentences", type=int, default=200000, help="sentences to train on (0 = phrases only)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count())))
    T = json.load(open(a.texts, encoding="utf-8"))
    P = np.load(os.path.join(a.feats, "phrases.npy"), mmap_mode="r")
    sp = os.path.join(a.feats, "sentences.npy")
    S = (np.load(sp, mmap_mode="r")[:a.sentences] if a.sentences and os.path.exists(sp)
         else np.zeros((0, P.shape[1]), np.float16))
    texts = T["phrases"][:len(P)] + T["sentences"][:len(S)]
    Y = np.concatenate([P, S]).astype(np.float32)
    del P, S
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    # target space: centred, PCA (fitted on a sample), unit length
    rng = np.random.default_rng(a.seed)
    samp = Y[rng.choice(len(Y), min(200000, len(Y)), replace=False)].astype(np.float64)
    mu = samp.mean(0)
    ev, V = np.linalg.eigh(np.cov((samp - mu).T))
    V = V[:, ::-1][:, :a.dim]
    print(f"PCA keeps {ev[::-1][:a.dim].sum() / ev.sum():.3f} of the target variance", file=sys.stderr)

    def project(X):
        out = np.empty((len(X), a.dim), np.float32)
        for b in range(0, len(X), 65536):  # in chunks: float64 copies of all rows need too much memory
            Z = (X[b:b + 65536].astype(np.float64) - mu) @ V
            out[b:b + 65536] = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        return out

    Yp = project(Y)
    del Y, samp
    raw = np.load(os.path.join(a.init, "raw.npy")).astype(np.float32)
    skip = np.load(os.path.join(a.init, "skip.npy"))
    raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    E0 = project(raw)
    E0[skip] = 0
    tok = Tokenizer.from_file(os.path.join(a.init, "tokenizer.json"))
    ids = [e.ids[:128] for e in tok.encode_batch(texts, add_special_tokens=False)]
    keep = np.array([len(x) > 0 for x in ids])
    ids = [x for x, k in zip(ids, keep) if k]
    Yp = Yp[keep]
    n, nv = len(ids), E0.shape[0]
    perm = rng.permutation(n)
    nval = min(20000, n // 20)
    val, tr = perm[:nval], perm[nval:]
    flat = np.concatenate([np.array(x, dtype=np.int64) for x in ids])
    lens = np.array([len(x) for x in ids])
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    print(f"{n} texts, {len(flat)} tokens, vocabulary {nv}", file=sys.stderr)
    E = torch.nn.Parameter(torch.from_numpy(E0.copy()))
    w = torch.nn.Parameter(torch.ones(nv))
    opt = torch.optim.AdamW([E, w], lr=a.lr, weight_decay=0.0)

    def loss_on(idx):
        bi = torch.from_numpy(np.concatenate([flat[offs[i]:offs[i] + lens[i]] for i in idx]))
        bo = torch.from_numpy(np.concatenate([[0], np.cumsum(lens[idx])[:-1]]))
        v = F.embedding_bag(bi, E, bo, mode="sum", per_sample_weights=w[bi])
        return (1 - F.cosine_similarity(v, torch.from_numpy(Yp[idx]), dim=1)).mean()

    def evaluate():
        with torch.no_grad():
            return float(np.mean([loss_on(val[i:i + 4096]).item() for i in range(0, len(val), 4096)]))

    best = evaluate()
    best_state = (E.detach().clone(), w.detach().clone())
    print(f"initial validation loss {best:.4f}", file=sys.stderr, flush=True)
    steps = len(tr) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, steps * a.epochs),
                                                pct_start=0.05)
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        rng.shuffle(tr)
        for b in range(steps):
            opt.zero_grad()
            loss = loss_on(tr[b * a.batch:(b + 1) * a.batch])
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                w.clamp_(min=0.0)
            if step % 500 == 0 or b == steps - 1:
                vl = evaluate()
                if vl < best:
                    best, best_state = vl, (E.detach().clone(), w.detach().clone())
                print(f"epoch {ep} step {step}/{steps * a.epochs} train {loss.item():.4f} val {vl:.4f} "
                      f"best {best:.4f} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    vec = (best_state[0] * best_state[1][:, None]).numpy()
    vec[skip] = 0
    os.makedirs(a.out, exist_ok=True)
    save_file({"embeddings": vec.astype(np.float16)}, os.path.join(a.out, "model.safetensors"))
    shutil.copy(os.path.join(a.init, "tokenizer.json"), os.path.join(a.out, "tokenizer.json"))
    print(f"best validation cosine loss {best:.4f}; saved {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
