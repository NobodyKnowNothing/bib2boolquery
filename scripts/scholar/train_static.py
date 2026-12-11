"""Phrase-level token learning for a static (Model2Vec-style) embedding model.

  python train_static.py INIT_DIR TEXTS.json FEATS_DIR OUT_DIR [options]

Supports GPU training, optional dual-teacher concatenation (--dual-init / --dual-feats),
and optional direct contrastive synonym loss (--synonym-groups / --syn-weight).
"""
import argparse
import json
import os
import re
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import save_file
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import bib2boolsearch as B  # noqa: E402


def stem_key(s):
    return " ".join(sorted(B.s_stem(t) for t in re.split(r"[^0-9a-z]+", B.lower_str(s)) if t))


def pack_sequences(ids):
    if not ids:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    flat = np.concatenate([np.array(x, dtype=np.int64) for x in ids])
    lens = np.array([len(x) for x in ids], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens[:-1])])
    return flat, lens, offs


def gather_bag(flat, lens, offs, idx, device):
    s = offs[idx]
    l = lens[idx]
    bo = np.concatenate([[0], np.cumsum(l[:-1])])
    base = np.repeat(s - bo, l)
    bi = flat[base + np.arange(int(l.sum()), dtype=np.int64)]
    return torch.from_numpy(bi).to(device), torch.from_numpy(bo).to(device)


def build_synonym_data(path, tok, val_frac=0.05, seed=0):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    groups_by_th = data["train_groups"] if "train_groups" in data else data
    rng = np.random.default_rng(seed + 17)
    train_pairs = []  # (th_idx, cid, a_idx, b_idx, stem_a_id, stem_b_id)
    val_pairs = []
    label_texts = []
    label_map = {}
    stem_ids = {}
    cid = 0
    th_names = sorted(groups_by_th)
    for th_idx, th_name in enumerate(th_names):
        concepts = list(groups_by_th[th_name])
        perm = rng.permutation(len(concepts))
        n_val = max(1, int(round(val_frac * len(concepts)))) if len(concepts) >= 20 else 0
        val_set = set(perm[:n_val].tolist())
        for c_i, g in enumerate(concepts):
            uniq = []
            seen_sk = {}
            for lab in g:
                sk = stem_key(lab)
                if not sk:
                    continue
                if lab not in label_map:
                    label_map[lab] = len(label_texts)
                    label_texts.append(lab)
                if sk not in stem_ids:
                    stem_ids[sk] = len(stem_ids)
                seen_sk.setdefault(sk, []).append(label_map[lab])
            if len(seen_sk) < 2:
                continue
            target = val_pairs if c_i in val_set else train_pairs
            sk_list = list(seen_sk.items())
            for i in range(len(sk_list)):
                sk_a, labs_a = sk_list[i]
                for j in range(len(sk_list)):
                    if i == j:
                        continue
                    sk_b, labs_b = sk_list[j]
                    # Cap pairs per concept to avoid quadratic blowup on huge concepts
                    for la in labs_a[:4]:
                        for lb in labs_b[:4]:
                            target.append((th_idx, cid, la, lb, stem_ids[sk_a], stem_ids[sk_b]))
            cid += 1

    enc = [e.ids[:128] for e in tok.encode_batch(label_texts, add_special_tokens=False)]
    valid_lab = {i for i, x in enumerate(enc) if len(x) > 0}
    train_pairs = [p for p in train_pairs if p[2] in valid_lab and p[3] in valid_lab]
    val_pairs = [p for p in val_pairs if p[2] in valid_lab and p[3] in valid_lab]
    flat, lens, offs = pack_sequences([x if x else [0] for x in enc])
    return {
        "flat": flat,
        "lens": lens,
        "offs": offs,
        "train": np.array(train_pairs, dtype=np.int64),
        "val": np.array(val_pairs, dtype=np.int64),
        "n_thesauri": len(th_names),
    }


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
    ap.add_argument("--max-phrases", type=int, default=0, help="optional cap on phrases (0 = all)")
    ap.add_argument("--dual-init", default="", help="optional second init_tokens dir for dual teacher")
    ap.add_argument("--dual-feats", default="", help="optional second feats dir for dual teacher")
    ap.add_argument("--synonym-groups", default="", help="optional split.json/groups.json for contrastive loss")
    ap.add_argument("--syn-weight", type=float, default=0.0)
    ap.add_argument("--syn-temp", type=float, default=0.05)
    ap.add_argument("--syn-batch", type=int, default=512)
    ap.add_argument("--syn-val-frac", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 4)))

    with open(a.texts, encoding="utf-8") as fh:
        T = json.load(fh)
    P = np.load(os.path.join(a.feats, "phrases.npy"), mmap_mode="r")
    n_phr = min(len(P), a.max_phrases) if a.max_phrases > 0 else len(P)
    P = P[:n_phr]
    sp = os.path.join(a.feats, "sentences.npy")
    S = (np.load(sp, mmap_mode="r")[:a.sentences] if a.sentences and os.path.exists(sp)
         else np.zeros((0, P.shape[1]), np.float16))
    texts = T["phrases"][:len(P)] + T["sentences"][:len(S)]
    Y = np.concatenate([P, S]).astype(np.float32)
    del P, S
    Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)

    if a.dual_feats:
        assert a.dual_init, "--dual-init required with --dual-feats"
        P2 = np.load(os.path.join(a.dual_feats, "phrases.npy"), mmap_mode="r")[:n_phr]
        sp2 = os.path.join(a.dual_feats, "sentences.npy")
        S2 = (np.load(sp2, mmap_mode="r")[:a.sentences] if a.sentences and os.path.exists(sp2)
              else np.zeros((0, P2.shape[1]), np.float16))
        Y2 = np.concatenate([P2, S2]).astype(np.float32)
        del P2, S2
        Y2 /= np.maximum(np.linalg.norm(Y2, axis=1, keepdims=True), 1e-12)
        Y = np.concatenate([Y, Y2], axis=1)
        del Y2
        Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)

    # target space: centred, PCA (fitted on a sample), unit length
    rng = np.random.default_rng(a.seed)
    samp = Y[rng.choice(len(Y), min(200000, len(Y)), replace=False)].astype(np.float64)
    mu = samp.mean(0)
    ev, V = np.linalg.eigh(np.cov((samp - mu).T))
    V = V[:, ::-1][:, :a.dim]
    pca_var = float(ev[::-1][:a.dim].sum() / ev.sum())
    print(f"PCA keeps {pca_var:.4f} of the target variance (dim={a.dim})", file=sys.stderr)

    def project(X):
        out = np.empty((len(X), a.dim), np.float32)
        for b in range(0, len(X), 65536):
            Z = (X[b:b + 65536].astype(np.float64) - mu) @ V
            out[b:b + 65536] = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        return out

    Yp = project(Y)
    del Y, samp

    raw = np.load(os.path.join(a.init, "raw.npy")).astype(np.float32)
    skip = np.load(os.path.join(a.init, "skip.npy"))
    raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    if a.dual_init:
        raw2 = np.load(os.path.join(a.dual_init, "raw.npy")).astype(np.float32)
        raw2 /= np.maximum(np.linalg.norm(raw2, axis=1, keepdims=True), 1e-12)
        raw = np.concatenate([raw, raw2], axis=1)
        del raw2
        raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    E0 = project(raw)
    E0[skip] = 0
    del raw

    tok = Tokenizer.from_file(os.path.join(a.init, "tokenizer.json"))
    ids = [e.ids[:128] for e in tok.encode_batch(texts, add_special_tokens=False)]
    keep = np.array([len(x) > 0 for x in ids])
    ids = [x for x, k in zip(ids, keep) if k]
    Yp = Yp[keep]
    n, nv = len(ids), E0.shape[0]
    perm = rng.permutation(n)
    nval = min(20000, n // 20)
    val, tr = perm[:nval], perm[nval:]
    flat, lens, offs = pack_sequences(ids)
    del ids, texts
    print(f"{n} texts, {len(flat)} tokens, vocabulary {nv}, device={device}", file=sys.stderr)

    syn = None
    if a.synonym_groups and a.syn_weight > 0.0:
        syn = build_synonym_data(a.synonym_groups, tok, val_frac=a.syn_val_frac, seed=a.seed)
        print(f"synonym pairs: train={len(syn['train'])} val={len(syn['val'])} across {syn['n_thesauri']} sets",
              file=sys.stderr)
        # Balanced sampling weights across thesauri (sqrt-proportional)
        th_col = syn["train"][:, 0]
        counts = np.bincount(th_col, minlength=syn["n_thesauri"]).astype(np.float64)
        inv = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
        p_syn = inv[th_col]
        p_syn /= p_syn.sum()
        syn["p_train"] = p_syn

    E = torch.nn.Parameter(torch.from_numpy(E0.copy()).to(device))
    w = torch.nn.Parameter(torch.ones(nv, device=device))
    opt = torch.optim.AdamW([E, w], lr=a.lr, weight_decay=0.0)

    def embed_idx(f_arr, l_arr, o_arr, idx):
        bi, bo = gather_bag(f_arr, l_arr, o_arr, idx, device)
        return F.embedding_bag(bi, E, bo, mode="sum", per_sample_weights=w[bi])

    def loss_on(idx):
        v = embed_idx(flat, lens, offs, idx)
        tgt = torch.from_numpy(Yp[idx]).to(device)
        return (1.0 - F.cosine_similarity(v, tgt, dim=1)).mean()

    def syn_loss_on(pairs):
        u = F.normalize(embed_idx(syn["flat"], syn["lens"], syn["offs"], pairs[:, 2]), dim=1)
        v = F.normalize(embed_idx(syn["flat"], syn["lens"], syn["offs"], pairs[:, 3]), dim=1)
        logits = (u @ v.T) / a.syn_temp
        cid = torch.from_numpy(pairs[:, 1]).to(device)
        ska = torch.from_numpy(pairs[:, 4]).to(device)
        skb = torch.from_numpy(pairs[:, 5]).to(device)
        diag = torch.eye(len(pairs), dtype=torch.bool, device=device)
        # Mask other columns that belong to the same concept or share stem keys with the query
        mask_uv = ((cid[:, None] == cid[None, :]) | (ska[:, None] == skb[None, :]) | (skb[:, None] == skb[None, :])) & ~diag
        mask_vu = ((cid[:, None] == cid[None, :]) | (skb[:, None] == ska[None, :]) | (ska[:, None] == ska[None, :])) & ~diag
        targets = torch.arange(len(pairs), device=device)
        loss_uv = F.cross_entropy(logits.masked_fill(mask_uv, -1e9), targets)
        loss_vu = F.cross_entropy(logits.T.masked_fill(mask_vu, -1e9), targets)
        return 0.5 * (loss_uv + loss_vu)

    def evaluate():
        with torch.no_grad():
            d_loss = float(np.mean([loss_on(val[i:i + 4096]).item() for i in range(0, len(val), 4096)]))
            if syn is not None and len(syn["val"]) > 0:
                vp = syn["val"]
                s_losses = [syn_loss_on(vp[i:i + a.syn_batch]).item()
                            for i in range(0, len(vp), a.syn_batch) if len(vp[i:i + a.syn_batch]) >= 16]
                s_loss = float(np.mean(s_losses)) if s_losses else 0.0
                return d_loss + a.syn_weight * s_loss, d_loss, s_loss
            return d_loss, d_loss, 0.0

    best, best_d, best_s = evaluate()
    best_state = (E.detach().cpu().clone(), w.detach().cpu().clone())
    print(f"initial val total={best:.4f} (distill={best_d:.4f}, syn={best_s:.4f})", file=sys.stderr, flush=True)
    steps = len(tr) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, steps * a.epochs),
                                                pct_start=0.05)
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        rng.shuffle(tr)
        for b in range(steps):
            opt.zero_grad()
            d_l = loss_on(tr[b * a.batch:(b + 1) * a.batch])
            if syn is not None:
                s_idx = rng.choice(len(syn["train"]), size=a.syn_batch, replace=False, p=syn["p_train"])
                s_l = syn_loss_on(syn["train"][s_idx])
                loss = d_l + a.syn_weight * s_l
            else:
                loss = d_l
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                w.clamp_(min=0.0)
            if step % a.eval_every == 0 or b == steps - 1:
                vt, vd, vs = evaluate()
                if vt < best:
                    best, best_d, best_s = vt, vd, vs
                    best_state = (E.detach().cpu().clone(), w.detach().cpu().clone())
                print(f"epoch {ep} step {step}/{steps * a.epochs} train {loss.item():.4f} "
                      f"val {vt:.4f} (d={vd:.4f} s={vs:.4f}) best {best:.4f} {time.time() - t0:.1f}s",
                      file=sys.stderr, flush=True)
    vec = (best_state[0] * best_state[1][:, None]).numpy()
    vec[skip] = 0
    os.makedirs(a.out, exist_ok=True)
    save_file({"embeddings": vec.astype(np.float16)}, os.path.join(a.out, "model.safetensors"))
    shutil.copy(os.path.join(a.init, "tokenizer.json"), os.path.join(a.out, "tokenizer.json"))
    meta = {"dim": a.dim, "vocab_size": int(nv), "pca_variance": pca_var, "n_texts": int(n),
            "epochs": a.epochs, "syn_weight": a.syn_weight, "best_val_total": best,
            "best_val_distill": best_d, "best_val_syn": best_s}
    with open(os.path.join(a.out, "train_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"best validation loss {best:.4f} (d={best_d:.4f} s={best_s:.4f}); saved {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
