"""Prototype exact integer / fixed-point BERT encoder (Option 1 in Step 6).

  python fixed_point_bert.py [--models BAAI/bge-small-en-v1.5 BAAI/bge-base-en-v1.5]
      [--groups GROUPS.json --split-test SPLIT.json --static-model NAME=DIR] [--json-out OUT.json]

Quantizes weights per-channel to symmetric int8 and executes every linear layer,
attention score, softmax (integer LUT), GELU (integer erf LUT), and LayerNorm
(integer math.isqrt) in exact int64/int32 integer arithmetic with fixed summation order,
returning 2^20 fixed-point int64 unit vectors. Zero float BLAS, zero exp/erf/tanh.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import bib2boolsearch as B  # noqa: E402
from common import load_model  # noqa: E402
from rerank_benchmark import two_stage_ranks  # noqa: E402
from thesaurus_benchmark import embed as static_embed, load_sets, ranks, scores  # noqa: E402

ACT_SHIFT = 12
ACT_ONE = 1 << ACT_SHIFT  # 4096 (Q12 fixed point for integer activations)

# Precomputed integer LUTs (no runtime transcendental calls)
# Softmax exp(z) for z in [-16.0, 0.0], indexed by clip((-z_q12) >> 4, 0, 4095) -> Q16 [0..65536]
_Z_GRID = -np.arange(4096, dtype=np.float64) * (16.0 / 4096.0)
EXP_LUT = np.rint(np.exp(_Z_GRID) * 65536.0).astype(np.int64)

# erf(u) for u in [0.0, 4.0], indexed by clip(u_q12 >> 3, 0, 2047) -> Q14 [0..16384]
_U_GRID = np.arange(2048, dtype=np.float64) * (4.0 / 2048.0)
ERF_LUT = np.rint(np.vectorize(math.erf)(_U_GRID) * 16384.0).astype(np.int64)


def quantize_per_channel_i8(W):
    """W: (out_dim, in_dim) float32 -> (W_i8, scale_f64[out_dim])."""
    amax = np.max(np.abs(W), axis=1)
    scale = np.where(amax > 0, amax / 127.0, 1.0 / 127.0).astype(np.float64)
    Wq = np.clip(np.rint(W / scale[:, None]), -127, 127).astype(np.int8)
    return Wq, scale


def quantize_vec_i8(x_q12):
    """Dynamic symmetric per-row int8 quantization from Q12 int64 activations.
    Returns (x_i8, row_scale_q24) where x_q12 ~= x_i8 * (row_scale_q24 / 2^24) * 2^12."""
    amax = np.max(np.abs(x_q12), axis=-1, keepdims=True)
    # exact integer quantization: scale_num = max(amax, 1), q = round(x * 127 / scale_num)
    # Using integer rounding: (x * 127 + sign * (amax // 2)) // amax
    denom = np.maximum(amax, 1)
    xq = np.clip((x_q12 * 127 + np.where(x_q12 >= 0, denom // 2, -(denom // 2))) // denom, -127, 127).astype(np.int8)
    return xq, denom  # real value of 1 unit in xq is (denom / (127 * ACT_ONE))


def fixed_int_matmul(A_i8, B_i8_T):
    """Exact int64 matrix multiply with fixed K-chunk summation order (zero float BLAS)."""
    # Chunk along K=in_dim in blocks of 64 so summation order is explicitly fixed across platforms.
    # Max per-chunk sum is 64 * 127 * 127 = 1,032,256 << 2^31, so int32 never overflows before int64 accumulation.
    in_dim = A_i8.shape[-1]
    out = np.zeros(A_i8.shape[:-1] + (B_i8_T.shape[-1],), dtype=np.int64)
    A32 = A_i8.astype(np.int32)
    B32 = B_i8_T.astype(np.int32)
    for k0 in range(0, in_dim, 64):
        out += (A32[..., k0:k0 + 64] @ B32[k0:k0 + 64, :]).astype(np.int64)
    return out


def fixed_linear(x_q12, layer_q):
    """Exact integer linear: dynamic int8 act * int8 weight -> Q12 int64 output."""
    Wq, mult_q24, bias_q12 = layer_q  # Wq: (out, in), mult_q24: (out,), bias_q12: (out,)
    xq, denom = quantize_vec_i8(x_q12)  # denom: (..., 1)
    acc = fixed_int_matmul(xq, Wq.T)    # int64 exact
    # True float value: (acc * denom / (127 * ACT_ONE)) * scale_w * ACT_ONE + bias_q12
    # Two-stage shift avoids int64 overflow even for extreme activations:
    # (acc * mult_q24) >> 8 leaves 16 fractional bits, then * denom >> 16 gives Q12.
    stage1 = (acc * mult_q24) >> 8
    prod = stage1 * denom
    half = 1 << 15
    y_q12 = np.where(prod >= 0, (prod + half) >> 16, -((-prod + half) >> 16)) + bias_q12
    return y_q12


def fixed_layernorm(x_q12, gamma_q12, beta_q12, eps=1e-12):
    """Exact vectorized integer LayerNorm using math.isqrt over Q12 activations."""
    orig_shape = x_q12.shape
    H = orig_shape[-1]
    flat = x_q12.reshape(-1, H)
    eps_q24 = max(1, int(round(eps * (ACT_ONE * ACT_ONE))))
    s = flat.sum(axis=1)
    mean = np.where(s >= 0, (s + H // 2) // H, -((-s + H // 2) // H))
    d = flat - mean[:, None]
    ss = (d * d).sum(axis=1)
    var_eps = (ss // H) + eps_q24
    std = np.array([math.isqrt(v) for v in var_eps.tolist()], dtype=np.int64)
    std = np.maximum(std, 1)
    norm_q12 = (d * ACT_ONE) // std[:, None]
    out = ((norm_q12 * gamma_q12) >> ACT_SHIFT) + beta_q12
    return out.reshape(orig_shape)


def fixed_softmax_q12(scores_q12, mask=None):
    """Exact integer softmax via EXP_LUT (zero exp)."""
    if mask is not None:
        scores_q12 = np.where(mask, scores_q12, -(1 << 30))
    mx = np.max(scores_q12, axis=-1, keepdims=True)
    dz = mx - scores_q12  # >= 0 in Q12
    # Index step = 16/4096 = 1/256; in Q12, 1/256 is 4096/256 = 16 -> shift right by 4
    idx = np.clip(dz >> 4, 0, 4095)
    ex = np.where(mask, EXP_LUT[idx], 0) if mask is not None else EXP_LUT[idx]  # Q16
    denom = np.maximum(np.sum(ex, axis=-1, keepdims=True), 1)
    return (ex * ACT_ONE) // denom  # Q12 probabilities summing to ~4096


def fixed_gelu_q12(x_q12):
    """Exact integer GELU via ERF_LUT (zero erf/tanh)."""
    # x / sqrt(2) in Q12 -> multiply by round(1/sqrt(2) * 4096) = 2896, >> 12
    u_q12 = (np.abs(x_q12) * 2896) >> 12
    # ERF_LUT grid: [0, 4.0) / 2048 -> step = 4/2048 = 1/512; in Q12, 4096/512 = 8 -> >> 3
    idx = np.clip(u_q12 >> 3, 0, 2047)
    erf_abs = ERF_LUT[idx]  # Q14 [0..16384]
    erf_signed = np.where(x_q12 >= 0, erf_abs, -erf_abs)
    # 0.5 * x * (1 + erf) -> (x_q12 * (16384 + erf_signed)) >> 15
    return (x_q12 * (16384 + erf_signed)) >> 15


class FixedPointBert:
    def __init__(self, model_id):
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        hf = AutoModel.from_pretrained(model_id).eval()
        cfg = hf.config
        self.H = cfg.hidden_size
        self.L = cfg.num_hidden_layers
        self.A = cfg.num_attention_heads
        self.D = self.H // self.A
        self.inv_sqrt_d_q12 = int(round((1.0 / math.sqrt(self.D)) * ACT_ONE))

        sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in hf.state_dict().items()}
        del hf

        self.weight_bytes = 0
        # Embeddings quantized as int8 with global scale -> converted to Q12 at lookup
        self.w_emb, self.s_emb = self._q_emb(sd["embeddings.word_embeddings.weight"])
        self.p_emb, self.s_pos = self._q_emb(sd["embeddings.position_embeddings.weight"])
        self.t_emb, self.s_tok = self._q_emb(sd["embeddings.token_type_embeddings.weight"])
        self.emb_ln_g = np.rint(sd["embeddings.LayerNorm.weight"] * ACT_ONE).astype(np.int64)
        self.emb_ln_b = np.rint(sd["embeddings.LayerNorm.bias"] * ACT_ONE).astype(np.int64)

        self.layers = []
        for i in range(self.L):
            pfx = f"encoder.layer.{i}."
            self.layers.append({
                "q": self._q_lin(sd[pfx + "attention.self.query.weight"], sd[pfx + "attention.self.query.bias"]),
                "k": self._q_lin(sd[pfx + "attention.self.key.weight"], sd[pfx + "attention.self.key.bias"]),
                "v": self._q_lin(sd[pfx + "attention.self.value.weight"], sd[pfx + "attention.self.value.bias"]),
                "ao": self._q_lin(sd[pfx + "attention.output.dense.weight"], sd[pfx + "attention.output.dense.bias"]),
                "aln_g": np.rint(sd[pfx + "attention.output.LayerNorm.weight"] * ACT_ONE).astype(np.int64),
                "aln_b": np.rint(sd[pfx + "attention.output.LayerNorm.bias"] * ACT_ONE).astype(np.int64),
                "ff1": self._q_lin(sd[pfx + "intermediate.dense.weight"], sd[pfx + "intermediate.dense.bias"]),
                "ff2": self._q_lin(sd[pfx + "output.dense.weight"], sd[pfx + "output.dense.bias"]),
                "oln_g": np.rint(sd[pfx + "output.LayerNorm.weight"] * ACT_ONE).astype(np.int64),
                "oln_b": np.rint(sd[pfx + "output.LayerNorm.bias"] * ACT_ONE).astype(np.int64),
            })
        self.size_mb = self.weight_bytes / (1024 * 1024)

    def _q_emb(self, W):
        amax = float(np.max(np.abs(W)))
        sc = amax / 127.0 if amax > 0 else 1.0 / 127.0
        Wq = np.clip(np.rint(W / sc), -127, 127).astype(np.int8)
        self.weight_bytes += Wq.nbytes
        return Wq, int(round(sc * ACT_ONE))

    def _q_lin(self, W, b):
        Wq, scale = quantize_per_channel_i8(W)
        mult_q24 = np.rint((scale / 127.0) * (1 << 24)).astype(np.int64)
        bias_q12 = np.rint(b * ACT_ONE).astype(np.int64)
        self.weight_bytes += Wq.nbytes + scale.astype(np.float32).nbytes + bias_q12.astype(np.int32).nbytes
        return (Wq, mult_q24, bias_q12)

    def encode_q20(self, texts, max_length=32, batch_size=16):
        """Returns (N, H) int64 unit vectors in 2^20 fixed point."""
        out = np.zeros((len(texts), self.H), dtype=np.int64)
        for b0 in range(0, len(texts), batch_size):
            if len(texts) >= 64 and ((b0 // batch_size) % 4 == 0 or b0 + batch_size >= len(texts)):
                print(f"  [fixed_point_bert] {self.model_id}: {min(b0 + batch_size, len(texts))}/{len(texts)}",
                      file=sys.stderr, flush=True)
            batch = texts[b0:b0 + batch_size]
            enc = self.tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="np")
            ids = enc["input_ids"]
            amask = enc["attention_mask"].astype(bool)
            Bsz, S = ids.shape
            pos = np.broadcast_to(np.arange(S, dtype=np.int64)[None, :], (Bsz, S))
            x = (
                self.w_emb[ids].astype(np.int64) * self.s_emb
                + self.p_emb[pos].astype(np.int64) * self.s_pos
                + self.t_emb[0].astype(np.int64) * self.s_tok
            )
            x = fixed_layernorm(x, self.emb_ln_g, self.emb_ln_b)

            attn_mask = amask[:, None, None, :]  # (B, 1, 1, S)
            for lay in self.layers:
                q = fixed_linear(x, lay["q"]).reshape(Bsz, S, self.A, self.D).transpose(0, 2, 1, 3)
                k = fixed_linear(x, lay["k"]).reshape(Bsz, S, self.A, self.D).transpose(0, 2, 1, 3)
                v = fixed_linear(x, lay["v"]).reshape(Bsz, S, self.A, self.D).transpose(0, 2, 1, 3)

                # Attention scores in Q12: (q_q12 @ k_q12^T) -> Q24, * inv_sqrt_d_q12 -> Q36, >> 24 -> Q12
                # To avoid int64 overflow on Q36, scale q @ k^T >> 12 first -> Q12, then * inv_sqrt_d_q12 >> 12!
                qk = np.zeros((Bsz, self.A, S, S), dtype=np.int64)
                for d0 in range(0, self.D, 32):
                    qk += q[..., d0:d0 + 32] @ k[..., d0:d0 + 32].transpose(0, 1, 3, 2)
                scores_q12 = ((qk >> ACT_SHIFT) * self.inv_sqrt_d_q12) >> ACT_SHIFT
                probs_q12 = fixed_softmax_q12(scores_q12, mask=attn_mask)

                ctx_q12 = (probs_q12 @ v) >> ACT_SHIFT
                ctx_q12 = ctx_q12.transpose(0, 2, 1, 3).reshape(Bsz, S, self.H)
                a_out = fixed_linear(ctx_q12, lay["ao"])
                x = fixed_layernorm(x + a_out, lay["aln_g"], lay["aln_b"])

                ff1 = fixed_gelu_q12(fixed_linear(x, lay["ff1"]))
                ff2 = fixed_linear(ff1, lay["ff2"])
                x = fixed_layernorm(x + ff2, lay["oln_g"], lay["oln_b"])

            cls_vec = x[:, 0, :]  # Q12
            for r in range(Bsz):
                out[b0 + r] = B.quantize_unit(cls_vec[r].astype(np.float64))
        return out


def float_encode(mid, texts, max_length=32, batch_size=64):
    tok = AutoTokenizer.from_pretrained(mid, use_fast=True)
    m = AutoModel.from_pretrained(mid).eval()
    X = np.zeros((len(texts), m.config.hidden_size), dtype=np.float64)
    with torch.inference_mode():
        for b0 in range(0, len(texts), batch_size):
            enc = tok(texts[b0:b0 + batch_size], padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt")
            h = m(**enc).last_hidden_state[:, 0].double()
            h = torch.nn.functional.normalize(h, dim=1)
            X[b0:b0 + batch_size] = h.numpy()
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5"])
    ap.add_argument("--groups", default="")
    ap.add_argument("--split-test", default="")
    ap.add_argument("--static-model", default="")
    ap.add_argument("--rerank-sets", default="Complexity,ELSST,STW", help="comma prefixes of sets to rerank")
    ap.add_argument("--max-queries", type=int, default=150)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--test-determinism", action="store_true")
    a = ap.parse_args()

    # Extract 250 real candidate terms from examples/llm_screening.bib
    text = B.read_text(os.path.join(ROOT, "examples", "llm_screening.bib"))
    rep, _, _ = B.run_pipeline([("llm_screening.bib", text)], [])
    terms = [c["term"] for c in rep["candidates"][:250]]

    static_m = load_model(a.static_model) if a.static_model else None
    all_sets = load_sets(a.groups, split_path=a.split_test or None, max_queries=a.max_queries) if a.groups else {}
    prefixes = tuple(p.strip() for p in a.rerank_sets.split(",") if p.strip())
    sets = {k: v for k, v in all_sets.items() if not prefixes or k.startswith(prefixes)}

    report = {"n_terms": len(terms), "models": {}}
    for mid in a.models:
        fp = FixedPointBert(mid)
        # 1. Bit-exact determinism test (batch=1 vs batch=16, repeated runs)
        sample = terms[:24]
        v_b1_a = fp.encode_q20(sample, max_length=32, batch_size=1)
        v_b1_b = fp.encode_q20(sample, max_length=32, batch_size=1)
        v_b16 = fp.encode_q20(sample, max_length=32, batch_size=16)
        assert np.array_equal(v_b1_a, v_b1_b), "Repeated run mismatch!"
        assert np.array_equal(v_b1_a, v_b16), "Batch=1 vs Batch=16 mismatch!"
        sha = hashlib.sha256(v_b1_a.tobytes()).hexdigest()[:16]

        # 2. CPU single-thread and multi-thread latency on 250 candidate phrases
        t0 = time.time()
        v_250 = fp.encode_q20(terms, max_length=32, batch_size=16)
        dt_250 = time.time() - t0

        # 3. Cosine fidelity vs float32 PyTorch
        f_250 = float_encode(mid, terms, max_length=32, batch_size=64)
        v_unit = v_250.astype(np.float64) / float(B.QSCALE)
        cos = np.sum(v_unit * f_250, axis=1)

        info = {
            "quantized_int8_mb": round(fp.size_mb, 2),
            "determinism_sha256": sha,
            "zero_bit_diff": True,
            "cpu_250_terms_s": round(dt_250, 2),
            "cosine_vs_fp32_mean": round(float(np.mean(cos)), 5),
            "cosine_vs_fp32_min": round(float(np.min(cos)), 5),
            "rerank_eval": {},
        }

        # 4. Two-stage reranking accuracy check (on Complexity + sample of Split sets)
        if sets and static_m is not None:
            for sname, (labels, kid, queries) in sets.items():
                qi = np.array([q[0] for q in queries])
                X1 = static_embed(static_m, labels)
                S1 = X1[qi] @ X1.T
                # Collect unique labels appearing in top-50 of queries so CPU int8 encodes only needed subset
                mask = kid[None, :] == kid[qi][:, None]
                S1m = np.where(mask, -np.inf, S1)
                needed = set(qi.tolist())
                for r in range(len(queries)):
                    needed.update(np.argsort(-S1m[r])[:50].tolist())
                needed_idx = sorted(needed)
                pos_of = {idx: pos for pos, idx in enumerate(needed_idx)}
                need_texts = [labels[idx] for idx in needed_idx]

                Xf_sub = float_encode(mid, need_texts, max_length=32, batch_size=64)
                Xq_sub = fp.encode_q20(need_texts, max_length=32, batch_size=32).astype(np.float64) / float(B.QSCALE)

                S2_f = np.full_like(S1, -1.0)
                S2_q = np.full_like(S1, -1.0)
                for r, q_idx in enumerate(qi):
                    qp = pos_of[int(q_idx)]
                    cand_pos = [pos_of[c] for c in np.argsort(-S1m[r])[:50]]
                    cand_orig = np.argsort(-S1m[r])[:50]
                    S2_f[r, cand_orig] = Xf_sub[qp] @ Xf_sub[cand_pos].T
                    S2_q[r, cand_orig] = Xq_sub[qp] @ Xq_sub[cand_pos].T

                mrr_s, r10_s = scores(ranks(S1, qi, kid), queries)
                mrr_f, r10_f = scores(two_stage_ranks(S1, S2_f, qi, kid, 50), queries)
                mrr_q, r10_q = scores(two_stage_ranks(S1, S2_q, qi, kid, 50), queries)
                info["rerank_eval"][sname.split(" (")[0]] = {
                    "n_queries": len(queries),
                    "static_mrr": round(mrr_s, 4),
                    "fp32_k50_mrr": round(mrr_f, 4),
                    "int8_k50_mrr": round(mrr_q, 4),
                    "fp32_k50_r10": round(r10_f, 4),
                    "int8_k50_r10": round(r10_q, 4),
                }

        report["models"][mid] = info
        print(json.dumps({mid: info}, indent=2), flush=True)
        if a.json_out:
            os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
            with open(a.json_out, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
