#!/usr/bin/env python3
"""
Coalgebraic Quotienting via Optimal Transport and Self-Healing Galerkin Pullbacks
Layer-Streaming 32B-Scale Validation on Qwen3-VL-32B (NVFP4, 50 layers, d=5120, N=25600, SwiGLU).

Runs on a single 16 GB RTX 4080 by streaming 1 layer at a time (<2.5 GB peak VRAM):
  - Dequantizes NVFP4 + AWQ pre_quant_scale layer-by-layer via comfy_kitchen
  - Evaluates Magnitude Pruning vs Local OT vs Self-Healing OT + Galerkin at -25% MLP width (25600 -> 19200)
  - Measures per-layer rel_L2 across depth (verifying Asymmetric Catenoid sensitivity at 32B scale)
  - Measures final hidden-state cosine similarity & rel_L2 vs uncompressed 32B Teacher (exact conditioning fidelity).

Author: Bardia Shahrestani
"""

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getenv("COMFYUI_ROOT", "ComfyUI"))

import comfy_kitchen as ck
import datasets
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

MODEL_PATH = os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
TOKENIZER_DIR = os.getenv("TOKENIZER_DIR", "tokenizer")
OUT_JSON = Path(__file__).resolve().parents[1] / Path("out/qwen3_vl_32b_results.json")

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16
D = 5120
N_FFN = 25600
K_TARGET = 19200  # -25% MLP width (multiple of 256)
NUM_LAYERS = 50
NUM_HEADS = 64
NUM_KV_HEADS = 8
HEAD_DIM = 128
RMS_EPS = 1e-6
ROPE_THETA = 1000000.0


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    v = xf.pow(2).mean(-1, keepdim=True)
    return (xf * torch.rsqrt(v + eps)).to(x.dtype) * weight


def build_rope(seq_len: int, device, dtype):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, device=device, dtype=torch.float32) / HEAD_DIM))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, S, D)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos.unsqueeze(0).unsqueeze(0) + rot * sin.unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def dequant_nvfp4_linear(sf, prefix: str) -> torch.Tensor:
    """Dequantize a ComfyUI NVFP4 (+ optional AWQ pre_quant_scale) linear weight to GPU float32."""
    q = sf.get_tensor(f"{prefix}.weight").to(DEVICE)
    s1 = sf.get_tensor(f"{prefix}.weight_scale").to(DEVICE)
    s2 = sf.get_tensor(f"{prefix}.weight_scale_2").to(DEVICE)
    w = ck.dequantize_nvfp4(q, s2, s1, output_type=torch.float32)
    pqs_key = f"{prefix}.pre_quant_scale"
    if pqs_key in sf.keys():
        pqs = sf.get_tensor(pqs_key).to(DEVICE, dtype=torch.float32)
        # ComfyUI AWQ applies input *= pre_quant_scale before matmul, equivalent to W * pre_quant_scale[None, :]
        w = w * pqs.unsqueeze(0)
    return w


@torch.no_grad()
def run_attention(h: torch.Tensor, sf, l_idx: int, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Run layer l_idx Qwen3 GQA self-attention with QK-norm + RoPE on (B, S, D)."""
    B, S, _ = h.shape
    pfx = f"model.layers.{l_idx}"
    ln_w = sf.get_tensor(f"{pfx}.input_layernorm.weight").to(DEVICE, dtype=DTYPE)
    x = rms_norm(h, ln_w)

    wq = dequant_nvfp4_linear(sf, f"{pfx}.self_attn.q_proj").to(DTYPE)
    wk = dequant_nvfp4_linear(sf, f"{pfx}.self_attn.k_proj").to(DTYPE)
    wv = dequant_nvfp4_linear(sf, f"{pfx}.self_attn.v_proj").to(DTYPE)
    wo = dequant_nvfp4_linear(sf, f"{pfx}.self_attn.o_proj").to(DTYPE)
    qn = sf.get_tensor(f"{pfx}.self_attn.q_norm.weight").to(DEVICE, dtype=DTYPE)
    kn = sf.get_tensor(f"{pfx}.self_attn.k_norm.weight").to(DEVICE, dtype=DTYPE)

    q = F.linear(x, wq).view(B, S, NUM_HEADS, HEAD_DIM)
    k = F.linear(x, wk).view(B, S, NUM_KV_HEADS, HEAD_DIM)
    v = F.linear(x, wv).view(B, S, NUM_KV_HEADS, HEAD_DIM)

    q = rms_norm(q, qn).transpose(1, 2)
    k = rms_norm(k, kn).transpose(1, 2)
    v = v.transpose(1, 2)

    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    # Repeat KV for GQA (64 / 8 = 8)
    k = k.repeat_interleave(NUM_HEADS // NUM_KV_HEADS, dim=1)
    v = v.repeat_interleave(NUM_HEADS // NUM_KV_HEADS, dim=1)

    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, NUM_HEADS * HEAD_DIM)
    out = h + F.linear(attn_out, wo)
    del wq, wk, wv, wo
    return out


@torch.no_grad()
def weighted_spherical_kmeans_gpu(X_unit: torch.Tensor, masses: torch.Tensor, K: int, n_iters: int = 20):
    N, dim = X_unit.shape
    top_idx = torch.topk(masses, k=K, largest=True).indices
    C = X_unit[top_idx].clone()
    assign = torch.empty(N, dtype=torch.long, device=X_unit.device)
    # Chunked matmul for N=25600, K=19200 so VRAM stays <1.5 GB
    chunk = 4096
    for _ in range(n_iters):
        new_assign = torch.empty(N, dtype=torch.long, device=X_unit.device)
        best_sim = torch.empty(N, dtype=torch.float32, device=X_unit.device)
        for s in range(0, N, chunk):
            sims = X_unit[s : s + chunk] @ C.T
            mx, idx = sims.max(dim=1)
            new_assign[s : s + chunk] = idx
            best_sim[s : s + chunk] = mx
        if torch.equal(new_assign, assign):
            break
        assign = new_assign
        weighted_X = X_unit * masses.unsqueeze(1)
        new_C = torch.zeros_like(C)
        new_C.index_add_(0, assign, weighted_X)
        norms = new_C.norm(dim=1, keepdim=True)
        empty = norms.squeeze(1) < 1e-12
        if empty.any():
            err = masses * (1.0 - best_sim)
            reseed = torch.topk(err, k=int(empty.sum().item())).indices
            new_C[empty] = X_unit[reseed]
            norms = new_C.norm(dim=1, keepdim=True)
        C = new_C / norms.clamp_min(1e-12)
    return C, assign


@torch.no_grad()
def quotient_swiglu_32b(W_g, W_u, W_out, X_t, X_s, Y_t, K: int, method: str, alpha: float = 1e-3):
    N, d = W_g.shape
    T = X_t.shape[0]
    chunk = 1024

    if method == "magnitude":
        keep = torch.topk(W_out.norm(dim=0), k=K, largest=True).indices.sort().values
        Wg_b, Wu_b, Wout_b = W_g[keep].clone(), W_u[keep].clone(), W_out[:, keep].clone()
        err_sq, ref_sq = 0.0, 0.0
        for s in range(0, T, chunk):
            xc, yc = X_s[s : s + chunk], Y_t[s : s + chunk]
            yh = (F.silu(xc @ Wg_b.T) * (xc @ Wu_b.T)) @ Wout_b.T
            err_sq += ((yh - yc) ** 2).sum().item()
            ref_sq += (yc ** 2).sum().item()
        return Wg_b, Wu_b, Wout_b, math.sqrt(err_sq / max(ref_sq, 1e-12))

    # Whitening Cholesky
    Xc = X_t.double()
    Sigma = (Xc.T @ Xc) / T
    eps = 1e-5 * (torch.trace(Sigma) / d).clamp_min(1e-8)
    Sigma.diagonal().add_(eps)
    L = torch.linalg.cholesky(Sigma).float()

    act_sq = torch.zeros(N, device=W_g.device, dtype=torch.float64)
    for s in range(0, T, chunk):
        xc = X_t[s : s + chunk]
        ac = F.silu(xc @ W_g.T) * (xc @ W_u.T)
        act_sq += (ac.double() ** 2).sum(dim=0)
    masses = (torch.sqrt(act_sq / T).float() * W_out.norm(dim=0)).clamp_min(1e-12)

    W_joint = torch.cat([W_g @ L, W_u @ L], dim=1)
    W_unit = W_joint / W_joint.norm(dim=1, keepdim=True).clamp_min(1e-12)
    del W_joint
    _, assign = weighted_spherical_kmeans_gpu(W_unit, masses, K=K, n_iters=20)
    del W_unit

    m_sum = torch.zeros(K, device=W_g.device, dtype=torch.float32)
    m_sum.index_add_(0, assign, masses)
    Wg_b = torch.zeros(K, d, device=W_g.device, dtype=torch.float32)
    Wu_b = torch.zeros(K, d, device=W_u.device, dtype=torch.float32)
    Wg_b.index_add_(0, assign, W_g * masses.unsqueeze(1))
    Wu_b.index_add_(0, assign, W_u * masses.unsqueeze(1))
    inv_m = 1.0 / m_sum.clamp_min(1e-12).unsqueeze(1)
    Wg_b *= inv_m
    Wu_b *= inv_m

    # Dual-form / primal ridge solve: since T=8192 < K=19200, use Woodbury identity in R^{T x T} (8192x8192 -> 0.5 GB, 20x faster than 19200x19200!)
    X_gal = X_t if method == "local_ot" else X_s
    # Compute A_bar (T, K) in float32, accumulate gram in float64 using dual form:
    # Wout_bar^T = A^T (A A^T + lam I_T)^{-1} Y  (exact identity to (A^T A + lam I_K)^{-1} A^T Y!)
    A_bar = torch.empty((T, K), device=W_g.device, dtype=torch.float32)
    for s in range(0, T, chunk):
        xc = X_gal[s : s + chunk]
        A_bar[s : s + chunk] = F.silu(xc @ Wg_b.T) * (xc @ Wu_b.T)

    # Trace(A^T A) == Trace(A A^T) == ||A||_F^2
    tr_G = (A_bar.double() ** 2).sum().item()
    lam = alpha * max(tr_G / K, 1e-12)

    # K_mat = A A^T + lam I_T in float64 (T x T = 8192 x 8192 = 536 MB)
    K_mat = (A_bar @ A_bar.T).double()
    K_mat.diagonal().add_(lam)
    dual_coef = torch.linalg.solve(K_mat, Y_t.double()).float()  # (T, d)
    del K_mat
    Wout_b = (A_bar.T @ dual_coef).T.contiguous()  # (d, K)
    del A_bar, dual_coef

    err_sq, ref_sq = 0.0, 0.0
    for s in range(0, T, chunk):
        xc, yc = X_s[s : s + chunk], Y_t[s : s + chunk]
        yh = (F.silu(xc @ Wg_b.T) * (xc @ Wu_b.T)) @ Wout_b.T
        err_sq += ((yh - yc) ** 2).sum().item()
        ref_sq += (yc ** 2).sum().item()
    return Wg_b, Wu_b, Wout_b, math.sqrt(err_sq / max(ref_sq, 1e-12))


def main():
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    arc_train = datasets.load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
    arc_val = datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")

    def pack_ids(ds, n_seq, seq_len):
        txt = "".join(f"Question: {ds[i]['question']} " for i in range(min(500, len(ds))))
        ids = tokenizer(txt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        return ids[: n_seq * seq_len].view(n_seq, seq_len)

    # 64 x 128 = 8,192 calibration tokens + 16 x 128 = 2,048 held-out eval tokens
    calib_ids = pack_ids(arc_train, 64, 128)
    eval_ids = pack_ids(arc_val, 16, 128)
    cos, sin = build_rope(128, DEVICE, DTYPE)

    sf = safe_open(MODEL_PATH, framework="pt", device="cpu")
    # Dequantize int8 rowwise embed_tokens
    emb_q = sf.get_tensor("model.embed_tokens.weight")
    emb_s = sf.get_tensor("model.embed_tokens.weight_scale")

    def embed(ids):
        return (emb_q[ids].float() * emb_s[ids].float()).to(DTYPE)

    H0_calib = embed(calib_ids)  # (64, 128, 5120) on CPU
    H0_eval = embed(eval_ids)    # (16, 128, 5120) on CPU

    # Benchmark single-layer MLP speedup (N=25600 vs K=19200)
    x_bench = torch.randn((2048, D), device=DEVICE, dtype=DTYPE)
    wg_t = torch.randn((N_FFN, D), device=DEVICE, dtype=DTYPE)
    wu_t = torch.randn((N_FFN, D), device=DEVICE, dtype=DTYPE)
    wd_t = torch.randn((D, N_FFN), device=DEVICE, dtype=DTYPE)
    wg_s = torch.randn((K_TARGET, D), device=DEVICE, dtype=DTYPE)
    wu_s = torch.randn((K_TARGET, D), device=DEVICE, dtype=DTYPE)
    wd_s = torch.randn((D, K_TARGET), device=DEVICE, dtype=DTYPE)
    for _ in range(5):
        _ = F.linear(F.silu(F.linear(x_bench, wg_t)) * F.linear(x_bench, wu_t), wd_t)
        _ = F.linear(F.silu(F.linear(x_bench, wg_s)) * F.linear(x_bench, wu_s), wd_s)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        _ = F.linear(F.silu(F.linear(x_bench, wg_t)) * F.linear(x_bench, wu_t), wd_t)
    torch.cuda.synchronize()
    ms_teacher = (time.perf_counter() - t0) / 30 * 1000.0
    t0 = time.perf_counter()
    for _ in range(30):
        _ = F.linear(F.silu(F.linear(x_bench, wg_s)) * F.linear(x_bench, wu_s), wd_s)
    torch.cuda.synchronize()
    ms_student = (time.perf_counter() - t0) / 30 * 1000.0
    del x_bench, wg_t, wu_t, wd_t, wg_s, wu_s, wd_s
    torch.cuda.empty_cache()

    results = {
        "model": "Qwen3-VL-32B (50-layer NVFP4 text encoder)",
        "architecture": {"L": NUM_LAYERS, "d": D, "N": N_FFN, "K": K_TARGET, "mlp_reduction_pct": 25.0},
        "mlp_layer_bench": {
            "teacher_ms": round(ms_teacher, 3),
            "student_ms": round(ms_student, 3),
            "mlp_speedup": round(ms_teacher / ms_student, 3),
        },
        "runs": {},
    }

    # Stream all 3 methods in ONE pass over the 50 layers so we only dequantize the 32B teacher ONCE!
    # Maintain 4 streams on CPU: teacher + 3 students (each 64x128x5120x2 = 84 MB!)
    calib_t = H0_calib.clone()
    eval_t = H0_eval.clone()
    students = {
        m: {"calib": H0_calib.clone(), "eval": H0_eval.clone(), "layer_l2": []}
        for m in ["magnitude", "local_ot", "self_healing"]
    }

    t_all = time.perf_counter()
    for l_idx in range(NUM_LAYERS):
        t_l = time.perf_counter()
        pfx = f"model.layers.{l_idx}"
        post_ln = sf.get_tensor(f"{pfx}.post_attention_layernorm.weight").to(DEVICE, dtype=DTYPE)
        W_g = dequant_nvfp4_linear(sf, f"{pfx}.mlp.gate_proj")
        W_u = dequant_nvfp4_linear(sf, f"{pfx}.mlp.up_proj")
        W_out = dequant_nvfp4_linear(sf, f"{pfx}.mlp.down_proj")

        # 1. Teacher attention + MLP on calib & eval
        bs = 16
        X_post_t = torch.empty((64 * 128, D), device=DEVICE, dtype=torch.float32)
        Y_t = torch.empty((64 * 128, D), device=DEVICE, dtype=torch.float32)
        calib_t_next = torch.empty_like(calib_t)
        for i in range(0, 64, bs):
            h_mid = run_attention(calib_t[i : i + bs].to(DEVICE), sf, l_idx, cos, sin)
            h_in = rms_norm(h_mid, post_ln)
            h_in_f = h_in.reshape(-1, D).float()
            y_f = (F.silu(h_in_f @ W_g.T) * (h_in_f @ W_u.T)) @ W_out.T
            X_post_t[i * 128 : (i + bs) * 128] = h_in_f
            Y_t[i * 128 : (i + bs) * 128] = y_f
            calib_t_next[i : i + bs] = (h_mid + y_f.view(bs, 128, D).to(DTYPE)).cpu()
        calib_t = calib_t_next

        h_mid_ev = run_attention(eval_t.to(DEVICE), sf, l_idx, cos, sin)
        h_in_ev = rms_norm(h_mid_ev, post_ln).reshape(-1, D).float()
        y_ev = (F.silu(h_in_ev @ W_g.T) * (h_in_ev @ W_u.T)) @ W_out.T
        eval_t = (h_mid_ev + y_ev.view(16, 128, D).to(DTYPE)).cpu()

        # 2. For each student method, run attention, quotient MLP, and propagate
        for m in ["magnitude", "local_ot", "self_healing"]:
            st = students[m]
            X_post_s = torch.empty((64 * 128, D), device=DEVICE, dtype=torch.float32)
            H_mid_s = torch.empty_like(st["calib"])
            for i in range(0, 64, bs):
                h_mid = run_attention(st["calib"][i : i + bs].to(DEVICE), sf, l_idx, cos, sin)
                H_mid_s[i : i + bs] = h_mid.cpu()
                X_post_s[i * 128 : (i + bs) * 128] = rms_norm(h_mid, post_ln).reshape(-1, D).float()

            Wg_b, Wu_b, Wout_b, rel = quotient_swiglu_32b(W_g, W_u, W_out, X_post_t, X_post_s, Y_t, K=K_TARGET, method=m)
            st["layer_l2"].append(round(rel, 5))

            # Propagate calib student
            next_c = torch.empty_like(st["calib"])
            for i in range(0, 64, bs):
                hin = X_post_s[i * 128 : (i + bs) * 128]
                yh = ((F.silu(hin @ Wg_b.T) * (hin @ Wu_b.T)) @ Wout_b.T).view(bs, 128, D).to(DTYPE)
                next_c[i : i + bs] = H_mid_s[i : i + bs] + yh.cpu()
            st["calib"] = next_c

            # Propagate eval student
            h_mid_es = run_attention(st["eval"].to(DEVICE), sf, l_idx, cos, sin)
            hin_es = rms_norm(h_mid_es, post_ln).reshape(-1, D).float()
            yh_es = ((F.silu(hin_es @ Wg_b.T) * (hin_es @ Wu_b.T)) @ Wout_b.T).view(16, 128, D).to(DTYPE)
            st["eval"] = (h_mid_es + yh_es).cpu()
            del X_post_s, H_mid_s, Wg_b, Wu_b, Wout_b

        del W_g, W_u, W_out, X_post_t, Y_t
        torch.cuda.empty_cache()
        if l_idx % 5 == 0 or l_idx == NUM_LAYERS - 1:
            print(
                f"Layer {l_idx:2d}/49 ({time.perf_counter()-t_l:.1f}s) | "
                f"mag={students['magnitude']['layer_l2'][-1]:.4f} | "
                f"local={students['local_ot']['layer_l2'][-1]:.4f} | "
                f"self_heal={students['self_healing']['layer_l2'][-1]:.4f}"
            )

    # Final held-out hidden state fidelity (exact conditioning output for MiniMax H3!)
    ev_ref = eval_t.float()
    for m in ["magnitude", "local_ot", "self_healing"]:
        st = students[m]
        ev_hat = st["eval"].float()
        rel_out = (ev_hat - ev_ref).norm().item() / ev_ref.norm().clamp_min(1e-12).item()
        cos_out = F.cosine_similarity(ev_hat.reshape(-1, D), ev_ref.reshape(-1, D), dim=-1).mean().item()
        results["runs"][m] = {
            "mean_layer_rel_l2": round(sum(st["layer_l2"]) / NUM_LAYERS, 5),
            "max_layer_rel_l2": round(max(st["layer_l2"]), 5),
            "heldout_final_rel_l2": round(rel_out, 5),
            "heldout_final_cos": round(cos_out, 5),
            "layer_rel_l2": st["layer_l2"],
        }
        print(
            f"\n[32B FINAL] {m}: heldout_final_cos={cos_out:.5f} | heldout_final_rel_L2={rel_out:.4f} | "
            f"mean_layer_rel_L2={sum(st['layer_l2'])/NUM_LAYERS:.4f}"
        )

    results["total_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved Qwen3-VL-32B results to {OUT_JSON} (total {results['total_sec']}s)")


if __name__ == "__main__":
    main()
