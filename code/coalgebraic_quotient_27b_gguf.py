#!/usr/bin/env python3
"""
Coalgebraic Quotienting with weighted clustering and Galerkin refitting
Sampled SwiGLU Quotienting Benchmark on a 27B Qwen3.5-Architecture Hybrid Decoder LLM (GGUF IQ2-IQ4).

Streams 1 block at a time directly from GGUF via gguf.quants.dequantize (<2 GB peak VRAM on RTX 4080):
  - Evaluates Magnitude Pruning vs Whitened OT + Galerkin Pullback at -25% MLP width (17408 -> 13056)
    across 14 of 65 blocks using synthetic calibration and evaluation inputs
  - Measures held-out functional rel_L2 & cosine similarity on disjoint probe tokens + MLP compute speedup.

Author: Bardia Shahrestani
"""

import json
import math
import os
import time
from pathlib import Path

import gguf
import torch
import torch.nn.functional as F

GGUF_PATH = os.environ.get(
    "GGUF_27B_PATH",
    "model.gguf",
)
OUT_JSON = Path(__file__).resolve().parents[1] / Path("out/qwen35_27b_gguf_results.json")

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16
D = 5120
N_FFN = 17408
K_TARGET = 13056  # -25% MLP width (multiple of 256)


@torch.no_grad()
def weighted_spherical_kmeans_gpu(X_unit: torch.Tensor, masses: torch.Tensor, K: int, n_iters: int = 20):
    N, _ = X_unit.shape
    top_idx = torch.topk(masses, k=K, largest=True).indices
    C = X_unit[top_idx].clone()
    assign = torch.full((N,), -1, dtype=torch.long, device=X_unit.device)  # No previous assignment on pass one.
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
def eval_layer_pair(W_g, W_u, W_out, X_cal, X_val, K: int, alpha: float = 1e-3):
    N, d = W_g.shape
    T = X_cal.shape[0]
    chunk = 1024

    # Teacher outputs on calib and held-out val
    Y_cal = torch.empty((T, d), device=DEVICE, dtype=torch.float32)
    act_sq = torch.zeros(N, device=DEVICE, dtype=torch.float64)
    for s in range(0, T, chunk):
        xc = X_cal[s : s + chunk]
        ac = F.silu(xc @ W_g.T) * (xc @ W_u.T)
        act_sq += (ac.double() ** 2).sum(dim=0)
        Y_cal[s : s + chunk] = ac @ W_out.T

    Y_val = (F.silu(X_val @ W_g.T) * (X_val @ W_u.T)) @ W_out.T
    y_val_norm = Y_val.norm().clamp_min(1e-12).item()

    # 1. Magnitude Pruning baseline
    keep = torch.topk(W_out.norm(dim=0), k=K, largest=True).indices.sort().values
    yh_mag = (F.silu(X_val @ W_g[keep].T) * (X_val @ W_u[keep].T)) @ W_out[:, keep].T
    mag_rel = (yh_mag - Y_val).norm().item() / y_val_norm
    mag_cos = F.cosine_similarity(yh_mag, Y_val, dim=-1).mean().item()

    # 2. Whitened OT + Galerkin Pullback (dual Woodbury form since T=8192 < K=13056)
    Xc = X_cal.double()
    Sigma = (Xc.T @ Xc) / T
    eps = 1e-5 * (torch.trace(Sigma) / d).clamp_min(1e-8)
    Sigma.diagonal().add_(eps)
    L = torch.linalg.cholesky(Sigma).float()

    masses = (torch.sqrt(act_sq / T).float() * W_out.norm(dim=0)).clamp_min(1e-12)
    W_joint = torch.cat([W_g @ L, W_u @ L], dim=1)
    W_unit = W_joint / W_joint.norm(dim=1, keepdim=True).clamp_min(1e-12)
    del W_joint
    _, assign = weighted_spherical_kmeans_gpu(W_unit, masses, K=K, n_iters=20)
    del W_unit

    m_sum = torch.zeros(K, device=DEVICE, dtype=torch.float32)
    m_sum.index_add_(0, assign, masses)
    Wg_b = torch.zeros(K, d, device=DEVICE, dtype=torch.float32)
    Wu_b = torch.zeros(K, d, device=DEVICE, dtype=torch.float32)
    Wg_b.index_add_(0, assign, W_g * masses.unsqueeze(1))
    Wu_b.index_add_(0, assign, W_u * masses.unsqueeze(1))
    inv_m = 1.0 / m_sum.clamp_min(1e-12).unsqueeze(1)
    Wg_b *= inv_m
    Wu_b *= inv_m

    A_bar = torch.empty((T, K), device=DEVICE, dtype=torch.float32)
    for s in range(0, T, chunk):
        xc = X_cal[s : s + chunk]
        A_bar[s : s + chunk] = F.silu(xc @ Wg_b.T) * (xc @ Wu_b.T)
    tr_G = (A_bar.double() ** 2).sum().item()
    lam = alpha * max(tr_G / K, 1e-12)
    K_mat = (A_bar @ A_bar.T).double()
    K_mat.diagonal().add_(lam)
    dual_coef = torch.linalg.solve(K_mat, Y_cal.double()).float()
    del K_mat
    Wout_b = (A_bar.T @ dual_coef).T.contiguous()
    del A_bar, dual_coef

    yh_ot = (F.silu(X_val @ Wg_b.T) * (X_val @ Wu_b.T)) @ Wout_b.T
    ot_rel = (yh_ot - Y_val).norm().item() / y_val_norm
    ot_cos = F.cosine_similarity(yh_ot, Y_val, dim=-1).mean().item()
    return {
        "mag_rel_l2": round(mag_rel, 5),
        "mag_cos": round(mag_cos, 5),
        "ot_galerkin_rel_l2": round(ot_rel, 5),
        "ot_galerkin_cos": round(ot_cos, 5),
    }


def main():
    torch.manual_seed(42)
    reader = gguf.GGUFReader(GGUF_PATH)
    tensors = {t.name: t for t in reader.tensors}

    # Synthetic probe distribution (power-law spectrum, effective rank ~128 in R^5120)
    gen = torch.Generator(device="cpu").manual_seed(42)
    U_basis = torch.randn((D, 256), generator=gen) / math.sqrt(256)
    decay = torch.tensor([1.0 / ((i + 1) ** 0.75) for i in range(256)])
    def sample_tokens(n):
        z = torch.randn((n, 256), generator=gen) * decay
        x = z @ U_basis.T + 0.02 * torch.randn((n, D), generator=gen)
        return F.rms_norm(x, (D,)).to(DEVICE)

    X_cal = sample_tokens(8192)
    X_val = sample_tokens(1024)

    # Benchmark single-layer BF16 MLP speedup (N=17408 -> K=13056)
    xb = torch.randn((2048, D), device=DEVICE, dtype=DTYPE)
    wg_t = torch.randn((N_FFN, D), device=DEVICE, dtype=DTYPE)
    wu_t = torch.randn((N_FFN, D), device=DEVICE, dtype=DTYPE)
    wd_t = torch.randn((D, N_FFN), device=DEVICE, dtype=DTYPE)
    wg_s = torch.randn((K_TARGET, D), device=DEVICE, dtype=DTYPE)
    wu_s = torch.randn((K_TARGET, D), device=DEVICE, dtype=DTYPE)
    wd_s = torch.randn((D, K_TARGET), device=DEVICE, dtype=DTYPE)
    for _ in range(5):
        _ = F.linear(F.silu(F.linear(xb, wg_t)) * F.linear(xb, wu_t), wd_t)
        _ = F.linear(F.silu(F.linear(xb, wg_s)) * F.linear(xb, wu_s), wd_s)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        _ = F.linear(F.silu(F.linear(xb, wg_t)) * F.linear(xb, wu_t), wd_t)
    torch.cuda.synchronize()
    ms_t = (time.perf_counter() - t0) / 30 * 1000.0
    t0 = time.perf_counter()
    for _ in range(30):
        _ = F.linear(F.silu(F.linear(xb, wg_s)) * F.linear(xb, wu_s), wd_s)
    torch.cuda.synchronize()
    ms_s = (time.perf_counter() - t0) / 30 * 1000.0
    del xb, wg_t, wu_t, wd_t, wg_s, wu_s, wd_s
    torch.cuda.empty_cache()

    # Evaluate across 14 sampled layers covering full depth 0..64 (0, 5, 10, ..., 60, 64)
    layer_indices = list(range(0, 65, 5)) + [64]
    layer_indices = sorted(set(layer_indices))
    per_layer = {}
    t_all = time.perf_counter()
    for l_idx in layer_indices:
        tg = tensors[f"blk.{l_idx}.ffn_gate.weight"]
        tu = tensors[f"blk.{l_idx}.ffn_up.weight"]
        td = tensors[f"blk.{l_idx}.ffn_down.weight"]
        W_g = torch.from_numpy(gguf.quants.dequantize(tg.data, tg.tensor_type).copy()).to(DEVICE)
        W_u = torch.from_numpy(gguf.quants.dequantize(tu.data, tu.tensor_type).copy()).to(DEVICE)
        W_out = torch.from_numpy(gguf.quants.dequantize(td.data, td.tensor_type).copy()).to(DEVICE)
        res = eval_layer_pair(W_g, W_u, W_out, X_cal, X_val, K=K_TARGET)
        res["quant_types"] = [tg.tensor_type.name, tu.tensor_type.name, td.tensor_type.name]
        per_layer[str(l_idx)] = res
        print(
            f"Layer {l_idx:2d}/64 ({tg.tensor_type.name}/{tu.tensor_type.name}/{td.tensor_type.name}) | "
            f"mag: rel_L2={res['mag_rel_l2']:.4f} cos={res['mag_cos']:.4f} | "
            f"OT+Gal: rel_L2={res['ot_galerkin_rel_l2']:.4f} cos={res['ot_galerkin_cos']:.4f}"
        )
        del W_g, W_u, W_out
        torch.cuda.empty_cache()

    vals = list(per_layer.values())
    summary = {
        "model": "27B Qwen3.5-architecture hybrid decoder LLM (GGUF mixed IQ2-IQ4)",
        "architecture": {"L": 65, "d": D, "N": N_FFN, "K": K_TARGET, "mlp_reduction_pct": 25.0},
        "mlp_layer_bench": {
            "teacher_ms": round(ms_t, 3),
            "student_ms": round(ms_s, 3),
            "mlp_speedup": round(ms_t / ms_s, 3),
        },
        "summary": {
            "layers_evaluated": len(vals),
            "mag_mean_rel_l2": round(sum(v["mag_rel_l2"] for v in vals) / len(vals), 5),
            "mag_mean_cos": round(sum(v["mag_cos"] for v in vals) / len(vals), 5),
            "ot_galerkin_mean_rel_l2": round(sum(v["ot_galerkin_rel_l2"] for v in vals) / len(vals), 5),
            "ot_galerkin_mean_cos": round(sum(v["ot_galerkin_cos"] for v in vals) / len(vals), 5),
            "total_sec": round(time.perf_counter() - t_all, 1),
        },
        "per_layer": per_layer,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n27B GGUF Summary: {summary['summary']}")
    print(f"Saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
