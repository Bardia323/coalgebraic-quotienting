#!/usr/bin/env python3
"""
Head-to-head training-free structural compression baselines on Qwen3-4B (36 layers, SwiGLU, BF16)
at exact same -25% (K=7296) and -50% (K=4864) MLP width reduction as Coalgebraic Quotienting:
  1. Structured Wanda (Sun et al., ICLR 2024): top-K neurons by RMS(A_i) * ||W_down[:, i]||_2
  2. OT Weight-Space Merging (No Galerkin): whitened OT barycenter + linear transport folding of W_down
  3. Data-Whitened Low-Rank SVD (ASVD/SliceGPT-style): rank-r whitened SVD of W_down matching exact MLP budget

Evaluated on the exact same held-out ARC-Challenge val PPL and ARC-Easy test 200-Q accuracy.
Author: Bardia Shahrestani
"""

import gc
import json
import math
import time
from pathlib import Path

import datasets
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from coalgebraic_quotient_qwen3_4b import (
    DEVICE,
    DTYPE,
    MODEL_PATH,
    TOKENIZER_DIR,
    benchmark_throughput,
    build_calibration_and_eval_data,
    build_qwen3_4b_config,
    evaluate_arc_accuracy,
    evaluate_ppl,
    load_fresh_model,
    replace_mlp,
    weighted_spherical_kmeans_gpu,
)

OUT_JSON = Path(__file__).resolve().parents[1] / Path("out/qwen3_4b_baselines.json")


@torch.no_grad()
def run_baseline(model: Qwen3ForCausalLM, calib_ids: torch.Tensor, K: int, method: str, batch_size: int = 16):
    """Stream calibration inputs layer-by-layer and apply baseline structural compression."""
    model.eval()
    n_seq, seq_len = calib_ids.shape
    d = model.config.hidden_size
    pos_ids_base = torch.arange(seq_len, device=DEVICE).unsqueeze(0)

    X_teacher = torch.empty((n_seq, seq_len, d), dtype=DTYPE, device="cpu")
    for i in range(0, n_seq, batch_size):
        X_teacher[i : i + batch_size] = model.model.embed_tokens(calib_ids[i : i + batch_size].to(DEVICE)).cpu()

    layer_rel_l2 = []
    for l_idx, layer in enumerate(model.model.layers):
        X_post_t = torch.empty((n_seq * seq_len, d), dtype=torch.float32, device=DEVICE)
        Y_t = torch.empty((n_seq * seq_len, d), dtype=torch.float32, device=DEVICE)
        X_next = torch.empty_like(X_teacher)

        for i in range(0, n_seq, batch_size):
            bs = min(batch_size, n_seq - i)
            h = X_teacher[i : i + bs].to(DEVICE)
            pos_ids = pos_ids_base.expand(bs, -1)
            pos_emb = model.model.rotary_emb(h, pos_ids)
            res = h
            attn_out, _ = layer.self_attn(
                hidden_states=layer.input_layernorm(h),
                attention_mask=None,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
                use_cache=False,
            )
            h_mid = res + attn_out
            h_in = layer.post_attention_layernorm(h_mid)
            h_out = layer.mlp(h_in)
            X_next[i : i + bs] = (h_mid + h_out).cpu()
            X_post_t[i * seq_len : (i + bs) * seq_len] = h_in.reshape(-1, d).float()
            Y_t[i * seq_len : (i + bs) * seq_len] = h_out.reshape(-1, d).float()

        W_g = layer.mlp.gate_proj.weight.float()
        W_u = layer.mlp.up_proj.weight.float()
        W_out = layer.mlp.down_proj.weight.float()
        N = W_g.shape[0]
        T = X_post_t.shape[0]
        chunk = 2048

        # Compute RMS activation energy per neuron
        act_sq = torch.zeros(N, device=DEVICE, dtype=torch.float64)
        for s in range(0, T, chunk):
            xc = X_post_t[s : s + chunk]
            ac = F.silu(xc @ W_g.T) * (xc @ W_u.T)
            act_sq += (ac.double() ** 2).sum(dim=0)
        act_rms = torch.sqrt(act_sq / T).float()
        masses = (act_rms * W_out.norm(dim=0)).clamp_min(1e-12)

        if method == "wanda_struct":
            # Structured Wanda (Sun et al., ICLR 2024): top-K by RMS(A_i) * ||W_down[:, i]||_2
            keep = torch.topk(masses, k=K, largest=True).indices.sort().values
            Wg_b, Wu_b, Wout_b = W_g[keep].clone(), W_u[keep].clone(), W_out[:, keep].clone()
            replace_mlp(layer, Wg_b, Wu_b, Wout_b)

        elif method == "ot_linear_merge":
            # Whitened OT barycenter + linear weight-space folding of W_down (NO Galerkin pullback!)
            Xc = X_post_t.double()
            Sigma = (Xc.T @ Xc) / T
            Sigma.diagonal().add_(1e-5 * (torch.trace(Sigma) / d).clamp_min(1e-8))
            L = torch.linalg.cholesky(Sigma).float()
            W_joint = torch.cat([W_g @ L, W_u @ L], dim=1)
            W_unit = W_joint / W_joint.norm(dim=1, keepdim=True).clamp_min(1e-12)
            _, assign = weighted_spherical_kmeans_gpu(W_unit, masses, K=K, n_iters=25)

            m_sum = torch.zeros(K, device=DEVICE, dtype=torch.float32)
            m_sum.index_add_(0, assign, masses)
            Wg_b = torch.zeros(K, d, device=DEVICE, dtype=torch.float32)
            Wu_b = torch.zeros(K, d, device=DEVICE, dtype=torch.float32)
            Wout_b = torch.zeros(d, K, device=DEVICE, dtype=torch.float32)
            Wg_b.index_add_(0, assign, W_g * masses.unsqueeze(1))
            Wu_b.index_add_(0, assign, W_u * masses.unsqueeze(1))
            # Linear transport folding of outgoing weights: sum columns assigned to cluster k
            Wout_b.index_add_(1, assign, W_out)
            inv_m = 1.0 / m_sum.clamp_min(1e-12).unsqueeze(1)
            Wg_b *= inv_m
            Wu_b *= inv_m
            replace_mlp(layer, Wg_b, Wu_b, Wout_b)

        elif method == "whitened_svd":
            # Data-Whitened Low-Rank SVD (ASVD-style): factorize W_gate, W_up, W_down via whitened SVD
            # Total original MLP params = 3 * N * d. Budget = 3 * K * d.
            # Replacing each (N x d) with rank r uses r*(N + d) params -> 3 * r * (N + d) = 3 * K * d
            # => r = int(K * d / (N + d))
            r = int(round(K * d / (N + d)))
            Xc = X_post_t.double()
            Sigma = (Xc.T @ Xc) / T
            Sigma.diagonal().add_(1e-5 * (torch.trace(Sigma) / d).clamp_min(1e-8))
            L = torch.linalg.cholesky(Sigma)  # d x d
            L_inv = torch.linalg.inv(L).float()
            L_f = L.float()

            def factor_in(W):
                # W @ L = U S V^T -> W ≈ (U_r S_r) @ (V_r^T L^{-1})
                U, S, Vh = torch.linalg.svd(W @ L_f, full_matrices=False)
                B = (U[:, :r] * S[:r].unsqueeze(0))  # (N, r)
                A = Vh[:r, :] @ L_inv                # (r, d)
                return B @ A  # reconstruct low-rank weight for exact functional eval

            Wg_lr = factor_in(W_g)
            Wu_lr = factor_in(W_u)

            # Whitened SVD of W_down using post-activation covariance (exact ASVD on down_proj)
            # Use diagonal RMS whitening S_a = diag(act_rms) for tractable N x d SVD
            U, S, Vh = torch.linalg.svd(W_out * act_rms.unsqueeze(0), full_matrices=False)
            Wout_lr = (U[:, :r] * S[:r].unsqueeze(0)) @ (Vh[:r, :] / act_rms.clamp_min(1e-8).unsqueeze(0))

            layer.mlp.gate_proj.weight.data.copy_(Wg_lr.to(DTYPE))
            layer.mlp.up_proj.weight.data.copy_(Wu_lr.to(DTYPE))
            layer.mlp.down_proj.weight.data.copy_(Wout_lr.to(DTYPE))

        # Measure local rel_L2
        err_sq, ref_sq = 0.0, 0.0
        for s in range(0, T, chunk):
            xc = X_post_t[s : s + chunk].to(DTYPE)
            yc = Y_t[s : s + chunk]
            yh = layer.mlp(xc).float()
            err_sq += ((yh - yc) ** 2).sum().item()
            ref_sq += (yc ** 2).sum().item()
        layer_rel_l2.append(round(math.sqrt(err_sq / max(ref_sq, 1e-12)), 5))

        X_teacher = X_next
        del X_post_t, Y_t, W_g, W_u, W_out
        torch.cuda.empty_cache()

    return layer_rel_l2


def main():
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    calib_ids, ppl_ids, mc_items = build_calibration_and_eval_data(tokenizer)
    sd_cpu = load_file(MODEL_PATH, device="cpu")
    cfg = build_qwen3_4b_config()

    results = {"model": "Qwen3-4B", "runs": {}}
    for pct, K in [(25, 7296), (50, 4864)]:
        for method in ["wanda_struct", "ot_linear_merge", "whitened_svd"]:
            name = f"{method}_{pct}"
            print(f"\n=== Running {name} (-{pct}% MLP budget, K={K}) ===")
            model = load_fresh_model(cfg, sd_cpu)
            t0 = time.perf_counter()
            l2s = run_baseline(model, calib_ids, K=K, method=method)
            comp_s = time.perf_counter() - t0
            ppl = evaluate_ppl(model, ppl_ids)
            arc = evaluate_arc_accuracy(model, tokenizer, mc_items)
            results["runs"][name] = {
                "method": method,
                "mlp_reduction_pct": float(pct),
                "K_equiv": K,
                "compress_sec": round(comp_s, 1),
                "mean_layer_rel_l2": round(sum(l2s) / len(l2s), 5),
                "ppl": round(ppl, 4),
                "arc_easy_acc": round(arc * 100, 2),
                "layer_rel_l2": l2s,
            }
            print(f"{name}: PPL={ppl:.4f} | ARC={arc*100:.2f}% | mean_rel_L2={sum(l2s)/len(l2s):.4f} | comp={comp_s:.1f}s")
            del model
            gc.collect()
            torch.cuda.empty_cache()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved baselines to {OUT_JSON}")


if __name__ == "__main__":
    main()
