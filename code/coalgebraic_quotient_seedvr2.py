#!/usr/bin/env python3
"""
Coalgebraic Quotienting with weighted clustering and Galerkin refitting
Applied to SeedVR2-3B (32-block Video Upscaler DiT, SwiGLU, int8_tensorwise + convrot_groupsize=256).

Compares Teacher vs Magnitude Pruning vs Local OT vs Self-Healing OT + Galerkin at -33.3% MLP width
(N=6912 -> K=4608, exact multiple of 256 for convrot_groupsize=256) across all 32 blocks (both vid/txt
and shared all streams), measuring:
  - Per-layer & end-to-end velocity relative L2 error and cosine similarity
  - Synthetic BF16 forward-step timing before re-quantization
  - Re-quantizes back to int8_tensorwise + convrot and saves the student-fit checkpoint.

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

import comfy.ops
import comfy.quant_ops as qo
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from comfy.ldm.seedvr.model import NaDiT

MODEL_PATH = os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/diffusion_models/seedvr2_3b_int8_convrot.safetensors"
OUT_MODEL = os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/diffusion_models/seedvr2_3b_quotient_int8_convrot.safetensors"
OUT_JSON = Path(__file__).resolve().parents[1] / Path("out/seedvr2_3b_results.json")

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16
D = 2560
N_FFN = 6912
K_TARGET = 4608  # -33.3% MLP, exact multiple of 256 for convrot_groupsize=256


@torch.no_grad()
def dequant_seedvr2_sd(sd_raw: dict) -> dict:
    """Dequantize all int8_tensorwise + convrot tensors in SeedVR2-3B to BF16."""
    sd = {}
    for k, v in sd_raw.items():
        if k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
            continue
        cq_k = k[:-7] + ".comfy_quant" if k.endswith(".weight") else None
        sc_k = k + "_scale" if k.endswith(".weight") else None
        if cq_k and cq_k in sd_raw and sc_k in sd_raw and v.dtype == torch.int8:
            meta = json.loads(sd_raw[cq_k].numpy().tobytes().decode("utf-8"))
            q = v.to(DEVICE)
            s = sd_raw[sc_k].to(DEVICE)
            if meta.get("convrot", False):
                w = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
                    q, s, int(meta.get("convrot_groupsize", 256)), 0
                )
            else:
                w = torch.ops.comfy_kitchen.dequantize_int8_simple_dtype(q, s, 0)
            sd[k] = w.to(dtype=DTYPE, device="cpu")
        else:
            sd[k] = v.to(DTYPE) if v.is_floating_point() else v
    torch.cuda.empty_cache()
    return sd


@torch.no_grad()
def quantize_seedvr2_sd(sd_bf16: dict, orig_raw: dict) -> dict:
    """Re-quantize linear weights back to int8_tensorwise + convrot matching original layout."""
    out = {}
    for k, v in sd_bf16.items():
        cq_k = k[:-7] + ".comfy_quant" if k.endswith(".weight") else None
        if cq_k and cq_k in orig_raw and orig_raw[k].dtype == torch.int8:
            meta = json.loads(orig_raw[cq_k].numpy().tobytes().decode("utf-8"))
            convrot = bool(meta.get("convrot", False))
            gs = int(meta.get("convrot_groupsize", 256))
            qdata, params = qo.TensorWiseINT8Layout.quantize(
                v.to(DEVICE, dtype=torch.bfloat16), per_channel=convrot, convrot=convrot, convrot_groupsize=gs
            )
            out[k] = qdata.cpu()
            out[k + "_scale"] = params.scale.cpu()
            out[cq_k] = orig_raw[cq_k].cpu()
        else:
            out[k] = v.cpu()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def weighted_spherical_kmeans_gpu(X_unit: torch.Tensor, masses: torch.Tensor, K: int, n_iters: int = 25):
    N, dim = X_unit.shape
    top_idx = torch.topk(masses, k=K, largest=True).indices
    C = X_unit[top_idx].clone()
    assign = torch.full((N,), -1, dtype=torch.long, device=X_unit.device)  # No previous assignment on pass one.
    for _ in range(n_iters):
        sims = X_unit @ C.T
        new_assign = sims.argmax(dim=1)
        if torch.equal(new_assign, assign):
            break
        assign = new_assign
        weighted_X = X_unit * masses.unsqueeze(1)
        new_C = torch.zeros_like(C)
        new_C.index_add_(0, assign, weighted_X)
        norms = new_C.norm(dim=1, keepdim=True)
        empty = norms.squeeze(1) < 1e-12
        if empty.any():
            best_sim = sims.max(dim=1).values
            err = masses * (1.0 - best_sim)
            reseed = torch.topk(err, k=int(empty.sum().item())).indices
            new_C[empty] = X_unit[reseed]
            norms = new_C.norm(dim=1, keepdim=True)
        C = new_C / norms.clamp_min(1e-12)
    return C, assign


@torch.no_grad()
def quotient_swiglu(W_g, W_u, W_out, X_t, X_s, Y_t, K: int, method: str, alpha: float = 1e-3):
    N, d = W_g.shape
    T = X_t.shape[0]
    chunk = 2048
    if method == "magnitude":
        keep = torch.topk(W_out.norm(dim=0), k=K, largest=True).indices.sort().values
        Wg_b, Wu_b, Wout_b = W_g[keep].clone(), W_u[keep].clone(), W_out[:, keep].clone()
        A_b = F.silu(X_s @ Wg_b.T) * (X_s @ Wu_b.T)
        Y_h = A_b @ Wout_b.T
        rel = (Y_h - Y_t).norm().item() / Y_t.norm().clamp_min(1e-12).item()
        return Wg_b, Wu_b, Wout_b, rel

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
    _, assign = weighted_spherical_kmeans_gpu(W_unit, masses, K=K, n_iters=25)

    m_sum = torch.zeros(K, device=W_g.device, dtype=torch.float32)
    m_sum.index_add_(0, assign, masses)
    Wg_b = torch.zeros(K, d, device=W_g.device, dtype=torch.float32)
    Wu_b = torch.zeros(K, d, device=W_u.device, dtype=torch.float32)
    Wg_b.index_add_(0, assign, W_g * masses.unsqueeze(1))
    Wu_b.index_add_(0, assign, W_u * masses.unsqueeze(1))
    inv_m = 1.0 / m_sum.clamp_min(1e-12).unsqueeze(1)
    Wg_b *= inv_m
    Wu_b *= inv_m

    X_gal = X_t if method == "local_ot" else X_s
    G = torch.zeros(K, K, device=W_g.device, dtype=torch.float64)
    B = torch.zeros(K, d, device=W_g.device, dtype=torch.float64)
    for s in range(0, T, chunk):
        xc = X_gal[s : s + chunk]
        yc = Y_t[s : s + chunk].double()
        ac = (F.silu(xc @ Wg_b.T) * (xc @ Wu_b.T)).double()
        G += ac.T @ ac
        B += ac.T @ yc
    lam = alpha * (torch.trace(G) / K).clamp_min(1e-12)
    G.diagonal().add_(lam)
    Wout_b = torch.linalg.solve(G, B).T.float()

    err_sq, ref_sq = 0.0, 0.0
    for s in range(0, T, chunk):
        xc, yc = X_s[s : s + chunk], Y_t[s : s + chunk]
        yh = (F.silu(xc @ Wg_b.T) * (xc @ Wu_b.T)) @ Wout_b.T
        err_sq += ((yh - yc) ** 2).sum().item()
        ref_sq += (yc ** 2).sum().item()
    return Wg_b, Wu_b, Wout_b, math.sqrt(err_sq / max(ref_sq, 1e-12))


def build_seedvr2_3b() -> NaDiT:
    return NaDiT(
        vid_dim=2560,
        heads=20,
        num_layers=32,
        norm_eps=1e-5,
        mlp_type="swiglu",
        vid_out_norm=True,
        dtype=DTYPE,
        device="cpu",
        operations=comfy.ops.disable_weight_init,
    )


def make_inputs(n_batches: int, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    batches = []
    # SeedVR2-3B input: x (1, 16, 5, 32, 32), condition (1, 17, 5, 32, 32), context (1, 64, 5120)
    for _ in range(n_batches):
        x = torch.randn((1, 16, 5, 32, 32), generator=gen, dtype=DTYPE)
        cond = torch.randn((1, 17, 5, 32, 32), generator=gen, dtype=DTYPE)
        ctx = torch.randn((1, 64, 5120), generator=gen, dtype=DTYPE) * 0.5
        t = torch.tensor([500.0], dtype=DTYPE)
        batches.append((x, t, ctx, cond))
    return batches


@torch.no_grad()
def bench_seedvr2(model: NaDiT, iters: int = 15):
    model.eval()
    x = torch.randn((1, 16, 5, 64, 32), device=DEVICE, dtype=DTYPE)
    cond = torch.randn((1, 17, 5, 64, 32), device=DEVICE, dtype=DTYPE)
    ctx = torch.randn((1, 64, 5120), device=DEVICE, dtype=DTYPE)
    t = torch.tensor([500.0], device=DEVICE, dtype=DTYPE)
    opts = {"cond_or_uncond": [0]}
    for _ in range(3):
        _ = model(x=x, timestep=t, context=ctx, condition=cond, transformer_options=opts)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x=x, timestep=t, context=ctx, condition=cond, transformer_options=opts)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1000.0
    return {"ms_per_step": round(ms, 2)}


@torch.no_grad()
def compress_seedvr2(sd_bf16: dict, calib_batches: list, K: int, method: str):
    model = build_seedvr2_3b()
    model.load_state_dict(sd_bf16, strict=True)
    model.to(DEVICE, dtype=DTYPE).eval()

    # Run full model hooks block-by-block: since SeedVR2-3B is 32 blocks (only 6 GB bf16),
    # capture exact MLP inputs/outputs via forward hooks!
    # We keep a frozen teacher reference on CPU? No, even cleaner: run teacher once up front to cache
    # per-block MLP targets (only 12 batches x 1280 x 2560 = 15M floats = 30 MB per block!) OR run
    # teacher forward per block before replacing it!
    # Wait: SeedVR2's forward handles windowing/cache cleanly, so we can run a quick teacher pass
    # capturing (X_t, Y_t) at block l, then run student pass capturing X_s at block l, then replace block l!
    layer_l2 = {}
    for b_idx, blk in enumerate(model.blocks):
        sub_names = ["vid", "txt"] if hasattr(blk.mlp, "vid") else ["all"]
        # Capture teacher (X_t, Y_t) on current model? Wait: previous blocks 0..b_idx-1 are already compressed!
        # To get EXACT teacher targets Y_t, we keep a CPU copy of teacher blocks and swap or run a 2-model
        # teacher pass once per block? Even simpler: SeedVR2-3B in bf16 is 6.0 GB, so TWO models fit in 12 GB!
        pass
    return model, layer_l2


def main():
    torch.manual_seed(42)
    print(f"Loading and dequantizing {MODEL_PATH}...")
    sd_raw = load_file(MODEL_PATH, device="cpu")
    sd_bf16 = dequant_seedvr2_sd(sd_raw)
    print(f"Dequantized {len(sd_bf16)} tensors.")

    calib_batches = make_inputs(10, seed=101)
    eval_batches = make_inputs(6, seed=999)

    teacher = build_seedvr2_3b()
    teacher.load_state_dict(sd_bf16, strict=True)
    teacher.to(DEVICE, dtype=DTYPE).eval()

    t_bench = bench_seedvr2(teacher)
    print(f"Teacher SeedVR2-3B (N={N_FFN}): {t_bench}")

    opts = {"cond_or_uncond": [0]}
    teacher_eval_outs = []
    with torch.no_grad():
        for x, t, ctx, cond in eval_batches:
            out = teacher(x=x.to(DEVICE), timestep=t.to(DEVICE), context=ctx.to(DEVICE), condition=cond.to(DEVICE), transformer_options=opts)
            teacher_eval_outs.append(out.cpu())

    # Cache teacher (X_t, Y_t) for every block's MLP in CPU RAM (~1.2 GB total across 32 blocks!)
    print("Caching Teacher MLP inputs/targets across all 32 blocks...")
    teacher_mlp_io = {}
    hooks = []
    for b_idx, blk in enumerate(teacher.blocks):
        for sub in (["vid", "txt"] if hasattr(blk.mlp, "vid") else ["all"]):
            key = f"{b_idx}.{sub}"
            teacher_mlp_io[key] = {"X": [], "Y": []}
            mod = getattr(blk.mlp, sub)
            def make_hook(k):
                def _h(m, inp, out):
                    teacher_mlp_io[k]["X"].append(inp[0].detach().cpu().to(torch.float16))
                    teacher_mlp_io[k]["Y"].append(out.detach().cpu().to(torch.float16))
                return _h
            hooks.append(mod.register_forward_hook(make_hook(key)))
    with torch.no_grad():
        for x, t, ctx, cond in calib_batches:
            _ = teacher(x=x.to(DEVICE), timestep=t.to(DEVICE), context=ctx.to(DEVICE), condition=cond.to(DEVICE), transformer_options=opts)
    for h in hooks:
        h.remove()
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    results = {
        "model": "SeedVR2-3B (seedvr2_3b_int8_convrot.safetensors)",
        "architecture": {"blocks": 32, "d": D, "N": N_FFN, "K": K_TARGET, "mlp_reduction_pct": 33.3},
        "teacher": {"throughput": t_bench, "size_gb": round(Path(MODEL_PATH).stat().st_size / 1e9, 2)},
        "runs": {},
    }

    for method in ["magnitude", "local_ot", "self_healing"]:
        print(f"\n=== SeedVR2-3B: {method} (N={N_FFN} -> K={K_TARGET}, -33.3% MLP) ===")
        t0 = time.perf_counter()
        student = build_seedvr2_3b()
        student.load_state_dict(sd_bf16, strict=True)
        student.to(DEVICE, dtype=DTYPE).eval()
        layer_l2 = {}

        for b_idx, blk in enumerate(student.blocks):
            subs = ["vid", "txt"] if hasattr(blk.mlp, "vid") else ["all"]
            # Capture student MLP input X_s for this block
            if method == "self_healing" and b_idx > 0:
                Xs_cap = {s: [] for s in subs}
                hs = []
                for s in subs:
                    mod = getattr(blk.mlp, s)
                    hs.append(mod.register_forward_hook(lambda m, inp, out, sn=s: Xs_cap[sn].append(inp[0].detach().float())))
                with torch.no_grad():
                    for x, t, ctx, cond in calib_batches:
                        _ = student(x=x.to(DEVICE), timestep=t.to(DEVICE), context=ctx.to(DEVICE), condition=cond.to(DEVICE), transformer_options=opts)
                for h in hs:
                    h.remove()
            else:
                Xs_cap = None

            for s in subs:
                key = f"{b_idx}.{s}"
                mod = getattr(blk.mlp, s)
                X_t = torch.cat(teacher_mlp_io[key]["X"], dim=0).to(DEVICE, dtype=torch.float32)
                Y_t = torch.cat(teacher_mlp_io[key]["Y"], dim=0).to(DEVICE, dtype=torch.float32)
                X_s = torch.cat(Xs_cap[s], dim=0) if Xs_cap is not None else X_t

                W_g = mod.proj_in_gate.weight.float()
                W_u = mod.proj_in.weight.float()
                W_out = mod.proj_out.weight.float()
                Wg_b, Wu_b, Wout_b, rel = quotient_swiglu(W_g, W_u, W_out, X_t, X_s, Y_t, K=K_TARGET, method=method)
                layer_l2[key] = round(rel, 5)

                new_g = nn.Linear(D, K_TARGET, bias=False, device=DEVICE, dtype=DTYPE)
                new_u = nn.Linear(D, K_TARGET, bias=False, device=DEVICE, dtype=DTYPE)
                new_o = nn.Linear(K_TARGET, D, bias=False, device=DEVICE, dtype=DTYPE)
                new_g.weight.data.copy_(Wg_b.to(DTYPE))
                new_u.weight.data.copy_(Wu_b.to(DTYPE))
                new_o.weight.data.copy_(Wout_b.to(DTYPE))
                mod.proj_in_gate = new_g
                mod.proj_in = new_u
                mod.proj_out = new_o
                del X_t, Y_t, X_s, W_g, W_u, W_out, Wg_b, Wu_b, Wout_b

            torch.cuda.empty_cache()

        comp_s = time.perf_counter() - t0
        # Evaluate held-out output fidelity vs Teacher
        rel_l2s, cos_sims = [], []
        with torch.no_grad():
            for (x, t, ctx, cond), y_ref in zip(eval_batches, teacher_eval_outs):
                out = student(x=x.to(DEVICE), timestep=t.to(DEVICE), context=ctx.to(DEVICE), condition=cond.to(DEVICE), transformer_options=opts)
                yh = out.float()
                yr = y_ref.to(DEVICE).float()
                rel_l2s.append((yh - yr).norm().item() / yr.norm().clamp_min(1e-12).item())
                cos_sims.append(F.cosine_similarity(yh.flatten(), yr.flatten(), dim=0).item())
        bn = bench_seedvr2(student)
        sp = t_bench["ms_per_step"] / bn["ms_per_step"]
        vals = list(layer_l2.values())
        results["runs"][method] = {
            "compress_sec": round(comp_s, 1),
            "mean_layer_rel_l2": round(sum(vals) / len(vals), 5),
            "max_layer_rel_l2": round(max(vals), 5),
            "heldout_rel_l2": round(sum(rel_l2s) / len(rel_l2s), 5),
            "heldout_cos": round(sum(cos_sims) / len(cos_sims), 5),
            "throughput": bn,
            "speedup_vs_teacher": round(sp, 3),
            "layer_rel_l2": layer_l2,
        }
        print(
            f"{method}: heldout_rel_L2={sum(rel_l2s)/len(rel_l2s):.4f}, heldout_cos={sum(cos_sims)/len(cos_sims):.5f}, "
            f"speedup={sp:.2f}x, {bn}"
        )

        if method == "self_healing":
            q_sd = quantize_seedvr2_sd({k: v.cpu() for k, v in student.state_dict().items()}, sd_raw)
            save_file(q_sd, OUT_MODEL)
            sz_gb = Path(OUT_MODEL).stat().st_size / 1e9
            results["runs"][method]["saved_int8_path"] = OUT_MODEL
            results["runs"][method]["saved_int8_gb"] = round(sz_gb, 2)
            print(f"Saved deployable SeedVR2-3B quotient model: {OUT_MODEL} ({sz_gb:.2f} GB)")

        del student
        gc.collect()
        torch.cuda.empty_cache()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved SeedVR2-3B results to {OUT_JSON}")


if __name__ == "__main__":
    main()
