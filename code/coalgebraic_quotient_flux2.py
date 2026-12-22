#!/usr/bin/env python3
"""
Coalgebraic Quotienting via Optimal Transport and Self-Healing Galerkin Pullbacks
Applied to Flux-2-Klein-4B (FP8 E4M3 Flow-Matching DiT: 5 Double Blocks + 20 Single Blocks, SwiGLU).

Compares Teacher vs Magnitude Pruning vs Local OT vs Self-Healing OT + Galerkin at 33.3% MLP reduction
(N=9216 -> K=6144, mlp_ratio 3.0 -> 2.0), measuring:
  - Held-out velocity prediction relative L2 error and cosine similarity across flow-matching sigmas
  - End-to-end 4-step DiT forward latency speedup & VRAM/disk footprint reduction
  - Saves working FP8 safetensors checkpoint for direct ComfyUI inference.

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

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
import comfy.ops
from comfy.ldm.flux.model import Flux

MODEL_PATH = os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/diffusion_models/flux-2-klein-4b-fp8.safetensors"
OUT_MODEL = os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/diffusion_models/flux-2-klein-4b-quotient-fp8.safetensors"
OUT_JSON = Path(__file__).resolve().parents[1] / Path("out/flux2_klein_4b_results.json")

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16
SEED = 42


def dequant_fp8_state_dict(sd_raw: dict) -> dict:
    """Dequantize scalar per-tensor FP8 state dict to BF16 for exact calibration & quotienting."""
    sd = {}
    for k, v in sd_raw.items():
        if k.endswith(".weight_scale") or k.endswith(".input_scale") or k.endswith(".comfy_quant"):
            continue
        scale_k = k + "_scale" if k.endswith(".weight") else None
        out_k = k.replace("query_norm.scale", "query_norm.weight").replace("key_norm.scale", "key_norm.weight")
        if scale_k and scale_k in sd_raw and v.dtype == torch.float8_e4m3fn:
            scale = sd_raw[scale_k].float()
            sd[out_k] = (v.float() * scale).to(DTYPE)
        else:
            sd[out_k] = v.to(DTYPE) if v.is_floating_point() else v
    return sd


def quantize_to_fp8_sd(sd_bf16: dict, orig_raw: dict) -> dict:
    """Re-quantize linear weights back to FP8 E4M3 with per-tensor scale matching original layout."""
    out = {}
    FP8_MAX = 448.0
    for k, v in sd_bf16.items():
        if k in orig_raw and orig_raw[k].dtype == torch.float8_e4m3fn:
            vf = v.float()
            amax = vf.abs().max().clamp_min(1e-12)
            scale = amax / FP8_MAX
            q = (vf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            out[k] = q.cpu()
            out[k + "_scale"] = scale.to(torch.float32).cpu()
            in_scale_k = k[:-7] + ".input_scale"
            if in_scale_k in orig_raw:
                out[in_scale_k] = orig_raw[in_scale_k].cpu()
        else:
            save_k = k.replace("query_norm.weight", "query_norm.scale").replace("key_norm.weight", "key_norm.scale")
            out[save_k] = v.cpu()
    return out


def build_flux2_model(mlp_ratio: float = 3.0) -> Flux:
    return Flux(
        image_model="flux2",
        in_channels=128,
        out_channels=128,
        vec_in_dim=None,
        context_in_dim=7680,
        hidden_size=3072,
        mlp_ratio=mlp_ratio,
        num_heads=24,
        depth=5,
        depth_single_blocks=20,
        axes_dim=[32, 32, 32, 32],
        theta=2000,
        patch_size=1,
        qkv_bias=False,
        guidance_embed=False,
        global_modulation=True,
        mlp_silu_act=True,
        ops_bias=False,
        txt_ids_dims=[3],
        dtype=DTYPE,
        device="cpu",
        operations=comfy.ops.disable_weight_init,
    )


@torch.no_grad()
def weighted_spherical_kmeans_gpu(X_unit: torch.Tensor, masses: torch.Tensor, K: int, n_iters: int = 25):
    N, D = X_unit.shape
    top_idx = torch.topk(masses, k=K, largest=True).indices
    C = X_unit[top_idx].clone()
    assign = torch.empty(N, dtype=torch.long, device=X_unit.device)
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
    Sigma = Sigma + eps * torch.eye(d, device=Sigma.device, dtype=torch.float64)
    L = torch.linalg.cholesky(Sigma).float()

    act_sq = torch.zeros(N, device=W_g.device, dtype=torch.float64)
    chunk = 2048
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
        xc = X_s[s : s + chunk]
        yc = Y_t[s : s + chunk]
        yh = (F.silu(xc @ Wg_b.T) * (xc @ Wu_b.T)) @ Wout_b.T
        err_sq += ((yh - yc) ** 2).sum().item()
        ref_sq += (yc ** 2).sum().item()
    return Wg_b, Wu_b, Wout_b, math.sqrt(err_sq / max(ref_sq, 1e-12))


def make_calib_batches(n_batches: int, seed: int):
    """SNR-weighted calibration/eval inputs across Flux-2-Klein 4-step sigmas (512x512 latent)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sigmas = [1.0, 0.75, 0.50, 0.25]
    batches = []
    for b in range(n_batches):
        sigma = sigmas[b % len(sigmas)]
        # Flux 2 latent: (1, 128, 32, 32) -> 1024 img tokens; context: (1, 128, 7680)
        x = torch.randn((1, 128, 32, 32), generator=gen, dtype=DTYPE)
        txt = torch.randn((1, 128, 7680), generator=gen, dtype=DTYPE) * 0.5
        t = torch.tensor([sigma], dtype=DTYPE)
        batches.append((x, t, txt))
    return batches


@torch.no_grad()
def eval_velocity_vs_teacher(student: Flux, teacher_outs: list, eval_batches: list):
    student.eval()
    rel_l2s, cos_sims = [], []
    for (x, t, txt), y_ref in zip(eval_batches, teacher_outs):
        y_hat = student(x.to(DEVICE), t.to(DEVICE), txt.to(DEVICE), y=None).float()
        yr = y_ref.to(DEVICE).float()
        rel_l2s.append((y_hat - yr).norm().item() / yr.norm().clamp_min(1e-12).item())
        cos_sims.append(F.cosine_similarity(y_hat.flatten(), yr.flatten(), dim=0).item())
    return {
        "mean_vel_rel_l2": round(sum(rel_l2s) / len(rel_l2s), 5),
        "mean_vel_cos": round(sum(cos_sims) / len(cos_sims), 5),
    }


@torch.no_grad()
def bench_flux2(model: Flux, iters: int = 20):
    model.eval()
    x = torch.randn((1, 128, 64, 64), device=DEVICE, dtype=DTYPE)  # 1024x1024 latent (4096 tokens)
    t = torch.tensor([0.5], device=DEVICE, dtype=DTYPE)
    txt = torch.randn((1, 128, 7680), device=DEVICE, dtype=DTYPE)
    for _ in range(5):
        _ = model(x, t, txt, y=None)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x, t, txt, y=None)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1000.0
    return {"ms_per_step_1024": round(ms, 2), "four_step_ms": round(ms * 4, 2)}


@torch.no_grad()
def compress_flux2(sd_bf16: dict, calib_batches: list, K: int, method: str):
    """Sequential layer-by-layer streaming compression for Flux-2-Klein-4B."""
    from comfy.ldm.flux.layers import apply_mod, modulated_norm, timestep_embedding

    model = build_flux2_model(mlp_ratio=3.0)
    model.load_state_dict(sd_bf16, strict=True)
    model.to(DEVICE, dtype=DTYPE).eval()

    # Prepare initial (img, txt, pe, vec) streams for all calibration batches
    streams_t = []
    for x, t, txt in calib_batches:
        x_d, t_d, txt_d = x.to(DEVICE), t.to(DEVICE), txt.to(DEVICE)
        img, img_ids = model.process_img(x_d)
        txt_ids = torch.zeros((1, txt_d.shape[1], len(model.params.axes_dim)), device=DEVICE, dtype=DTYPE)
        txt_ids[..., 3] = torch.arange(txt_d.shape[1], device=DEVICE, dtype=DTYPE)
        img = model.img_in(img)
        vec = model.time_in(timestep_embedding(t_d, 256).to(DTYPE))
        txt_h = model.txt_in(txt_d)
        ids = torch.cat((txt_ids, img_ids), dim=1)
        pe = model.pe_embedder(ids)
        vec_orig = vec
        vec_img = model.double_stream_modulation_img(vec_orig)
        vec_txt = model.double_stream_modulation_txt(vec_orig)
        vec_sgl = model.single_stream_modulation(vec_orig)
        streams_t.append({
            "img": img.cpu(), "txt": txt_h.cpu(), "pe": pe.cpu(),
            "vec_img": vec_img, "vec_txt": vec_txt, "vec_sgl": vec_sgl,
        })

    streams_s = [{"img": s["img"].clone(), "txt": s["txt"].clone()} for s in streams_t]
    layer_l2 = {}

    # 1. Double blocks (5 blocks, each has img_mlp and txt_mlp)
    for b_idx, blk in enumerate(model.double_blocks):
        X_img_t, Y_img_t, X_txt_t, Y_txt_t = [], [], [], []
        X_img_s, X_txt_s = [], []

        # Teacher pass
        for s in streams_t:
            img, txt, pe = s["img"].to(DEVICE), s["txt"].to(DEVICE), s["pe"].to(DEVICE)
            img_mod1, img_mod2 = s["vec_img"]
            txt_mod1, txt_mod2 = s["vec_txt"]
            # Capture pre-MLP & post-MLP via direct block equations
            img_mod = modulated_norm(img, blk.img_norm1, img_mod1.scale, img_mod1.shift)
            txt_mod = modulated_norm(txt, blk.txt_norm1, txt_mod1.scale, txt_mod1.shift)
            # Run full teacher block using hooks to get exact MLP inputs/outputs
            cap = {}
            h1 = blk.img_mlp.register_forward_hook(lambda m, inp, out: cap.__setitem__("img", (inp[0].detach().float(), out.detach().float())))
            h2 = blk.txt_mlp.register_forward_hook(lambda m, inp, out: cap.__setitem__("txt", (inp[0].detach().float(), out.detach().float())))
            img_next, txt_next = blk(img=img, txt=txt, vec=(s["vec_img"], s["vec_txt"]), pe=pe)
            h1.remove(); h2.remove()
            X_img_t.append(cap["img"][0].reshape(-1, 3072))
            Y_img_t.append(cap["img"][1].reshape(-1, 3072))
            X_txt_t.append(cap["txt"][0].reshape(-1, 3072))
            Y_txt_t.append(cap["txt"][1].reshape(-1, 3072))
            s["img"] = img_next.cpu()
            s["txt"] = txt_next.cpu()

        # Student pre-MLP capture (attention is unchanged)
        for s_t, s_s in zip(streams_t, streams_s):
            img, txt, pe = s_s["img"].to(DEVICE), s_s["txt"].to(DEVICE), s_t["pe"].to(DEVICE)
            cap = {}
            h1 = blk.img_mlp.register_forward_hook(lambda m, inp, out: cap.__setitem__("img", inp[0].detach().float()))
            h2 = blk.txt_mlp.register_forward_hook(lambda m, inp, out: cap.__setitem__("txt", inp[0].detach().float()))
            _ = blk(img=img, txt=txt, vec=(s_t["vec_img"], s_t["vec_txt"]), pe=pe)
            h1.remove(); h2.remove()
            X_img_s.append(cap["img"].reshape(-1, 3072))
            X_txt_s.append(cap["txt"].reshape(-1, 3072))

        for stream_name, mlp_mod, Xt_list, Xs_list, Yt_list in [
            ("img_mlp", blk.img_mlp, X_img_t, X_img_s, Y_img_t),
            ("txt_mlp", blk.txt_mlp, X_txt_t, X_txt_s, Y_txt_t),
        ]:
            W0 = mlp_mod[0].weight.float()  # (18432, 3072) -> chunk(2) = (gate, up)
            Wg, Wu = W0.chunk(2, dim=0)
            Wout = mlp_mod[2].weight.float()  # (3072, 9216)
            Wg_b, Wu_b, Wout_b, rel = quotient_swiglu(
                Wg, Wu, Wout, torch.cat(Xt_list, 0), torch.cat(Xs_list, 0), torch.cat(Yt_list, 0), K=K, method=method
            )
            layer_l2[f"double.{b_idx}.{stream_name}"] = round(rel, 5)
            new_l0 = nn.Linear(3072, 2 * K, bias=False, device=DEVICE, dtype=DTYPE)
            new_l2 = nn.Linear(K, 3072, bias=False, device=DEVICE, dtype=DTYPE)
            new_l0.weight.data.copy_(torch.cat([Wg_b, Wu_b], dim=0).to(DTYPE))
            new_l2.weight.data.copy_(Wout_b.to(DTYPE))
            mlp_mod[0] = new_l0
            mlp_mod[2] = new_l2

        # Propagate student through compressed block
        for s_t, s_s in zip(streams_t, streams_s):
            img, txt, pe = s_s["img"].to(DEVICE), s_s["txt"].to(DEVICE), s_t["pe"].to(DEVICE)
            img_next, txt_next = blk(img=img, txt=txt, vec=(s_t["vec_img"], s_t["vec_txt"]), pe=pe)
            s_s["img"] = img_next.cpu()
            s_s["txt"] = txt_next.cpu()

    # Concatenate txt + img for single blocks
    cat_t = [torch.cat([s["txt"], s["img"]], dim=1) for s in streams_t]
    cat_s = [torch.cat([s["txt"], s["img"]], dim=1) for s in streams_s]

    # 2. Single blocks (20 blocks, fused linear1=[QKV(9216)|Gate(9216)|Up(9216)], linear2=[Attn(3072)|Down(9216)])
    for b_idx, blk in enumerate(model.single_blocks):
        Xt_list, Xs_list, Yt_list = [], [], []
        W1 = blk.linear1.weight.float()
        W2 = blk.linear2.weight.float()
        W_qkv, W_g, W_u = W1[:9216], W1[9216:18432], W1[18432:]
        W_attn_out, W_down = W2[:, :3072], W2[:, 3072:]

        for idx, (x_t, x_s, s_t) in enumerate(zip(cat_t, cat_s, streams_t)):
            pe = s_t["pe"].to(DEVICE)
            mod = s_t["vec_sgl"][0]
            # Exact input to linear1 is modulated_norm(x, blk.pre_norm, mod.scale, mod.shift)
            xt_d = x_t.to(DEVICE)
            xs_d = x_s.to(DEVICE)
            in_t = modulated_norm(xt_d, blk.pre_norm, mod.scale, mod.shift).float().reshape(-1, 3072)
            in_s = modulated_norm(xs_d, blk.pre_norm, mod.scale, mod.shift).float().reshape(-1, 3072)
            yt = (F.silu(in_t @ W_g.T) * (in_t @ W_u.T)) @ W_down.T
            Xt_list.append(in_t)
            Xs_list.append(in_s)
            Yt_list.append(yt)
            cat_t[idx] = blk(xt_d, vec=s_t["vec_sgl"][0], pe=pe).cpu()

        Wg_b, Wu_b, Wout_b, rel = quotient_swiglu(
            W_g, W_u, W_down, torch.cat(Xt_list, 0), torch.cat(Xs_list, 0), torch.cat(Yt_list, 0), K=K, method=method
        )
        layer_l2[f"single.{b_idx}"] = round(rel, 5)

        new_l1 = nn.Linear(3072, 9216 + 2 * K, bias=False, device=DEVICE, dtype=DTYPE)
        new_l2 = nn.Linear(3072 + K, 3072, bias=False, device=DEVICE, dtype=DTYPE)
        new_l1.weight.data.copy_(torch.cat([W_qkv, Wg_b, Wu_b], dim=0).to(DTYPE))
        new_l2.weight.data.copy_(torch.cat([W_attn_out, Wout_b], dim=1).to(DTYPE))
        blk.linear1 = new_l1
        blk.linear2 = new_l2
        blk.mlp_hidden_dim = K
        blk.mlp_hidden_dim_first = 2 * K

        for idx, (x_s, s_t) in enumerate(zip(cat_s, streams_t)):
            cat_s[idx] = blk(x_s.to(DEVICE), vec=s_t["vec_sgl"][0], pe=s_t["pe"].to(DEVICE)).cpu()

    return model, layer_l2


def main():
    torch.manual_seed(SEED)
    print(f"Loading {MODEL_PATH}...")
    sd_raw = load_file(MODEL_PATH, device="cpu")
    sd_bf16 = dequant_fp8_state_dict(sd_raw)

    calib_batches = make_calib_batches(16, seed=101)
    eval_batches = make_calib_batches(8, seed=999)

    # Teacher baseline
    teacher = build_flux2_model(mlp_ratio=3.0)
    teacher.load_state_dict(sd_bf16, strict=True)
    teacher.to(DEVICE, dtype=DTYPE).eval()
    teacher_outs = []
    with torch.no_grad():
        for x, t, txt in eval_batches:
            teacher_outs.append(teacher(x.to(DEVICE), t.to(DEVICE), txt.to(DEVICE), y=None).cpu())
    t_bench = bench_flux2(teacher)
    print(f"Teacher (N=9216): {t_bench}")
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    results = {
        "model": "Flux-2-Klein-4B (flux-2-klein-4b-fp8.safetensors)",
        "architecture": {"double_blocks": 5, "single_blocks": 20, "d": 3072, "N": 9216, "K": 6144, "mlp_reduction_pct": 33.3},
        "teacher": {"throughput": t_bench, "size_gb": round(Path(MODEL_PATH).stat().st_size / 1e9, 2)},
        "runs": {},
    }

    for method in ["magnitude", "local_ot", "self_healing"]:
        print(f"\n=== Flux-2-Klein-4B: {method} (N=9216 -> K=6144, -33.3% MLP) ===")
        t0 = time.perf_counter()
        student, layer_l2 = compress_flux2(sd_bf16, calib_batches, K=6144, method=method)
        comp_s = time.perf_counter() - t0
        ev = eval_velocity_vs_teacher(student, teacher_outs, eval_batches)
        bn = bench_flux2(student)
        sp = t_bench["ms_per_step_1024"] / bn["ms_per_step_1024"]
        vals = list(layer_l2.values())
        results["runs"][method] = {
            "compress_sec": round(comp_s, 1),
            "mean_layer_rel_l2": round(sum(vals) / len(vals), 5),
            "max_layer_rel_l2": round(max(vals), 5),
            "eval": ev,
            "throughput": bn,
            "speedup_vs_teacher": round(sp, 3),
            "layer_rel_l2": layer_l2,
        }
        print(f"{method}: vel_rel_L2={ev['mean_vel_rel_l2']:.4f}, vel_cos={ev['mean_vel_cos']:.5f}, speedup={sp:.2f}x, {bn}")

        if method == "self_healing":
            # Re-quantize to FP8 and save deployable checkpoint
            q_sd = quantize_to_fp8_sd({k: v.cpu() for k, v in student.state_dict().items()}, sd_raw)
            save_file(q_sd, OUT_MODEL)
            sz_gb = Path(OUT_MODEL).stat().st_size / 1e9
            results["runs"][method]["saved_fp8_path"] = OUT_MODEL
            results["runs"][method]["saved_fp8_gb"] = round(sz_gb, 2)
            print(f"Saved deployable FP8 quotient model: {OUT_MODEL} ({sz_gb:.2f} GB)")

        del student
        gc.collect()
        torch.cuda.empty_cache()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Flux-2-Klein-4B results to {OUT_JSON}")


if __name__ == "__main__":
    main()
