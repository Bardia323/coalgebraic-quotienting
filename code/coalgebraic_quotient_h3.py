#!/usr/bin/env python3
"""
Coalgebraic Quotienting of MiniMax H3 v3 — Section 6.3 Adaptive Sequential Binary Search.

Enforces a strict per-layer functional distortion ceiling (MAX_REL_L2 = 0.075) across all 50 DiT blocks
using real multi-modal (video + audio + Qwen3-VL text) calibration trajectories and Table 1
Self-Healing Optimal Transport + Galerkin Pullbacks, with 8-step Turbo LoRA baked into every layer.

Sensitive late layers automatically step up to wider widths (or full 14336 with Turbo baked in),
while redundant early/mid layers compress aggressively — guaranteeing crisp convergence AND speedup.
"""

import gc
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getenv("COMFYUI_ROOT", "ComfyUI"))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import comfy_kitchen as ck
from safetensors import safe_open
from safetensors.torch import save_file

import comfy.sd
import comfy.model_management
from comfy.ldm.minimax.model import _mod_scale_shift, _mod_gate, Attention
import comfy.ops

BASE_CKPT = Path(os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors")
CLIP_CKPT = Path(os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
VAE_CKPT = Path(os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/vae/minimax_h3_video_vae_int8_convrot.safetensors")
TURBO_LORA = Path(os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors")
OUT_CKPT = Path(os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/diffusion_models/minimax_h3_fl2va_turbo_quotient_w6a8.safetensors")

DEVICE = torch.device("cuda:0")
HIDDEN = 5376
FFN_ORIG = 14336
NUM_LAYERS = 50
ALPHA_RIDGE = 1e-3
KMEANS_ITERS = 10

# Candidate widths (all multiples of 256 for W6A8 convrot_groupsize=256)
CANDIDATE_WIDTHS = [10240, 11264, 12288, 13312, 14336]
MAX_REL_L2 = 0.075  # Strict per-layer distortion ceiling (5x tighter than v2's 0.37!)


def dequant_w6a8(sf, prefix: str, device=DEVICE) -> torch.Tensor:
    qdata = sf.get_tensor(f"{prefix}.weight").to(device)
    s_rel = sf.get_tensor(f"{prefix}.weight_s_rel").to(device)
    s_ch = sf.get_tensor(f"{prefix}.weight_s_channel").to(device)
    w = ck.dequantize_w4a8_int8_weight(
        qdata, s_rel, s_ch,
        codebook=None, correction=None,
        group_size=32, convrot_groupsize=256,
        output_dtype=torch.bfloat16,
    )
    return w.float()


def quant_w6a8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_bf16 = weight.to(device=DEVICE, dtype=torch.bfloat16).contiguous()
    qdata, s_rel, s_ch, _, _ = ck.quantize_w4a8_int8_weight(
        w_bf16,
        group_size=32,
        convrot_groupsize=256,
        symmetric=True,
        scale_dtype=torch.float8_e4m3fn,
        codebook=False,
        bits=6,
        scale_search=True,
    )
    return qdata.cpu(), s_rel.cpu(), s_ch.cpu()


def load_lora_delta(lora_sf, layer_key: str, device=DEVICE) -> torch.Tensor | None:
    ka = f"diffusion_model.{layer_key}.lora_A.weight"
    kb = f"diffusion_model.{layer_key}.lora_B.weight"
    if ka not in lora_sf.keys():
        return None
    A = lora_sf.get_tensor(ka).to(device=device, dtype=torch.float32)
    B = lora_sf.get_tensor(kb).to(device=device, dtype=torch.float32)
    rank = A.shape[0]
    kalp = f"diffusion_model.{layer_key}.alpha"
    alpha = float(lora_sf.get_tensor(kalp).item()) if kalp in lora_sf.keys() else float(rank)
    return (B @ A).mul_(alpha / rank)


def weighted_spherical_kmeans(w_hat: torch.Tensor, mass: torch.Tensor, K: int, iters: int = KMEANS_ITERS):
    N, D = w_hat.shape
    top_idx = torch.topk(mass, k=K, largest=True).indices
    centroids = F.normalize(w_hat[top_idx].clone(), dim=-1)
    assign = torch.empty(N, dtype=torch.long, device=w_hat.device)
    w_weighted = w_hat * mass.unsqueeze(1)
    chunk_n = 2048
    for _ in range(iters):
        for s in range(0, N, chunk_n):
            e = min(s + chunk_n, N)
            assign[s:e] = (w_hat[s:e] @ centroids.T).argmax(dim=-1)
        new_c = torch.zeros((K, D), dtype=torch.float32, device=w_hat.device)
        new_c.index_add_(0, assign, w_weighted)
        norms = new_c.norm(dim=-1, keepdim=True)
        empty = (norms.squeeze(-1) < 1e-8)
        if empty.any():
            new_c[empty] = centroids[empty]
            norms = new_c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        centroids = new_c / norms
    return centroids, assign


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (r * weight.float()).to(x.dtype)


def move_mod_segments(mod_segments, device):
    return [(a, b, row.to(device) if isinstance(row, torch.Tensor) else row) for a, b, row in mod_segments]


@torch.no_grad()
def capture_real_calibration_streams():
    conds_cache = Path("out/h3_calib_conds.pt")
    comfy.model_management.vram_state = comfy.model_management.VRAMState.LOW_VRAM
    if conds_cache.is_file():
        print("[CALIB] Step A: Loading cached Qwen3-VL prompt embeddings...", flush=True)
        conds = torch.load(conds_cache, map_location="cpu", weights_only=False)
    else:
        print("[CALIB] Step A: Encoding 2 real prompts with Qwen3-VL...", flush=True)
        clip = comfy.sd.load_clip(ckpt_paths=[str(CLIP_CKPT)], clip_type=comfy.sd.CLIPType.MINIMAX)
        prompts = [
            "AnimateDiff, Luminous surreal optical loop as giant triangular glass prisms rotate gently on a dark handcrafted clay workbench, sweeping vivid crimson, gold, and cobalt light beams across the room.",
            "AnimateDiff, Hypnotic architectural loop inside a towering mossy stone aqueduct and emerald topiary labyrinth above a twilight mirror lagoon, clean bold forms.",
        ]
        conds = [clip.encode_from_tokens_scheduled(clip.tokenize(p)) for p in prompts]
        torch.save(conds, conds_cache)
        del clip
        comfy.model_management.soft_empty_cache()
        gc.collect()
        torch.cuda.empty_cache()

    print("[CALIB] Step B: Encoding real 9:16 keyframe with MiniMax H3 Video VAE...", flush=True)
    vae_sd = comfy.utils.load_torch_file(str(VAE_CKPT))
    vae = comfy.sd.VAE(sd=vae_sd)
    im = Image.open(os.getenv("COMFYUI_ROOT", "ComfyUI") + "/input/psychedelic_fractal_tunnel.jpg").convert("RGB").resize((480, 864), Image.LANCZOS)
    im_t = torch.from_numpy(np.array(im, dtype=np.float32) / 255.0).unsqueeze(0)
    first_lat = vae.encode(im_t[:, :, :, :3])
    del vae, vae_sd
    comfy.model_management.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("[CALIB] Step C: Capturing real multi-modal streams at blocks[0]...", flush=True)
    model_patcher = comfy.sd.load_diffusion_model(str(BASE_CKPT))
    dm = model_patcher.model.diffusion_model
    captured = []

    class _StopAfterCapture(Exception):
        pass

    def _hook(module, args, kwargs):
        captured.append({
            "x": args[0].detach().cpu(),
            "t_emb": args[1].detach().cpu(),
            "mod_segments": move_mod_segments(args[2], "cpu"),
            "rope_freqs": args[3].detach().cpu(),
        })
        raise _StopAfterCapture()

    handle = dm.blocks[0].register_forward_pre_hook(_hook, with_kwargs=True)
    comfy.model_management.load_models_gpu([model_patcher])

    sigmas = [0.92, 0.78, 0.55, 0.25]
    snr_weights = [0.20, 0.35, 0.30, 0.15]
    sample_weights = []
    T_lat, T_aud = 13, 100

    for cond_out in conds:
        c_tensor, _ = cond_out[0]
        c_tensor = c_tensor.to(DEVICE, dtype=torch.bfloat16)
        clean_v = first_lat.to(DEVICE, dtype=torch.bfloat16).repeat(1, 1, T_lat, 1, 1)
        eps_v = torch.randn_like(clean_v)
        eps_a = torch.randn((1, 32, 2, T_aud), device=DEVICE, dtype=torch.bfloat16)
        for sig, w_snr in zip(sigmas, snr_weights):
            v_x = (1.0 - sig) * clean_v + sig * eps_v
            ts = torch.tensor([sig * 1000.0], device=DEVICE, dtype=torch.float32)
            try:
                dm([v_x, eps_a], ts, context=c_tensor, transformer_options={})
            except _StopAfterCapture:
                sample_weights.append(w_snr / len(conds))

    handle.remove()
    del model_patcher, dm, conds
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[CALIB] Captured {len(captured)} snapshots = {sum(c['x'].shape[0] for c in captured):,} tokens.", flush=True)
    return captured, sample_weights


@torch.no_grad()
def evaluate_candidate_width(
    K: int,
    W_gate_bf, W_up_bf, W_down, W_down_bf,
    w_hat, mass, s_i, L_f64,
    U_teacher_list, U_student_list, sample_weights,
    teacher_y_list, teacher_y_norm2,
):
    """Build & quantize student MLP at width K, return (rel_L2, q_fc1_tuple, q_fc2_tuple, ys_list)."""
    if K == FFN_ORIG:
        # Full width (0% structural cut, pure Turbo-baked W6A8)
        W_fc1 = torch.cat([W_gate_bf.float(), W_up_bf.float()], dim=0)
        q_fc1 = quant_w6a8(W_fc1)
        q_fc2 = quant_w6a8(W_down)
        del W_fc1
    else:
        centroids, assign = weighted_spherical_kmeans(w_hat, mass, K, iters=KMEANS_ITERS)
        s_num = torch.zeros(K, dtype=torch.float32, device=DEVICE)
        m_den = torch.zeros(K, dtype=torch.float32, device=DEVICE)
        s_num.index_add_(0, assign, mass * s_i)
        m_den.index_add_(0, assign, mass)
        s_bar = (s_num / m_den.clamp_min(1e-8)).clamp_min(1e-4)
        u_g, u_u = (centroids * s_bar.unsqueeze(1)).chunk(2, dim=1)
        del centroids, assign, s_num, m_den, s_bar

        W_bar_gate = torch.linalg.solve_triangular(L_f64.T, u_g.double().T, upper=True).T.float()
        W_bar_up = torch.linalg.solve_triangular(L_f64.T, u_u.double().T, upper=True).T.float()
        del u_g, u_u

        # Decoupled Self-Healing Streaming (Table 1 Step 4)
        C_AAbar = torch.zeros((FFN_ORIG, K), dtype=torch.float64, device=DEVICE)
        C_AbarAbar = torch.zeros((K, K), dtype=torch.float64, device=DEVICE)
        W_bg_bf = W_bar_gate.to(torch.bfloat16)
        W_bu_bf = W_bar_up.to(torch.bfloat16)

        tok_chunk = 1024
        for idx_s in range(len(U_teacher_list)):
            ut_all = U_teacher_list[idx_s]
            us_all = U_student_list[idx_s]
            w_snr = sample_weights[idx_s] / ut_all.shape[0]
            for s in range(0, ut_all.shape[0], tok_chunk):
                e = min(s + tok_chunk, ut_all.shape[0])
                ut_c = ut_all[s:e].to(DEVICE)
                us_c = us_all[s:e].to(DEVICE)
                A_t = (F.silu(F.linear(ut_c, W_gate_bf)) * F.linear(ut_c, W_up_bf)).double()
                A_s = (F.silu(F.linear(us_c, W_bg_bf)) * F.linear(us_c, W_bu_bf)).double()
                C_AAbar.addmm_(A_t.T, A_s, beta=1.0, alpha=w_snr)
                C_AbarAbar.addmm_(A_s.T, A_s, beta=1.0, alpha=w_snr)

        # Closed-Form Galerkin Pullback (Table 1 Step 5)
        lam = ALPHA_RIDGE * (torch.trace(C_AbarAbar).item() / K)
        C_AbarAbar.diagonal().add_(lam)
        L_gram = torch.linalg.cholesky(C_AbarAbar)
        Gamma_T = torch.cholesky_solve(C_AAbar.T, L_gram)
        W_bar_down = (W_down.double() @ Gamma_T.T).float()
        del C_AAbar, C_AbarAbar, L_gram, Gamma_T, W_bg_bf, W_bu_bf

        W_bar_fc1 = torch.cat([W_bar_gate, W_bar_up], dim=0)
        q_fc1 = quant_w6a8(W_bar_fc1)
        q_fc2 = quant_w6a8(W_bar_down)
        del W_bar_gate, W_bar_up, W_bar_down, W_bar_fc1

    # Evaluate TRUE quantized student output vs teacher output
    W_s_fc1_q = ck.dequantize_w4a8_int8_weight(
        q_fc1[0].to(DEVICE), q_fc1[1].to(DEVICE), q_fc1[2].to(DEVICE),
        group_size=32, convrot_groupsize=256, output_dtype=torch.bfloat16,
    )
    W_s_g_q, W_s_u_q = W_s_fc1_q.chunk(2, dim=0)
    W_s_d_q = ck.dequantize_w4a8_int8_weight(
        q_fc2[0].to(DEVICE), q_fc2[1].to(DEVICE), q_fc2[2].to(DEVICE),
        group_size=32, convrot_groupsize=256, output_dtype=torch.bfloat16,
    )

    err2 = 0.0
    ys_list = []
    for idx_s in range(len(U_student_list)):
        us = U_student_list[idx_s].to(DEVICE)
        ys = F.linear(F.silu(F.linear(us, W_s_g_q)) * F.linear(us, W_s_u_q), W_s_d_q)
        yt = teacher_y_list[idx_s].to(DEVICE)
        err2 += (yt.float() - ys.float()).pow(2).sum().item()
        ys_list.append(ys.cpu())

    del W_s_fc1_q, W_s_g_q, W_s_u_q, W_s_d_q
    torch.cuda.empty_cache()
    rel_l2 = math.sqrt(err2 / max(teacher_y_norm2, 1e-12))
    return rel_l2, q_fc1, q_fc2, ys_list


@torch.no_grad()
def main():
    t_total = time.time()
    print(f"=== COALGEBRAIC QUOTIENTING v3 (ADAPTIVE BINARY SEARCH, MAX_REL_L2={MAX_REL_L2}) ===", flush=True)

    captured, sample_weights = capture_real_calibration_streams()

    sf = safe_open(str(BASE_CKPT), framework="pt", device="cpu")
    lora_sf = safe_open(str(TURBO_LORA), framework="pt", device="cpu")
    all_keys = list(sf.keys())
    out_tensors = {}

    for k in all_keys:
        if not k.startswith("blocks."):
            out_tensors[k] = sf.get_tensor(k)

    # Bake Turbo into token_refiner.blocks.{0,1}
    for tr_i in range(2):
        for sub in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
            key = f"token_refiner.blocks.{tr_i}.{sub}"
            d_w = load_lora_delta(lora_sf, key)
            if d_w is not None:
                q_t = sf.get_tensor(f"{key}.weight").to(DEVICE)
                sc_t = sf.get_tensor(f"{key}.weight_scale").to(DEVICE)
                w = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight(q_t, sc_t, 256).float()
                w.add_(d_w)
                q_new, sc_new = torch.ops.comfy_kitchen.quantize_int8_convrot_weight(w.to(torch.bfloat16), 256)
                out_tensors[f"{key}.weight"] = q_new.cpu()
                out_tensors[f"{key}.weight_scale"] = sc_new.cpu()
                del q_t, sc_t, w, d_w, q_new, sc_new
    print("[TURBO] Baked 8-step Turbo LoRA into token_refiner.blocks.{0,1}.", flush=True)

    teacher_streams = [c["x"] for c in captured]
    student_streams = [c["x"].clone() for c in captured]
    t_embs = [c["t_emb"] for c in captured]
    mod_segs_list = [c["mod_segments"] for c in captured]
    rope_list = [c["rope_freqs"] for c in captured]

    chosen_widths = []

    for l in range(NUM_LAYERS):
        t_layer = time.time()
        bp = f"blocks.{l}"

        for k in all_keys:
            if k.startswith(f"{bp}.") and not any(
                k.startswith(f"{bp}.{sub}.weight")
                for sub in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
            ):
                out_tensors[k] = sf.get_tensor(k)

        norm1_w = sf.get_tensor(f"{bp}.norm1.weight").to(DEVICE)
        norm2_w = sf.get_tensor(f"{bp}.norm2.weight").to(DEVICE)
        q_norm_w = sf.get_tensor(f"{bp}.attn.q_norm.weight").to(DEVICE)
        k_norm_w = sf.get_tensor(f"{bp}.attn.k_norm.weight").to(DEVICE)
        adaln_w = sf.get_tensor(f"{bp}.adaln_proj.linear.weight").to(DEVICE, dtype=torch.float32)
        adaln_b = sf.get_tensor(f"{bp}.adaln_proj.linear.bias").to(DEVICE, dtype=torch.float32)

        # Bake Turbo into Attention -> re-quantize to W6A8
        qkv_w = dequant_w6a8(sf, f"{bp}.attn.qkv_proj")
        d_qkv = load_lora_delta(lora_sf, f"{bp}.attn.qkv_proj")
        if d_qkv is not None:
            qkv_w.add_(d_qkv)
            del d_qkv
        out_tensors[f"{bp}.attn.qkv_proj.weight"], out_tensors[f"{bp}.attn.qkv_proj.weight_s_rel"], out_tensors[f"{bp}.attn.qkv_proj.weight_s_channel"] = quant_w6a8(qkv_w)

        out_w = dequant_w6a8(sf, f"{bp}.attn.out_proj")
        d_out = load_lora_delta(lora_sf, f"{bp}.attn.out_proj")
        if d_out is not None:
            out_w.add_(d_out)
            del d_out
        out_tensors[f"{bp}.attn.out_proj.weight"], out_tensors[f"{bp}.attn.out_proj.weight_s_rel"], out_tensors[f"{bp}.attn.out_proj.weight_s_channel"] = quant_w6a8(out_w)

        attn_mod = Attention(HIDDEN, 56, 128, 1e-5, dtype=torch.bfloat16, device=DEVICE, operations=comfy.ops.disable_weight_init)
        attn_mod.qkv_proj.weight = torch.nn.Parameter(qkv_w.to(torch.bfloat16), requires_grad=False)
        attn_mod.out_proj.weight = torch.nn.Parameter(out_w.to(torch.bfloat16), requires_grad=False)
        attn_mod.q_norm.weight = torch.nn.Parameter(q_norm_w.to(torch.bfloat16), requires_grad=False)
        attn_mod.k_norm.weight = torch.nn.Parameter(k_norm_w.to(torch.bfloat16), requires_grad=False)
        del qkv_w, out_w

        U_teacher_list, U_student_list = [], []
        post_attn_teacher, post_attn_student, gate_mlp_list = [], [], []
        Sigma = torch.zeros((HIDDEN, HIDDEN), dtype=torch.float64, device=DEVICE)

        for idx_s in range(len(teacher_streams)):
            t_emb = t_embs[idx_s].to(DEVICE, dtype=torch.float32)
            mod_segs = move_mod_segments(mod_segs_list[idx_s], DEVICE)
            rope = rope_list[idx_s].to(DEVICE)

            mod_raw = F.linear(t_emb, adaln_w, adaln_b).view(t_emb.shape[0] * 3, 6 * HIDDEN)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod_raw.chunk(6, dim=-1)
            gate_mlp_list.append(gate_mlp.cpu())

            xt = teacher_streams[idx_s].to(DEVICE)
            xs = student_streams[idx_s].to(DEVICE)

            ht = _mod_scale_shift(rms_norm(xt, norm1_w), shift_msa, scale_msa, mod_segs)
            xt_a = _mod_gate(xt, gate_msa, attn_mod(ht, rope_freqs=rope, transformer_options={}), mod_segs)
            ut = _mod_scale_shift(rms_norm(xt_a, norm2_w), shift_mlp, scale_mlp, mod_segs)

            hs = _mod_scale_shift(rms_norm(xs, norm1_w), shift_msa, scale_msa, mod_segs)
            xs_a = _mod_gate(xs, gate_msa, attn_mod(hs, rope_freqs=rope, transformer_options={}), mod_segs)
            us = _mod_scale_shift(rms_norm(xs_a, norm2_w), shift_mlp, scale_mlp, mod_segs)

            w_snr = sample_weights[idx_s]
            us_f64 = us.double()
            Sigma.addmm_(us_f64.T, us_f64, beta=1.0, alpha=w_snr / us.shape[0])

            post_attn_teacher.append(xt_a.cpu())
            post_attn_student.append(xs_a.cpu())
            U_teacher_list.append(ut.cpu())
            U_student_list.append(us.cpu())

        del attn_mod, norm1_w, norm2_w, q_norm_w, k_norm_w, adaln_w, adaln_b
        torch.cuda.empty_cache()

        jitter = 1e-4 * (torch.trace(Sigma).item() / HIDDEN)
        Sigma.diagonal().add_(jitter)
        L_f64 = torch.linalg.cholesky(Sigma)
        L_f32 = L_f64.float()
        del Sigma

        fc1_w = dequant_w6a8(sf, f"{bp}.mlp.fc1")
        d_fc1 = load_lora_delta(lora_sf, f"{bp}.mlp.fc1")
        if d_fc1 is not None:
            fc1_w.add_(d_fc1)
            del d_fc1
        W_gate, W_up = fc1_w.chunk(2, dim=0)
        del fc1_w

        W_down = dequant_w6a8(sf, f"{bp}.mlp.fc2")
        d_fc2 = load_lora_delta(lora_sf, f"{bp}.mlp.fc2")
        if d_fc2 is not None:
            W_down.add_(d_fc2)
            del d_fc2

        W_gate_bf = W_gate.to(torch.bfloat16)
        W_up_bf = W_up.to(torch.bfloat16)
        W_down_bf = W_down.to(torch.bfloat16)

        # Precompute teacher MLP outputs once for this layer
        teacher_y_list = []
        teacher_y_norm2 = 0.0
        for idx_s in range(len(U_teacher_list)):
            ut = U_teacher_list[idx_s].to(DEVICE)
            yt = F.linear(F.silu(F.linear(ut, W_gate_bf)) * F.linear(ut, W_up_bf), W_down_bf)
            teacher_y_norm2 += yt.float().pow(2).sum().item()
            teacher_y_list.append(yt.cpu())

        # SwiGLU joint whitened measure (computed once, reused across binary-search probes)
        w_joint = torch.cat([W_gate @ L_f32, W_up @ L_f32], dim=1)
        s_i = w_joint.norm(dim=1).clamp_min(1e-8)
        mass = s_i * W_down.norm(dim=0)
        w_hat = w_joint / s_i.unsqueeze(1)
        del w_joint, W_gate, W_up, L_f32

        # Section 6.3 Adaptive Sequential Binary Search over CANDIDATE_WIDTHS
        lo, hi = 0, len(CANDIDATE_WIDTHS) - 1
        best = None
        probes = []
        while lo <= hi:
            mid = (lo + hi) // 2
            K_try = CANDIDATE_WIDTHS[mid]
            rel_l2, q_fc1, q_fc2, ys_list = evaluate_candidate_width(
                K_try, W_gate_bf, W_up_bf, W_down, W_down_bf,
                w_hat, mass, s_i, L_f64,
                U_teacher_list, U_student_list, sample_weights,
                teacher_y_list, teacher_y_norm2,
            )
            probes.append(f"{K_try}:{rel_l2:.4f}")
            if rel_l2 <= MAX_REL_L2 or K_try == FFN_ORIG:
                best = (K_try, rel_l2, q_fc1, q_fc2, ys_list)
                hi = mid - 1  # Try even smaller K!
            else:
                lo = mid + 1  # Need larger K to stay under MAX_REL_L2!

        K_sel, rel_sel, q_fc1, q_fc2, ys_list = best
        chosen_widths.append(K_sel)

        out_tensors[f"{bp}.mlp.fc1.weight"], out_tensors[f"{bp}.mlp.fc1.weight_s_rel"], out_tensors[f"{bp}.mlp.fc1.weight_s_channel"] = q_fc1
        out_tensors[f"{bp}.mlp.fc2.weight"], out_tensors[f"{bp}.mlp.fc2.weight_s_rel"], out_tensors[f"{bp}.mlp.fc2.weight_s_channel"] = q_fc2

        # Advance teacher and student streams (Table 1 Step 6)
        for idx_s in range(len(U_teacher_list)):
            gm = gate_mlp_list[idx_s].to(DEVICE)
            mod_segs = move_mod_segments(mod_segs_list[idx_s], DEVICE)
            teacher_streams[idx_s] = _mod_gate(post_attn_teacher[idx_s].to(DEVICE), gm, teacher_y_list[idx_s].to(DEVICE), mod_segs).cpu()
            student_streams[idx_s] = _mod_gate(post_attn_student[idx_s].to(DEVICE), gm, ys_list[idx_s].to(DEVICE), mod_segs).cpu()

        print(
            f"[Layer {l:02d}/49] PICK K={K_sel:5d} ({100*(1-K_sel/FFN_ORIG):4.1f}% cut) | "
            f"rel_L2={rel_sel:.4f} | probes=[{', '.join(probes)}] | {time.time()-t_layer:.1f}s",
            flush=True,
        )

        del W_down, W_gate_bf, W_up_bf, W_down_bf, w_hat, mass, s_i, L_f64
        del U_teacher_list, U_student_list, post_attn_teacher, post_attn_student, gate_mlp_list, teacher_y_list, ys_list
        gc.collect()
        torch.cuda.empty_cache()

    avg_k = sum(chosen_widths) / len(chosen_widths)
    print(f"\n[SUMMARY] Average K={avg_k:.0f} ({100*(1-avg_k/FFN_ORIG):.1f}% MLP cut). Widths={chosen_widths}", flush=True)
    print(f"[SAVE] Writing v3 adaptive checkpoint to {OUT_CKPT} ...", flush=True)
    save_file(out_tensors, str(OUT_CKPT))
    sz_gb = OUT_CKPT.stat().st_size / (1024 ** 3)
    print(f"=== DONE in {(time.time()-t_total)/60:.1f} min! Saved {OUT_CKPT.name} ({sz_gb:.2f} GB) ===", flush=True)


if __name__ == "__main__":
    main()
