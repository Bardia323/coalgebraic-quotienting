#!/usr/bin/env python3
"""
Standard SOTA LLM Structural Compression Benchmark on Qwen3-4B (36 layers, SwiGLU, BF16):
  - Calibration: 65,536 tokens (256 x 256) from WikiText-2 train (T/K >= 9.0 at -25%, 13.5 at -50%)
  - Standard Perplexity: Full WikiText-2 test split, non-overlapping seqlen=2048 (SparseGPT/Wanda/SliceGPT/FLAP protocol)
  - Standard 6-Task Zero-Shot lm-eval Suite: PIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, BoolQ + 6-task Avg
  - Head-to-Head Methods at -25% (K=7296, 1.19x) and -50% (K=4864, 1.44x) MLP width:
      1. Teacher (0%)
      2. Structured Wanda (Sun et al., ICLR 2024)
      3. FLAP (An et al., AAAI 2024): Fluctuation-metric pruning + closed-form bias compensation
      4. Data-Whitened Low-Rank SVD (ASVD-style)
      5. Coalgebraic Quotienting: Local OT + Galerkin (Ours)
      6. Coalgebraic Quotienting: Self-Healing OT + Galerkin (Ours, 65k tokens)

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
from transformers import AutoTokenizer, Qwen3ForCausalLM

from coalgebraic_quotient_qwen3_4b import (
    DEVICE,
    DTYPE,
    MODEL_PATH,
    TOKENIZER_DIR,
    build_qwen3_4b_config,
    load_fresh_model,
    replace_mlp,
    weighted_spherical_kmeans_gpu,
)

OUT_JSON = Path(__file__).resolve().parents[1] / Path("out/qwen3_4b_sota_benchmark.json")
SEED = 42


def load_wikitext2_data(tokenizer, n_calib_seq: int = 256, calib_len: int = 256, eval_len: int = 2048):
    wt_train = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_test = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

    train_text = "\n\n".join(x["text"] for x in wt_train if x["text"].strip())
    train_ids = tokenizer(train_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    calib_ids = train_ids[: n_calib_seq * calib_len].view(n_calib_seq, calib_len)

    test_text = "\n\n".join(x["text"] for x in wt_test if x["text"].strip())
    test_ids = tokenizer(test_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    n_eval = test_ids.numel() // eval_len
    eval_ids = test_ids[: n_eval * eval_len].view(n_eval, eval_len)
    return calib_ids, eval_ids


def load_six_zero_shot_tasks(n_per_task: int = 250):
    tasks = {}

    # 1. PIQA
    ds = datasets.load_dataset("baber/piqa", split="validation")
    tasks["piqa"] = [
        {"prompt": f"Question: {ds[i]['goal']}\nAnswer:", "choices": [ds[i]["sol1"], ds[i]["sol2"]], "gold": int(ds[i]["label"])}
        for i in range(min(n_per_task, len(ds)))
    ]

    # 2. HellaSwag
    ds = datasets.load_dataset("Rowan/hellaswag", split="validation")
    tasks["hellaswag"] = [
        {"prompt": f"{ds[i]['activity_label']}: {ds[i]['ctx']}", "choices": ds[i]["endings"], "gold": int(ds[i]["label"])}
        for i in range(min(n_per_task, len(ds)))
    ]

    # 3. WinoGrande (xl validation)
    ds = datasets.load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    wg = []
    for i in range(min(n_per_task, len(ds))):
        sent = ds[i]["sentence"]
        prefix, suffix = sent.split("_")
        # Standard lm-eval WinoGrande: score suffix given prefix+option
        wg.append({
            "winogrande": True,
            "prefixes": [prefix + ds[i]["option1"], prefix + ds[i]["option2"]],
            "suffix": suffix,
            "gold": int(ds[i]["answer"]) - 1,
        })
    tasks["winogrande"] = wg

    # 4. ARC-Easy
    ds = datasets.load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    ae = []
    for i in range(len(ds)):
        if len(ae) >= n_per_task:
            break
        labels = ds[i]["choices"]["label"]
        if ds[i]["answerKey"] in labels:
            ae.append({
                "prompt": f"Question: {ds[i]['question']}\nAnswer:",
                "choices": ds[i]["choices"]["text"],
                "gold": labels.index(ds[i]["answerKey"]),
            })
    tasks["arc_easy"] = ae

    # 5. ARC-Challenge
    ds = datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    ac = []
    for i in range(len(ds)):
        if len(ac) >= n_per_task:
            break
        labels = ds[i]["choices"]["label"]
        if ds[i]["answerKey"] in labels:
            ac.append({
                "prompt": f"Question: {ds[i]['question']}\nAnswer:",
                "choices": ds[i]["choices"]["text"],
                "gold": labels.index(ds[i]["answerKey"]),
            })
    tasks["arc_challenge"] = ac

    # 6. BoolQ
    ds = datasets.load_dataset("google/boolq", split="validation")
    tasks["boolq"] = [
        {
            "prompt": f"{ds[i]['passage'][:600]}\nQuestion: {ds[i]['question']}?\nAnswer:",
            "choices": ["no", "yes"],
            "gold": 1 if ds[i]["answer"] else 0,
        }
        for i in range(min(n_per_task, len(ds)))
    ]
    return tasks


@torch.no_grad()
def evaluate_wikitext2_ppl(model: nn.Module, eval_ids: torch.Tensor) -> float:
    """Exact standard WikiText-2 test PPL (non-overlapping 2048-token chunks)."""
    model.eval()
    total_nll = 0.0
    total_tok = 0
    for i in range(eval_ids.size(0)):
        batch = eval_ids[i : i + 1].to(DEVICE)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
        targets = batch[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_tok += targets.numel()
    return math.exp(total_nll / total_tok)


@torch.no_grad()
def evaluate_zero_shot_tasks(model: nn.Module, tokenizer, tasks: dict) -> dict:
    """Standard zero-shot length-normalized log-likelihood evaluation across all 6 lm-eval tasks."""
    model.eval()
    scores = {}
    for tname, items in tasks.items():
        correct = 0
        for item in items:
            if item.get("winogrande", False):
                s_ids = tokenizer(item["suffix"], add_special_tokens=False)["input_ids"]
                if not s_ids:
                    continue
                best_lp, best_i = -1e30, 0
                for idx, pref in enumerate(item["prefixes"]):
                    p_ids = tokenizer(pref, add_special_tokens=False)["input_ids"]
                    full = torch.tensor([p_ids + s_ids], device=DEVICE, dtype=torch.long)
                    logits = model(input_ids=full, use_cache=False).logits[0]
                    start = len(p_ids) - 1
                    c_logits = logits[start : start + len(s_ids)].float()
                    c_tgt = torch.tensor(s_ids, device=DEVICE, dtype=torch.long)
                    lp = -F.cross_entropy(c_logits, c_tgt, reduction="mean").item()
                    if lp > best_lp:
                        best_lp, best_i = lp, idx
                if best_i == item["gold"]:
                    correct += 1
            else:
                p_ids = tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
                best_lp, best_i = -1e30, 0
                for idx, ch in enumerate(item["choices"]):
                    c_ids = tokenizer(" " + ch, add_special_tokens=False)["input_ids"]
                    if not c_ids:
                        continue
                    full = torch.tensor([p_ids + c_ids], device=DEVICE, dtype=torch.long)
                    logits = model(input_ids=full, use_cache=False).logits[0]
                    start = len(p_ids) - 1
                    c_logits = logits[start : start + len(c_ids)].float()
                    c_tgt = torch.tensor(c_ids, device=DEVICE, dtype=torch.long)
                    lp = -F.cross_entropy(c_logits, c_tgt, reduction="mean").item()
                    if lp > best_lp:
                        best_lp, best_i = lp, idx
                if best_i == item["gold"]:
                    correct += 1
        scores[tname] = round(100.0 * correct / len(items), 2)
    scores["avg_6task"] = round(sum(scores.values()) / len(scores), 2)
    return scores


@torch.no_grad()
def compress_qwen3_streaming(
    model: Qwen3ForCausalLM,
    calib_ids: torch.Tensor,
    K: int,
    method: str,
    batch_size: int = 8,
    alpha_ridge: float = 1e-3,
):
    """
    Memory-safe streaming compression for 65,536 calibration tokens (256 x 256) on 16 GB GPU.
    method in {"wanda_struct", "flap", "whitened_svd", "local_ot", "self_healing"}
    """
    model.eval()
    n_seq, seq_len = calib_ids.shape
    T = n_seq * seq_len
    d = model.config.hidden_size
    pos_ids_base = torch.arange(seq_len, device=DEVICE).unsqueeze(0)

    X_teacher = torch.empty((n_seq, seq_len, d), dtype=DTYPE, device="cpu")
    for i in range(0, n_seq, batch_size):
        X_teacher[i : i + batch_size] = model.model.embed_tokens(calib_ids[i : i + batch_size].to(DEVICE)).cpu()
    X_student = X_teacher.clone() if method == "self_healing" else None

    layer_rel_l2 = []
    for l_idx, layer in enumerate(model.model.layers):
        W_g = layer.mlp.gate_proj.weight.float()
        W_u = layer.mlp.up_proj.weight.float()
        W_out = layer.mlp.down_proj.weight.float()
        N = W_g.shape[0]

        # Pass 1: stream teacher batches -> accumulate Sigma, act_mean, act_sq, and next X_teacher
        # Store compact CPU bf16 post_attn_t & Y_t (335 MB each) for exact Galerkin pass
        Sigma = torch.zeros((d, d), device=DEVICE, dtype=torch.float64)
        act_sum = torch.zeros(N, device=DEVICE, dtype=torch.float64)
        act_sq = torch.zeros(N, device=DEVICE, dtype=torch.float64)
        X_post_t_cpu = torch.empty((n_seq, seq_len, d), dtype=DTYPE, device="cpu")
        Y_t_cpu = torch.empty((n_seq, seq_len, d), dtype=DTYPE, device="cpu")
        X_teacher_next = torch.empty_like(X_teacher)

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
            hf = h_in.reshape(-1, d).float()
            af = F.silu(hf @ W_g.T) * (hf @ W_u.T)
            yf = af @ W_out.T
            h_out = yf.view(bs, seq_len, d).to(DTYPE)

            X_teacher_next[i : i + bs] = (h_mid + h_out).cpu()
            X_post_t_cpu[i : i + bs] = h_in.cpu()
            Y_t_cpu[i : i + bs] = h_out.cpu()

            hd = hf.double()
            Sigma += hd.T @ hd
            ad = af.double()
            act_sum += ad.sum(dim=0)
            act_sq += (ad ** 2).sum(dim=0)

        Sigma /= T
        act_mean = (act_sum / T).float()
        act_rms = torch.sqrt(act_sq / T).float()
        act_var = (act_sq / T - (act_sum / T) ** 2).clamp_min(1e-12).float()
        w_out_norm = W_out.norm(dim=0)
        masses = (act_rms * w_out_norm).clamp_min(1e-12)

        # If self_healing, also capture student post_attn_s on CPU
        X_post_s_cpu = None
        H_mid_s_cpu = None
        if method == "self_healing":
            X_post_s_cpu = torch.empty((n_seq, seq_len, d), dtype=DTYPE, device="cpu")
            H_mid_s_cpu = torch.empty((n_seq, seq_len, d), dtype=DTYPE, device="cpu")
            for i in range(0, n_seq, batch_size):
                bs = min(batch_size, n_seq - i)
                h = X_student[i : i + bs].to(DEVICE)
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
                H_mid_s_cpu[i : i + bs] = h_mid.cpu()
                X_post_s_cpu[i : i + bs] = layer.post_attention_layernorm(h_mid).cpu()

        # Compress layer MLP according to method
        if method == "wanda_struct":
            keep = torch.topk(masses, k=K, largest=True).indices.sort().values
            replace_mlp(layer, W_g[keep].clone(), W_u[keep].clone(), W_out[:, keep].clone())

        elif method == "flap":
            # FLAP (An et al., AAAI 2024): fluctuation score Var(A_i) * ||W_out[:, i]||_2^2 + mean bias compensation
            flap_scores = act_var * (w_out_norm ** 2)
            keep = torch.topk(flap_scores, k=K, largest=True).indices.sort().values
            mask = torch.ones(N, dtype=torch.bool, device=DEVICE)
            mask[keep] = False
            # Closed-form bias compensation for dropped neurons: delta_b = W_out[:, dropped] @ act_mean[dropped]
            bias_comp = W_out[:, mask] @ act_mean[mask]
            new_gate = nn.Linear(d, K, bias=False, device=DEVICE, dtype=DTYPE)
            new_up = nn.Linear(d, K, bias=False, device=DEVICE, dtype=DTYPE)
            new_down = nn.Linear(K, d, bias=True, device=DEVICE, dtype=DTYPE)
            new_gate.weight.data.copy_(W_g[keep].to(DTYPE))
            new_up.weight.data.copy_(W_u[keep].to(DTYPE))
            new_down.weight.data.copy_(W_out[:, keep].to(DTYPE))
            new_down.bias.data.copy_(bias_comp.to(DTYPE))
            layer.mlp.gate_proj = new_gate
            layer.mlp.up_proj = new_up
            layer.mlp.down_proj = new_down

        elif method == "whitened_svd":
            r = int(round(K * d / (N + d)))
            eps = 1e-5 * (torch.trace(Sigma) / d).clamp_min(1e-8)
            Sigma_reg = Sigma + eps * torch.eye(d, device=DEVICE, dtype=torch.float64)
            L = torch.linalg.cholesky(Sigma_reg)
            L_inv = torch.linalg.inv(L).float()
            L_f = L.float()
            for proj, W in [(layer.mlp.gate_proj, W_g), (layer.mlp.up_proj, W_u)]:
                U, S, Vh = torch.linalg.svd(W @ L_f, full_matrices=False)
                W_lr = (U[:, :r] * S[:r].unsqueeze(0)) @ (Vh[:r, :] @ L_inv)
                proj.weight.data.copy_(W_lr.to(DTYPE))
            U, S, Vh = torch.linalg.svd(W_out * act_rms.unsqueeze(0), full_matrices=False)
            Wout_lr = (U[:, :r] * S[:r].unsqueeze(0)) @ (Vh[:r, :] / act_rms.clamp_min(1e-8).unsqueeze(0))
            layer.mlp.down_proj.weight.data.copy_(Wout_lr.to(DTYPE))

        elif method in ("local_ot", "self_healing"):
            eps = 1e-5 * (torch.trace(Sigma) / d).clamp_min(1e-8)
            Sigma_reg = Sigma + eps * torch.eye(d, device=DEVICE, dtype=torch.float64)
            L = torch.linalg.cholesky(Sigma_reg).float()

            W_joint = torch.cat([W_g @ L, W_u @ L], dim=1)
            W_unit = W_joint / W_joint.norm(dim=1, keepdim=True).clamp_min(1e-12)
            _, assign = weighted_spherical_kmeans_gpu(W_unit, masses, K=K, n_iters=25)
            del W_joint, W_unit

            m_sum = torch.zeros(K, device=DEVICE, dtype=torch.float32)
            m_sum.index_add_(0, assign, masses)
            Wg_b = torch.zeros(K, d, device=DEVICE, dtype=torch.float32)
            Wu_b = torch.zeros(K, d, device=DEVICE, dtype=torch.float32)
            Wg_b.index_add_(0, assign, W_g * masses.unsqueeze(1))
            Wu_b.index_add_(0, assign, W_u * masses.unsqueeze(1))
            inv_m = 1.0 / m_sum.clamp_min(1e-12).unsqueeze(1)
            Wg_b *= inv_m
            Wu_b *= inv_m

            # Streaming float64 Galerkin accumulation across all 65,536 tokens
            X_gal_src = X_post_t_cpu if method == "local_ot" else X_post_s_cpu
            G = torch.zeros((K, K), device=DEVICE, dtype=torch.float64)
            B = torch.zeros((K, d), device=DEVICE, dtype=torch.float64)
            for i in range(0, n_seq, batch_size):
                xc = X_gal_src[i : i + batch_size].to(DEVICE, dtype=torch.float32).reshape(-1, d)
                yc = Y_t_cpu[i : i + batch_size].to(DEVICE, dtype=torch.float64).reshape(-1, d)
                ac = (F.silu(xc @ Wg_b.T) * (xc @ Wu_b.T)).double()
                G += ac.T @ ac
                B += ac.T @ yc
            lam = alpha_ridge * (torch.trace(G) / K).clamp_min(1e-12)
            G.diagonal().add_(lam)
            Wout_b = torch.linalg.solve(G, B).T.float()
            del G, B
            replace_mlp(layer, Wg_b, Wu_b, Wout_b)

        # Measure true layer rel_L2 & propagate student if self_healing
        err_sq, ref_sq = 0.0, 0.0
        X_eval_src = X_post_s_cpu if method == "self_healing" else X_post_t_cpu
        X_student_next = torch.empty_like(X_student) if method == "self_healing" else None
        for i in range(0, n_seq, batch_size):
            bs = min(batch_size, n_seq - i)
            xc = X_eval_src[i : i + bs].to(DEVICE)
            yc = Y_t_cpu[i : i + bs].to(DEVICE, dtype=torch.float32)
            yh = layer.mlp(xc)
            err_sq += ((yh.float() - yc) ** 2).sum().item()
            ref_sq += (yc ** 2).sum().item()
            if method == "self_healing":
                X_student_next[i : i + bs] = (H_mid_s_cpu[i : i + bs].to(DEVICE) + yh).cpu()
        layer_rel_l2.append(round(math.sqrt(err_sq / max(ref_sq, 1e-12)), 5))

        X_teacher = X_teacher_next
        if method == "self_healing":
            X_student = X_student_next
        del X_post_t_cpu, Y_t_cpu, X_post_s_cpu, H_mid_s_cpu, W_g, W_u, W_out
        torch.cuda.empty_cache()

    return layer_rel_l2


def main():
    torch.manual_seed(SEED)
    print("Loading tokenizer, WikiText-2, and 6 standard lm-eval tasks...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    calib_ids, eval_ids = load_wikitext2_data(tokenizer, n_calib_seq=256, calib_len=256, eval_len=2048)
    tasks = load_six_zero_shot_tasks(n_per_task=250)
    print(f"WikiText-2 calib: {tuple(calib_ids.shape)} ({calib_ids.numel()} tokens), test: {tuple(eval_ids.shape)} ({eval_ids.numel()} tokens)")
    print("Zero-shot tasks:", {k: len(v) for k, v in tasks.items()})

    sd_cpu = load_file(MODEL_PATH, device="cpu")
    cfg = build_qwen3_4b_config()

    results = {
        "model": "Qwen3-4B (36L, d=2560, N=9728, SwiGLU, BF16)",
        "calibration": {"dataset": "WikiText-2 train", "tokens": int(calib_ids.numel())},
        "evaluation": {"wikitext2_test_seqlen": 2048, "wikitext2_test_chunks": int(eval_ids.size(0)), "n_per_task": 250},
        "runs": {},
    }

    # 1. Teacher baseline
    print("\n=== Teacher Baseline (0% reduction) ===")
    model = load_fresh_model(cfg, sd_cpu)
    t_ppl = evaluate_wikitext2_ppl(model, eval_ids)
    t_zs = evaluate_zero_shot_tasks(model, tokenizer, tasks)
    results["runs"]["teacher"] = {"wikitext2_ppl": round(t_ppl, 3), "zero_shot": t_zs}
    print(f"Teacher: WikiText-2 PPL={t_ppl:.3f} | 6-Task Avg={t_zs['avg_6task']:.2f}% | {t_zs}")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. All methods at -25% (K=7296) and -50% (K=4864)
    for pct, K in [(25, 7296), (50, 4864)]:
        for method in ["wanda_struct", "flap", "whitened_svd", "local_ot", "self_healing"]:
            run_name = f"{method}_{pct}"
            print(f"\n=== Running {run_name} (-{pct}% MLP, K={K}, T/K={calib_ids.numel()/K:.1f}x) ===")
            model = load_fresh_model(cfg, sd_cpu)
            t0 = time.perf_counter()
            l2s = compress_qwen3_streaming(model, calib_ids, K=K, method=method)
            comp_s = time.perf_counter() - t0
            ppl = evaluate_wikitext2_ppl(model, eval_ids)
            zs = evaluate_zero_shot_tasks(model, tokenizer, tasks)
            results["runs"][run_name] = {
                "method": method,
                "mlp_reduction_pct": float(pct),
                "K": K,
                "compress_sec": round(comp_s, 1),
                "mean_layer_rel_l2": round(sum(l2s) / len(l2s), 5),
                "wikitext2_ppl": round(ppl, 3),
                "zero_shot": zs,
            }
            print(
                f"{run_name}: WikiText-2 PPL={ppl:.3f} | 6-Task Avg={zs['avg_6task']:.2f}% | "
                f"mean_rel_L2={sum(l2s)/len(l2s):.4f} | comp={comp_s:.1f}s | {zs}"
            )
            # Save incrementally after every run so nothing is ever lost!
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            with open(OUT_JSON, "w") as f:
                json.dump(results, f, indent=2)
            del model
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\nALL STANDARD BENCHMARKS COMPLETE! Saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
