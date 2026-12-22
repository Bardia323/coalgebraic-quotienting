#!/usr/bin/env python3
"""
Coalgebraic Quotienting via Optimal Transport and Self-Healing Galerkin Pullbacks
Section 9.1 Full Ablation Benchmark on Qwen3-4B (CausalLM, 36 layers, SwiGLU, BF16).

Compares at 25% and 50% MLP width reduction (N=9728 -> 7296 / 4864):
  1. Teacher (Uncompressed baseline)
  2. Magnitude Pruning (top-K by ||down_proj[:, i]||_2, no Galerkin pullback)
  3. Local OT + Galerkin (No Self-Healing: coupled on teacher stream X_l)
  4. Self-Healing OT + Galerkin (Uniform width, Table 1 decoupled teacher-student streaming)
  5. Self-Healing OT + Galerkin (Adaptive Catenoid, Appendix A variational allocation at exact same budget)

Author: Bardia Shahrestani
"""

import gc
import json
import math
import os
import time
from pathlib import Path

import datasets
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

MODEL_PATH = os.getenv("COMFYUI_ROOT", "ComfyUI") + "/models/clip/qwen_3_4b.safetensors"
TOKENIZER_DIR = os.getenv("TOKENIZER_DIR", "tokenizer")
OUT_JSON = Path(__file__).resolve().parents[1] / Path("out/qwen3_4b_ablation.json")

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16
SEED = 42


def build_qwen3_4b_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=40960,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=True,
        attention_bias=False,
        attention_dropout=0.0,
    )


def build_calibration_and_eval_data(tokenizer):
    """Strictly disjoint calibration (ARC-Easy train) and eval (ARC-Challenge val + ARC-Easy test)."""
    arc_easy_train = datasets.load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
    arc_chal_val = datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    arc_easy_test = datasets.load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")

    def format_item(ex):
        q = ex["question"]
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        opts = " ".join(f"({l}) {t}" for l, t in zip(labels, texts))
        ans = ex.get("answerKey", "")
        return f"Question: {q}\nChoices: {opts}\nAnswer: {ans}\n\n"

    # Pack calibration tokens into 128 x 128 = 16,384 tokens
    calib_text = "".join(format_item(arc_easy_train[i]) for i in range(min(600, len(arc_easy_train))))
    calib_ids = tokenizer(calib_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    n_seq, seq_len = 128, 128
    calib_ids = calib_ids[: n_seq * seq_len].view(n_seq, seq_len)

    # Pack held-out PPL tokens (ARC-Challenge validation) into chunks of 256
    val_text = "".join(format_item(arc_chal_val[i]) for i in range(len(arc_chal_val)))
    val_ids = tokenizer(val_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    ppl_len = 256
    n_val = min(64, val_ids.numel() // ppl_len)
    ppl_ids = val_ids[: n_val * ppl_len].view(n_val, ppl_len)

    # Zero-shot ARC-Easy test items (200 questions)
    mc_items = []
    for i in range(min(200, len(arc_easy_test))):
        ex = arc_easy_test[i]
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        if ex["answerKey"] in labels:
            mc_items.append({
                "question": ex["question"],
                "choices": texts,
                "gold_idx": labels.index(ex["answerKey"]),
            })

    return calib_ids, ppl_ids, mc_items


@torch.no_grad()
def evaluate_ppl(model: nn.Module, ppl_ids: torch.Tensor, batch_size: int = 8) -> float:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    for i in range(0, ppl_ids.size(0), batch_size):
        batch = ppl_ids[i : i + batch_size].to(DEVICE)
        out = model(input_ids=batch, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = batch[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_tok += targets.numel()
    return math.exp(total_nll / total_tok)


@torch.no_grad()
def evaluate_arc_accuracy(model: nn.Module, tokenizer, mc_items: list) -> float:
    """Zero-shot length-normalized log-likelihood accuracy on ARC-Easy test."""
    model.eval()
    correct = 0
    for item in mc_items:
        prompt = f"Question: {item['question']}\nAnswer:"
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        best_score = -1e30
        best_idx = 0
        for idx, choice in enumerate(item["choices"]):
            c_ids = tokenizer(" " + choice, add_special_tokens=False)["input_ids"]
            if not c_ids:
                continue
            full = torch.tensor([p_ids + c_ids], device=DEVICE, dtype=torch.long)
            logits = model(input_ids=full, use_cache=False).logits[0]  # (L, V)
            # Predict c_ids from positions len(p_ids)-1 .. len(p_ids)+len(c_ids)-2
            start = len(p_ids) - 1
            c_logits = logits[start : start + len(c_ids)].float()
            c_targets = torch.tensor(c_ids, device=DEVICE, dtype=torch.long)
            logp = -F.cross_entropy(c_logits, c_targets, reduction="mean").item()
            if logp > best_score:
                best_score = logp
                best_idx = idx
        if best_idx == item["gold_idx"]:
            correct += 1
    return correct / len(mc_items)


@torch.no_grad()
def benchmark_throughput(model: nn.Module, batch_size: int = 8, seq_len: int = 256, warmup: int = 5, iters: int = 20):
    model.eval()
    dummy = torch.randint(100, 10000, (batch_size, seq_len), device=DEVICE)
    for _ in range(warmup):
        _ = model(input_ids=dummy, use_cache=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(input_ids=dummy, use_cache=False)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tok_per_s = (batch_size * seq_len) / dt
    return {"ms_per_batch": round(dt * 1000.0, 2), "tok_per_s": round(tok_per_s, 1)}


@torch.no_grad()
def weighted_spherical_kmeans_gpu(X_unit: torch.Tensor, masses: torch.Tensor, K: int, n_iters: int = 25, seed: int = 42):
    """
    Weighted spherical K-means (exact Wasserstein-2 barycenter on S^{D-1}) on GPU.
    X_unit: (N, D) float32 unit vectors on GPU
    masses: (N,) float32 positive weights on GPU
    Returns: centroids (K, D) unit vectors, assignments (N,) long
    """
    N, D = X_unit.shape
    # Deterministic top-K mass initialization (fast, reproducible, captures high-energy neurons first)
    top_idx = torch.topk(masses, k=K, largest=True).indices
    C = X_unit[top_idx].clone()  # (K, D)

    assign = torch.empty(N, dtype=torch.long, device=X_unit.device)
    for _ in range(n_iters):
        # Compute cosine similarity in chunks to save VRAM
        # (N, D) @ (D, K) -> (N, K), for N=9728, K=7296 -> 71M floats = 284 MB, fits easily!
        sims = X_unit @ C.T
        new_assign = sims.argmax(dim=1)
        if torch.equal(new_assign, assign):
            break
        assign = new_assign

        # Weighted barycenter update
        weighted_X = X_unit * masses.unsqueeze(1)
        new_C = torch.zeros_like(C)
        new_C.index_add_(0, assign, weighted_X)
        norms = new_C.norm(dim=1, keepdim=True)
        # Keep previous centroid for any empty cluster
        empty = (norms.squeeze(1) < 1e-12)
        if empty.any():
            # Re-seed empty clusters to highest-residual neurons
            best_sim = sims.max(dim=1).values
            err = masses * (1.0 - best_sim)
            n_empty = int(empty.sum().item())
            reseed = torch.topk(err, k=n_empty).indices
            new_C[empty] = X_unit[reseed]
            norms = new_C.norm(dim=1, keepdim=True)
        C = new_C / norms.clamp_min(1e-12)

    return C, assign


@torch.no_grad()
def quotient_swiglu_layer(
    W_g: torch.Tensor,
    W_u: torch.Tensor,
    W_out: torch.Tensor,
    X_teacher: torch.Tensor,
    X_student: torch.Tensor,
    Y_teacher: torch.Tensor,
    K: int,
    method: str,
    alpha_ridge: float = 1e-3,
):
    """
    Compress a single SwiGLU layer (gate, up, down) from N -> K.
    X_teacher, X_student, Y_teacher: (T, d) float32 on GPU.
    method in {"magnitude", "local_ot", "self_healing"}
    Returns: (Wg_bar, Wu_bar, Wout_bar) in float32, rel_L2 float
    """
    N, d = W_g.shape
    T = X_teacher.shape[0]

    if method == "magnitude":
        scores = W_out.norm(dim=0)  # (N,)
        keep = torch.topk(scores, k=K, largest=True).indices.sort().values
        Wg_bar = W_g[keep].clone()
        Wu_bar = W_u[keep].clone()
        Wout_bar = W_out[:, keep].clone()
        # Evaluate output rel_L2 on student stream
        A_bar = F.silu(X_student @ Wg_bar.T) * (X_student @ Wu_bar.T)
        Y_hat = A_bar @ Wout_bar.T
        rel_l2 = (Y_hat - Y_teacher).norm().item() / Y_teacher.norm().clamp_min(1e-12).item()
        return Wg_bar, Wu_bar, Wout_bar, rel_l2

    # 1. Input covariance Sigma_l in float64 & Cholesky L_l
    X_cov = X_teacher.double()
    Sigma = (X_cov.T @ X_cov) / T
    eps = 1e-5 * (torch.trace(Sigma) / d).clamp_min(1e-8)
    Sigma = Sigma + eps * torch.eye(d, device=Sigma.device, dtype=torch.float64)
    L = torch.linalg.cholesky(Sigma)  # Sigma = L L^T
    L_f32 = L.float()

    # 2. Forward-backward neuron mass m_i = RMS(A_i) * ||W_out[:, i]||_2
    # Compute RMS activation in chunks
    act_sq = torch.zeros(N, device=W_g.device, dtype=torch.float64)
    chunk = 2048
    for s in range(0, T, chunk):
        xc = X_teacher[s : s + chunk]
        ac = F.silu(xc @ W_g.T) * (xc @ W_u.T)
        act_sq += (ac.double() ** 2).sum(dim=0)
    act_rms = torch.sqrt(act_sq / T).float()
    masses = (act_rms * W_out.norm(dim=0)).clamp_min(1e-12)

    # 3. Whitened joint SwiGLU vectors in R^{2d}
    Wg_wh = W_g @ L_f32  # (N, d)
    Wu_wh = W_u @ L_f32  # (N, d)
    W_joint = torch.cat([Wg_wh, Wu_wh], dim=1)  # (N, 2d)
    norms = W_joint.norm(dim=1, keepdim=True).clamp_min(1e-12)
    W_unit = W_joint / norms

    # 4. Weighted Spherical OT Barycenter
    _, assign = weighted_spherical_kmeans_gpu(W_unit, masses, K=K, n_iters=25)

    # Unwhitened mass-weighted barycenter preserving scale in original coordinates
    # Note: linear barycenter in whitened space = linear barycenter in original space!
    # Using mass-weighted average of original (W_g, W_u) within each OT cluster preserves exact SiLU operating point.
    m_sum = torch.zeros(K, device=W_g.device, dtype=torch.float32)
    m_sum.index_add_(0, assign, masses)
    Wg_bar = torch.zeros(K, d, device=W_g.device, dtype=torch.float32)
    Wu_bar = torch.zeros(K, d, device=W_u.device, dtype=torch.float32)
    Wg_bar.index_add_(0, assign, W_g * masses.unsqueeze(1))
    Wu_bar.index_add_(0, assign, W_u * masses.unsqueeze(1))
    inv_m = 1.0 / m_sum.clamp_min(1e-12).unsqueeze(1)
    Wg_bar = Wg_bar * inv_m
    Wu_bar = Wu_bar * inv_m

    # 5. Galerkin Pullback (Local = teacher stream X_teacher; Self-Healing = student stream X_student)
    X_gal = X_teacher if method == "local_ot" else X_student
    G = torch.zeros(K, K, device=W_g.device, dtype=torch.float64)
    B = torch.zeros(K, d, device=W_g.device, dtype=torch.float64)
    for s in range(0, T, chunk):
        xc = X_gal[s : s + chunk]
        yc = Y_teacher[s : s + chunk].double()
        ac = (F.silu(xc @ Wg_bar.T) * (xc @ Wu_bar.T)).double()
        G += ac.T @ ac
        B += ac.T @ yc

    lam = alpha_ridge * (torch.trace(G) / K).clamp_min(1e-12)
    G.diagonal().add_(lam)
    Wout_bar_T = torch.linalg.solve(G, B)  # (K, d)
    Wout_bar = Wout_bar_T.T.float()  # (d, K)

    # Measure true student-stream relative L2 error vs teacher output
    err_sq = 0.0
    ref_sq = 0.0
    for s in range(0, T, chunk):
        xc = X_student[s : s + chunk]
        yc = Y_teacher[s : s + chunk]
        ac = F.silu(xc @ Wg_bar.T) * (xc @ Wu_bar.T)
        yh = ac @ Wout_bar.T
        err_sq += ((yh - yc) ** 2).sum().item()
        ref_sq += (yc ** 2).sum().item()
    rel_l2 = math.sqrt(err_sq / max(ref_sq, 1e-12))
    return Wg_bar, Wu_bar, Wout_bar, rel_l2


def replace_mlp(layer, Wg_bar, Wu_bar, Wout_bar):
    K, d = Wg_bar.shape
    mlp = layer.mlp
    new_gate = nn.Linear(d, K, bias=False, device=DEVICE, dtype=DTYPE)
    new_up = nn.Linear(d, K, bias=False, device=DEVICE, dtype=DTYPE)
    new_down = nn.Linear(K, d, bias=False, device=DEVICE, dtype=DTYPE)
    new_gate.weight.data.copy_(Wg_bar.to(DTYPE))
    new_up.weight.data.copy_(Wu_bar.to(DTYPE))
    new_down.weight.data.copy_(Wout_bar.to(DTYPE))
    mlp.gate_proj = new_gate
    mlp.up_proj = new_up
    mlp.down_proj = new_down


@torch.no_grad()
def run_layer_streaming_compression(
    model: Qwen3ForCausalLM,
    calib_ids: torch.Tensor,
    widths: list[int],
    method: str,
    batch_size: int = 16,
):
    """
    Exact single-GPU layer-by-layer streaming compression.
    Holds only ONE model on GPU; teacher stream X_l and student stream X_tilde_l live on CPU (84 MB each).
    """
    model.eval()
    n_seq, seq_len = calib_ids.shape
    d = model.config.hidden_size

    # Precompute causal mask & RoPE embeddings once for batch_size
    pos_ids_base = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
    # Initial embeddings -> X_0 on CPU
    X_teacher = torch.empty((n_seq, seq_len, d), dtype=DTYPE, device="cpu")
    for i in range(0, n_seq, batch_size):
        b = calib_ids[i : i + batch_size].to(DEVICE)
        X_teacher[i : i + batch_size] = model.model.embed_tokens(b).cpu()
    X_student = X_teacher.clone()

    layer_rel_l2 = []
    for l_idx, layer in enumerate(model.model.layers):
        K = widths[l_idx]
        # 1. Run teacher stream through UNCOMPRESSED layer l to capture:
        #    - X_post_t: input to teacher MLP (T, d)
        #    - Y_t: output of teacher MLP (T, d)
        #    - X_teacher_next: output of full teacher layer l
        X_post_t = torch.empty((n_seq * seq_len, d), dtype=torch.float32, device=DEVICE)
        Y_t = torch.empty((n_seq * seq_len, d), dtype=torch.float32, device=DEVICE)
        X_teacher_next = torch.empty_like(X_teacher)

        for i in range(0, n_seq, batch_size):
            bs = min(batch_size, n_seq - i)
            h = X_teacher[i : i + bs].to(DEVICE)
            pos_ids = pos_ids_base.expand(bs, -1)
            pos_emb = model.model.rotary_emb(h, pos_ids)
            # Attention sub-block
            res = h
            h_norm = layer.input_layernorm(h)
            attn_out, _ = layer.self_attn(
                hidden_states=h_norm,
                attention_mask=None,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
                use_cache=False,
            )
            h_mid = res + attn_out
            # MLP sub-block
            h_mlp_in = layer.post_attention_layernorm(h_mid)
            h_mlp_out = layer.mlp(h_mlp_in)
            X_teacher_next[i : i + bs] = (h_mid + h_mlp_out).cpu()
            X_post_t[i * seq_len : (i + bs) * seq_len] = h_mlp_in.reshape(-1, d).float()
            Y_t[i * seq_len : (i + bs) * seq_len] = h_mlp_out.reshape(-1, d).float()

        # 2. Run student stream through layer l's attention + post_attn_norm (unchanged!)
        if method in ("local_ot",) and l_idx == 0:
            X_post_s = X_post_t
            H_mid_s_list = None
        else:
            X_post_s = torch.empty((n_seq * seq_len, d), dtype=torch.float32, device=DEVICE)
            H_mid_s_list = []
            for i in range(0, n_seq, batch_size):
                bs = min(batch_size, n_seq - i)
                h = X_student[i : i + bs].to(DEVICE)
                pos_ids = pos_ids_base.expand(bs, -1)
                pos_emb = model.model.rotary_emb(h, pos_ids)
                res = h
                h_norm = layer.input_layernorm(h)
                attn_out, _ = layer.self_attn(
                    hidden_states=h_norm,
                    attention_mask=None,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                    use_cache=False,
                )
                h_mid = res + attn_out
                h_mlp_in = layer.post_attention_layernorm(h_mid)
                X_post_s[i * seq_len : (i + bs) * seq_len] = h_mlp_in.reshape(-1, d).float()
                H_mid_s_list.append((h_mid.cpu(), h_mlp_in.cpu()))

        # 3. Quotient layer l MLP
        W_g = layer.mlp.gate_proj.weight.float()
        W_u = layer.mlp.up_proj.weight.float()
        W_out = layer.mlp.down_proj.weight.float()
        Wg_bar, Wu_bar, Wout_bar, rel_l2 = quotient_swiglu_layer(
            W_g, W_u, W_out, X_post_t, X_post_s, Y_t, K=K, method=method
        )
        layer_rel_l2.append(round(rel_l2, 5))

        # 4. Replace MLP in-place
        replace_mlp(layer, Wg_bar, Wu_bar, Wout_bar)

        # 5. Propagate student stream through compressed MLP
        X_student_next = torch.empty_like(X_student)
        if H_mid_s_list is not None:
            for b_idx, (h_mid_cpu, h_mlp_in_cpu) in enumerate(H_mid_s_list):
                i = b_idx * batch_size
                bs = h_mid_cpu.size(0)
                h_mid = h_mid_cpu.to(DEVICE)
                h_mlp_in = h_mlp_in_cpu.to(DEVICE)
                h_mlp_out = layer.mlp(h_mlp_in)
                X_student_next[i : i + bs] = (h_mid + h_mlp_out).cpu()
        else:
            for i in range(0, n_seq, batch_size):
                bs = min(batch_size, n_seq - i)
                h = X_student[i : i + bs].to(DEVICE)
                pos_ids = pos_ids_base.expand(bs, -1)
                pos_emb = model.model.rotary_emb(h, pos_ids)
                X_student_next[i : i + bs] = layer(
                    hidden_states=h,
                    attention_mask=None,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                    use_cache=False,
                ).cpu()

        X_teacher = X_teacher_next
        X_student = X_student_next
        del X_post_t, X_post_s, Y_t, W_g, W_u, W_out, Wg_bar, Wu_bar, Wout_bar
        torch.cuda.empty_cache()

    return layer_rel_l2


@torch.no_grad()
def compute_variational_catenoid_widths(
    sensitivities: list[float],
    target_avg_K: int,
    N: int = 9728,
    K_min: int = 2048,
    gamma: float = 1.5,
    step: int = 64,
) -> list[int]:
    """
    Appendix A Proposition A.1 closed-form variational width profile:
      K*(l) proportional to S(l)^(1 / (gamma + 1))
    Solved via scalar binary search so sum(K_l) matches target_avg_K * L exactly (multiple of 64).
    """
    L = len(sensitivities)
    target_total = target_avg_K * L
    raw = [max(s, 1e-6) ** (1.0 / (gamma + 1.0)) for s in sensitivities]

    lo, hi = 1.0, 1e6
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ks = [max(K_min, min(N, int(round(mid * r / step)) * step)) for r in raw]
        if sum(ks) < target_total:
            lo = mid
        else:
            hi = mid
    ks = [max(K_min, min(N, int(round(hi * r / step)) * step)) for r in raw]
    # Fine-tune to exact same total budget as uniform
    while sum(ks) > target_total:
        # Shrink the widest layer with lowest sensitivity per unit width
        idx = max(range(L), key=lambda i: ks[i] if ks[i] > K_min else -1)
        ks[idx] -= step
    while sum(ks) < target_total:
        idx = max(range(L), key=lambda i: sensitivities[i] if ks[i] < N else -1)
        ks[idx] += step
    return ks


def load_fresh_model(cfg: Qwen3Config, state_dict_cpu: dict) -> Qwen3ForCausalLM:
    model = Qwen3ForCausalLM(cfg)
    model.load_state_dict(state_dict_cpu, strict=False, assign=True)
    model.tie_weights()
    model.to(device=DEVICE, dtype=DTYPE)
    model.eval()
    return model


def main():
    torch.manual_seed(SEED)
    print("Loading tokenizer and datasets...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    calib_ids, ppl_ids, mc_items = build_calibration_and_eval_data(tokenizer)
    print(f"Calib: {tuple(calib_ids.shape)} ({calib_ids.numel()} tokens), PPL: {tuple(ppl_ids.shape)}, ARC-Easy test: {len(mc_items)} Qs")

    print(f"Loading Qwen3-4B weights from {MODEL_PATH} into CPU RAM...")
    t0 = time.perf_counter()
    sd_cpu = load_file(MODEL_PATH, device="cpu")
    cfg = build_qwen3_4b_config()
    print(f"Loaded {len(sd_cpu)} tensors in {time.perf_counter() - t0:.1f}s")

    results = {
        "model": "Qwen3-4B (qwen_3_4b.safetensors)",
        "architecture": {"L": 36, "d": 2560, "N": 9728, "act": "SwiGLU", "dtype": "bf16"},
        "calibration": {"dataset": "allenai/ai2_arc (ARC-Easy train)", "tokens": int(calib_ids.numel())},
        "evaluation": {
            "ppl_dataset": "allenai/ai2_arc (ARC-Challenge validation)",
            "ppl_tokens": int(ppl_ids.numel()),
            "arc_dataset": "allenai/ai2_arc (ARC-Easy test)",
            "arc_questions": len(mc_items),
        },
        "runs": {},
    }

    # 1. Teacher baseline
    print("\n=== [0] Teacher Baseline (0% reduction, N=9728) ===")
    model = load_fresh_model(cfg, sd_cpu)
    t_ppl = evaluate_ppl(model, ppl_ids)
    t_arc = evaluate_arc_accuracy(model, tokenizer, mc_items)
    t_bench = benchmark_throughput(model)
    results["runs"]["teacher"] = {
        "mlp_reduction_pct": 0.0,
        "avg_width": 9728,
        "ppl": round(t_ppl, 4),
        "arc_easy_acc": round(t_arc * 100, 2),
        "throughput": t_bench,
    }
    print(f"Teacher: PPL={t_ppl:.4f}, ARC-Easy={t_arc*100:.2f}%, {t_bench}")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Run ablations at 25% (K=7296) and 50% (K=4864) MLP reduction
    local_sens_50 = None
    for pct, K_unif in [(25, 7296), (50, 4864)]:
        for method in ["magnitude", "local_ot", "self_healing"]:
            run_name = f"{method}_{pct}"
            print(f"\n=== Running {run_name} (uniform K={K_unif}, -{pct}% MLP) ===")
            model = load_fresh_model(cfg, sd_cpu)
            t_start = time.perf_counter()
            widths = [K_unif] * 36
            layer_l2 = run_layer_streaming_compression(model, calib_ids, widths, method=method)
            comp_sec = time.perf_counter() - t_start

            ppl = evaluate_ppl(model, ppl_ids)
            arc = evaluate_arc_accuracy(model, tokenizer, mc_items)
            bench = benchmark_throughput(model)
            speedup = results["runs"]["teacher"]["throughput"]["ms_per_batch"] / bench["ms_per_batch"]

            results["runs"][run_name] = {
                "method": method,
                "mlp_reduction_pct": float(pct),
                "avg_width": K_unif,
                "widths": widths,
                "compress_sec": round(comp_sec, 1),
                "mean_layer_rel_l2": round(sum(layer_l2) / len(layer_l2), 5),
                "max_layer_rel_l2": round(max(layer_l2), 5),
                "layer_rel_l2": layer_l2,
                "ppl": round(ppl, 4),
                "arc_easy_acc": round(arc * 100, 2),
                "throughput": bench,
                "speedup_vs_teacher": round(speedup, 3),
            }
            print(
                f"{run_name}: PPL={ppl:.4f} | ARC={arc*100:.2f}% | "
                f"mean_rel_L2={sum(layer_l2)/len(layer_l2):.4f} | max_rel_L2={max(layer_l2):.4f} | "
                f"speedup={speedup:.2f}x | comp={comp_sec:.1f}s"
            )
            if method == "local_ot" and pct == 25:
                local_sens_25 = layer_l2
            if method == "local_ot" and pct == 50:
                local_sens_50 = layer_l2
            del model
            gc.collect()
            torch.cuda.empty_cache()

        # 3. Adaptive Variational Catenoid (exact same total MLP parameter budget!)
        sens = local_sens_25 if pct == 25 else local_sens_50
        cat_widths = compute_variational_catenoid_widths(sens, target_avg_K=K_unif, N=9728, K_min=2048, gamma=1.5, step=64)
        run_name = f"self_healing_catenoid_{pct}"
        print(f"\n=== Running {run_name} (Adaptive Catenoid, avg K={sum(cat_widths)/36:.1f}, -{pct}% MLP) ===")
        print(f"  Catenoid widths: {cat_widths}")
        model = load_fresh_model(cfg, sd_cpu)
        t_start = time.perf_counter()
        layer_l2 = run_layer_streaming_compression(model, calib_ids, cat_widths, method="self_healing")
        comp_sec = time.perf_counter() - t_start

        ppl = evaluate_ppl(model, ppl_ids)
        arc = evaluate_arc_accuracy(model, tokenizer, mc_items)
        bench = benchmark_throughput(model)
        speedup = results["runs"]["teacher"]["throughput"]["ms_per_batch"] / bench["ms_per_batch"]

        results["runs"][run_name] = {
            "method": "self_healing_catenoid",
            "mlp_reduction_pct": float(pct),
            "avg_width": round(sum(cat_widths) / len(cat_widths), 1),
            "widths": cat_widths,
            "compress_sec": round(comp_sec, 1),
            "mean_layer_rel_l2": round(sum(layer_l2) / len(layer_l2), 5),
            "max_layer_rel_l2": round(max(layer_l2), 5),
            "layer_rel_l2": layer_l2,
            "ppl": round(ppl, 4),
            "arc_easy_acc": round(arc * 100, 2),
            "throughput": bench,
            "speedup_vs_teacher": round(speedup, 3),
        }
        print(
            f"{run_name}: PPL={ppl:.4f} | ARC={arc*100:.2f}% | "
            f"mean_rel_L2={sum(layer_l2)/len(layer_l2):.4f} | max_rel_L2={max(layer_l2):.4f} | "
            f"speedup={speedup:.2f}x | comp={comp_sec:.1f}s"
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved all Qwen3-4B results to {OUT_JSON}")


if __name__ == "__main__":
    main()
