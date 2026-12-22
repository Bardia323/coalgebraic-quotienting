#!/usr/bin/env python3
"""Generate publication-grade vector figures for the Coalgebraic Quotienting arXiv paper."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
PAPER = ROOT / "paper"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "figure.dpi": 300,
})


def make_fig1_catenoid():
    with open(OUT / "minimax_h3_v3_results.json") as f:
        d = json.load(f)

    layers = [x["layer"] for x in d["layers"]]
    ks = [x["K"] for x in d["layers"]]
    rel_l2 = [x["rel_L2"] for x in d["layers"]]

    # Extract self-healing proof on late layers 35..48 where K=13312 vs unhealed K=14336 were probed
    sh_layers, sh_13312, sh_14336 = [], [], []
    for x in d["layers"]:
        p = x.get("probes", {})
        if "13312" in p and "14336" in p and x["layer"] >= 30:
            sh_layers.append(x["layer"])
            sh_13312.append(p["13312"])
            sh_14336.append(p["14336"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: Recovered Asymmetric Catenoid width profile K_l
    ax1.fill_between(layers, 9800, ks, color="#2563eb", alpha=0.14)
    ax1.step(layers, ks, where="mid", color="#1d4ed8", linewidth=2.0, label="Selected width $K_\\ell$ (v3 adaptive)")
    ax1.axhline(14336, color="#6b7280", linestyle="--", linewidth=1.1, label="Teacher width $N = 14{,}336$")
    ax1.annotate("Early waist\n(-28.6%, $K=10{,}240$)", xy=(1.5, 10240), xytext=(6, 10450),
                 arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.0), fontsize=8.5, color="#1e3a8a")
    ax1.annotate("Late detail flare\n($K=14{,}336$)", xy=(36, 14336), xytext=(24, 14550),
                 arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.0), fontsize=8.5, color="#1e3a8a")
    ax1.annotate("Final layer\n(-28.6%)", xy=(49, 10240), xytext=(37.5, 11400),
                 arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.0), fontsize=8.5, color="#1e3a8a")
    ax1.set_xlabel("DiT Block Depth $\\ell$")
    ax1.set_ylabel("FFN Hidden Width $K_\\ell$")
    ax1.set_title("(a) Recovered Asymmetric Catenoid (MiniMax H3, 18.5B)")
    ax1.set_xlim(-0.5, 49.5)
    ax1.set_ylim(9800, 15200)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.2)

    # Right panel: Direct Self-Healing proof (compressed K=13312 vs unhealed full-width K=14336)
    ax2.plot(sh_layers, sh_14336, "o--", color="#dc2626", linewidth=1.7, markersize=4.5,
             label="Unhealed Full-Width ($K=14{,}336$)")
    ax2.plot(sh_layers, sh_13312, "s-", color="#059669", linewidth=2.0, markersize=4.5,
             label="Self-Healing Compressed ($K=13{,}312$, $-7.1\\%$)")
    ax2.fill_between(sh_layers, sh_13312, sh_14336, color="#10b981", alpha=0.16, label="Drift cancelled by pullback")
    ax2.set_xlabel("Late DiT Block Depth $\\ell$")
    ax2.set_ylabel("Output Relative $L^2$ Error vs Teacher")
    ax2.set_title("(b) Direct Self-Healing Drift Cancellation")
    ax2.set_ylim(0.05, 0.32)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    plt.tight_layout()
    fig.savefig(PAPER / "fig1_asymmetric_catenoid.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig1_asymmetric_catenoid.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved fig1_asymmetric_catenoid.pdf/.png")


def make_fig2_32b_drift():
    with open(OUT / "qwen3_vl_32b_results.json") as f:
        d = json.load(f)

    layers = list(range(len(d["runs"]["magnitude"]["layer_rel_l2"])))
    mag = d["runs"]["magnitude"]["layer_rel_l2"]
    loc = d["runs"]["local_ot"]["layer_rel_l2"]
    sh = d["runs"]["self_healing"]["layer_rel_l2"]

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.plot(layers, mag, "o-", color="#dc2626", linewidth=1.8, markersize=3.2,
            label=f"Magnitude Pruning (mean={d['runs']['magnitude']['mean_layer_rel_l2']:.4f}, cos={d['runs']['magnitude']['heldout_final_cos']:.4f})")
    ax.plot(layers, loc, "^-", color="#d97706", linewidth=1.8, markersize=3.2,
            label=f"Local OT + Galerkin (mean={d['runs']['local_ot']['mean_layer_rel_l2']:.4f}, cos={d['runs']['local_ot']['heldout_final_cos']:.4f})")
    ax.plot(layers, sh, "s-", color="#059669", linewidth=2.1, markersize=3.4,
            label=f"Self-Healing OT + Galerkin (mean={d['runs']['self_healing']['mean_layer_rel_l2']:.4f}, cos={d['runs']['self_healing']['heldout_final_cos']:.4f})")

    ax.set_yscale("log")
    ax.set_xlabel("Transformer Layer Depth $\\ell$ (Qwen3-VL-32B, 50 Layers, NVFP4, $-25\\%$ MLP)")
    ax.set_ylabel("Per-Layer Output Relative $L^2$ Error")
    ax.set_title("Qwen3-VL-32B Depth Drift: Self-Healing vs Local OT and Magnitude Pruning")
    ax.set_xlim(-0.5, 49.5)
    ax.set_ylim(7e-4, 2.2)
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), frameon=True, framealpha=0.95, fontsize=8.2)

    ax.annotate("224$\\times$ lower mean drift\n(0.0024 vs 0.5377)", xy=(16, sh[16]), xytext=(6.5, 0.008),
                arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.2), fontsize=8.5, color="#065f46", fontweight="bold")

    plt.tight_layout()
    fig.savefig(PAPER / "fig2_qwen3vl_32b_drift.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig2_qwen3vl_32b_drift.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Saved fig2_qwen3vl_32b_drift.pdf/.png")


if __name__ == "__main__":
    make_fig1_catenoid()
    make_fig2_32b_drift()
