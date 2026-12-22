# Coalgebraic Quotienting of Neural Networks

Bardia Shahrestani · [Paper](paper/paper.pdf) · [Experiments](code/) · [Results](out/) · [Lean proofs](lean/CoalgebraicQuotienting.lean)

Can a narrower network correct errors introduced by earlier layers? We group neurons by weighted spherical clustering, then fit the compressed layer to the original layer’s output. We compare fitting on the original network’s inputs (local refit) with fitting on inputs from the already compressed layers (student refit).

## What changed in the [December 22 revision](https://github.com/Bardia323/coalgebraic-quotienting/commit/06850d6)

| Topic | Paper correction | What Lean now proves |
| --- | --- | --- |
| Transport | Similar incoming weights alone cannot bound vector output error. The clustering algorithm is a heuristic. | The new bounds account for outgoing weights and activation differences on the calibration batch. |
| Ridge refitting | The paper separates reconstruction error from the regularization penalty in the sensitivity calculation. | The closed-form, primal and dual solutions satisfy the normal equations under the stated assumptions. These imply global optimality for fixed features and uniqueness with positive ridge. Lean also verifies the penalty correction. |
| Self-healing | The paper withdraws the claim that refitting automatically cancels accumulated drift. | At zero ridge, exact recovery is possible precisely when the student features can represent the target. With positive ridge, an optimal fit cannot reproduce a nonzero target exactly. The propagation bound now starts from explicit assumptions about whole blocks. |
| Width allocation | The paper treats the hourglass shape as a consequence of a hypothesized sensitivity curve. | For finitely many layers with positive real widths and inverse-width costs, Lean proves constrained optimality and uniqueness. The continuous extension and discrete search remain outside the proof. |

**Experimental corrections.** The tables now come from the saved [results](out/). The H3 speedup is 1.43× with SageAttention on both sides. The earlier 1.60× comparison also changed the attention backend. Flux and SeedVR2 scores use synthetic inputs before re-quantization. We corrected the first clustering comparison to avoid reading uninitialized assignments. The recorded GPU runs predate that fix.

**Verification.** All 21 declarations cited in the paper passed on Lean 4.14.0 and 4.30.0 with no `sorry` placeholders. The [proof guide](lean/README.md) maps each claim to its assumptions and gives commands to rerun the checks. Benchmark results are empirical.

## Qwen3-VL-32B

With **25% narrower MLPs**, student-stream refitting reduced mean per-layer calibration MLP relative L² error from 0.03333 to 0.00236 compared with local refitting. The improvement at the final output was smaller.

![Relative error across 50 layers for magnitude pruning, local refitting and student refitting](out/fig2_qwen3vl_32b_drift.png)

| [Recorded run](out/qwen3_vl_32b_results.json) | Mean layer error | Held-out hidden-state error |
| --- | ---: | ---: |
| Magnitude pruning | 0.53768 | 0.15379 |
| Local refit | 0.03333 | 0.10291 |
| Student refit | 0.00236 | 0.09940 |

Both columns measure relative L² error against the original model. Lower is better.

## MiniMax H3

The first four blocks and the last block use the smallest width. Full width is the fallback even when it misses the 0.075 target, as happened in 17 of 50 blocks.

![Selected feed-forward widths and late-block errors in MiniMax H3](out/fig1_asymmetric_catenoid.png)

## Reproduce the figures

Run from the repository root with Python 3. The plots use the saved JSON files and require no GPU or checkpoints.

```sh
python -m pip install numpy matplotlib
python code/check_results.py
python code/make_figures.py
```

[Experiment setup](code/README.md) · [LaTeX source](paper/paper.tex) · [Bibliography](paper/references.bib)
