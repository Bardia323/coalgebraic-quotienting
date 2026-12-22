# Coalgebraic Quotienting of Neural Networks

**Bardia Shahrestani** · [Paper (PDF)](paper/paper.pdf) · [Lean proofs](lean/CoalgebraicQuotienting.lean) · [Experiments](code/README.md) · [Results](out/)

Can a narrower network correct errors introduced by earlier layers? We group neurons using weighted spherical clustering, then fit a new output matrix to reproduce the original layer’s output. We compare two ways to choose the inputs for that fit.

- **Local refit** uses inputs from the original network (the teacher).
- **Student refit** uses inputs from the already compressed layers (the student).

## Update · December 22, 2026

**Paper.** The [revised paper](paper/paper.pdf) clarifies when refitting can recover the teacher’s output on a calibration batch. Without regularization, exact recovery is possible if and only if the student features span the target rows. With positive ridge regularization, the optimal fit cannot reproduce a nonzero target exactly.

**Lean verification.** All 21 declarations cited in the paper passed on Lean 4.14.0 and 4.30.0 without `sorry` placeholders. The [proofs](lean/README.md) connect the primal and dual ridge equations to readout optimality, account for outgoing weights in the error bound, and verify the ridge penalty correction. They also establish a unique width allocation under a finite inverse-width cost model. The hourglass shape remains a hypothesis about layer sensitivity.

**Benchmark scope.** We checked the [tables](paper/results.tex) against the saved runs. Flux and SeedVR2 scores come from synthetic inputs evaluated before re-quantization. The recorded GPU runs predate a fix to the first clustering iteration.

## Selected results

### Qwen3-VL-32B

With **25% narrower MLPs**, the student refit reduced mean calibration error from 0.03333 to 0.00236 compared with the local refit. The improvement on held-out text was smaller.

| Method | Calibration | Held-out text |
| :--- | ---: | ---: |
| Magnitude pruning | 0.53768 | 0.15379 |
| Local refit | 0.03333 | 0.10291 |
| Student refit | **0.00236** | **0.09940** |

Both columns report relative L² error against the teacher. Lower is better. Calibration error averages MLP output errors across 50 layers. Held-out error measures the final hidden states.

![Calibration error by layer on a logarithmic scale. The student refit has the lowest mean error.](out/fig2_qwen3vl_32b_drift.png)

[Qwen3-VL-32B results (JSON)](out/qwen3_vl_32b_results.json)

### MiniMax H3

With SageAttention on both models, time per iteration fell from 24.05 to 16.80 seconds, a **1.43× speedup**. The earlier 1.60× figure also included a change in attention backend.

The first four blocks and the final block used the smallest width. The search fell back to full width on blocks 32–48. All 17 still exceeded the 0.075 calibration error target.

![Selected widths across 50 MiniMax H3 blocks and calibration errors for two candidate widths on blocks 30–48.](out/fig1_asymmetric_catenoid.png)

[MiniMax H3 results (JSON)](out/minimax_h3_v3_results.json)

## Reproduce the figures

Run these commands from the repository root with Python 3. The scripts use the saved results, so no GPU or model checkpoints are required.

```sh
python3 -m pip install numpy matplotlib
python3 code/check_results.py
python3 code/make_figures.py
```

[Verify the proofs](lean/README.md#recheck) · [Run the experiments](code/README.md) · [LaTeX source](paper/paper.tex) · [Bibliography](paper/references.bib)
