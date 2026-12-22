# Coalgebraic Quotienting of Neural Networks

Bardia Shahrestani · [Paper](paper/paper.pdf) · [Experiments](code/) · [Results](out/) · [Lean proofs](lean/CoalgebraicQuotienting.lean)

Can a narrower network correct errors introduced by earlier layers? We group neurons by weighted spherical clustering, then fit the compressed layer to the original layer’s output. We compare fitting on the original network’s inputs (local refit) with fitting on inputs from the already compressed layers (student refit).

## Update · December 22, 2026

**Refitting can reduce accumulated error, but exact recovery depends on the student features.** The [revised paper](paper/paper.pdf) shows when a compressed layer can reproduce the teacher’s output on a calibration batch. With zero ridge, the student features must span the target rows. With positive ridge, an optimal readout cannot match a nonzero target exactly.

The [Lean proofs](lean/README.md) now connect the primal and dual solves to readout optimality, account for outgoing weights in the error bound, and verify the ridge penalty correction. They also establish a unique width allocation for a finite inverse-width cost model. The paper treats the hourglass shape as a hypothesis about layer sensitivity.

All **21 cited declarations** passed on Lean 4.14.0 and 4.30.0 without `sorry` placeholders. We also checked the [benchmark tables](paper/results.tex) against the saved runs. H3 achieved **1.43×** speedup with the same attention backend. Flux and SeedVR2 scores describe synthetic inputs before re-quantization. The GPU runs predate a fix to the first clustering iteration.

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
