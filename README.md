# Coalgebraic Quotienting of Neural Networks

Bardia Shahrestani · [Paper](paper/paper.pdf) · [Experiments](code/) · [Results](out/) · [Lean proofs](lean/CoalgebraicQuotienting.lean)

Can a narrower network correct errors introduced by earlier layers? We use weighted spherical clustering to group neurons, then refit each compressed layer to match the original network’s output using inputs from the compressed network.

## Qwen3-VL-32B

With **25% narrower MLPs**, student-stream refitting reduced mean per-layer calibration MLP relative L² error from 0.03333 to 0.00236 compared with local refitting. The improvement at the final output was smaller.

![Relative error across 50 layers for magnitude pruning, local transport and self-healing](out/fig2_qwen3vl_32b_drift.png)

| [Recorded run](out/qwen3_vl_32b_results.json) | Mean layer error | Held-out hidden-state error |
| --- | ---: | ---: |
| Magnitude pruning | 0.53768 | 0.15379 |
| Local refit | 0.03333 | 0.10291 |
| Student refit | 0.00236 | 0.09940 |

Both columns measure relative L² error against the original model. Lower is better.

## MiniMax H3

The first four blocks and the last block use the smallest width. Full width is the fallback even when it misses the 0.075 target, as happened in 17 of 50 blocks.

![Selected feed-forward widths and late-block errors in MiniMax H3](out/fig1_asymmetric_catenoid.png)

## What Lean verifies

For a fixed feature matrix, the proofs connect primal and dual ridge solves to readout optimality, bound calibration error using assignments, and characterize exact recovery. With positive ridge, an optimal readout cannot reproduce a nonzero target exactly. The [proof guide](lean/README.md) distinguishes these statements from empirical and continuous claims.

## Reproduce the figures

Run from the repository root with Python 3. The plots use the saved JSON files and require no GPU or checkpoints.

```sh
python -m pip install numpy matplotlib
python code/check_results.py
python code/make_figures.py
```

[Experiment setup](code/README.md) · [LaTeX source](paper/paper.tex) · [Bibliography](paper/references.bib)
