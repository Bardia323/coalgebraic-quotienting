# Coalgebraic Quotienting of Neural Networks

Bardia Shahrestani · [Paper](paper/paper.pdf) · [Experiments](code/) · [Results](out/) · [Lean proofs](lean/CoalgebraicQuotienting.lean)

Can a narrower network correct errors introduced by earlier layers? We use optimal transport to group neurons, then refit each compressed layer to match the original network’s output using inputs from the compressed network.

## Qwen3-VL-32B

With **25% narrower MLPs**, the self-healing method reduced mean per-layer relative L² error from 0.03333 to 0.00236 compared with local optimal transport. The improvement at the final output was smaller.

![Relative error across 50 layers for magnitude pruning, local transport and self-healing](out/fig2_qwen3vl_32b_drift.png)

| [Recorded run](out/qwen3_vl_32b_results.json) | Mean layer error | Held-out final output error |
| --- | ---: | ---: |
| Magnitude pruning | 0.53768 | 0.15379 |
| Local optimal transport | 0.03333 | 0.10291 |
| Self-healing | 0.00236 | 0.09940 |

Both columns measure relative L² error against the original model. Lower is better.

## MiniMax H3

The adaptive method keeps more neurons near the first and last blocks. The right panel compares output errors in the later blocks.

![Selected feed-forward widths and late-block errors in MiniMax H3](out/fig1_asymmetric_catenoid.png)

## Reproduce the figures

Run from the repository root with Python 3. The plots use the saved JSON files and require no GPU or checkpoints.

```sh
python -m pip install numpy matplotlib
python code/make_figures.py
```

[Experiment setup](code/README.md) · [LaTeX source](paper/paper.tex) · [Bibliography](paper/references.bib)
