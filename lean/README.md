# From paper claims to proofs

The [paper](../paper/paper.pdf) uses columns for samples. The [Lean file](CoalgebraicQuotienting.lean) uses explicit finite sums. Python usually stores samples in rows, so transpose the feature and target matrices before comparing the formulas. All optimization statements refer to a fixed calibration design.

| Paper | Lean declarations | Scope |
|---|---|---|
| §4.1 | `whitened_metric_isometry` | Unnormalized second moment. Divide by the sample count for mean square and add the diagonal correction for stabilization. |
| §4.3 | `kantorovich_rubinstein_functional_bound`, `vector_coupling` | Scalar responses with a Lipschitz condition, or full vector contributions with a feasible coupling. Incoming angles alone cannot control vector outputs. |
| §5 | `closed_form_normal`, `primal_normal`, `dual_normal`, `Normal.direction` | A supplied inverse or solved system gives the normal equations, which imply the cross term vanishes for every perturbation. |
| §5 | `galerkin_pullback_global_optimality`, `galerkin_pullback_uniqueness`, `refit_optimal` | The first two use directional orthogonality. The last derives it from the matrix equation and handles arbitrary competing weights. |
| §5 | `coupled_refit`, `assignment_refit` | Bound the fitted objective by a coupled comparator or by folding the teacher readout through an assignment. The latter includes the actual gated feature mismatch. |
| §6 | `refit_residual`, `exact_refit_iff`, `exact_with_inverse`, `ridge_exact_only_zero` | A witness bounds the residual. At zero ridge an exact fit is equivalent to representability. At positive ridge it requires a zero target. |
| §6 | `stream_bound`, `sequential_drift_bound` | Requires a teacher stability bound and same-input approximation bounds on whole blocks. The plotted MLP errors are different quantities. |
| §7 | `residual_gram` | Derives the entrywise residual Gram identity including the penalty. The paper applies an output weighting. |
| Appendix A | `width_gap`, `finite_width_optimality` | Finite real-width surrogate with inverse-width costs, explicit reciprocals and a stationary candidate. The continuous extension, discrete search and observed profiles have separate status. |

## Recheck

From the repository root with the two toolchains installed

~~~sh
python3 code/check_proofs.py leanprover/lean4:v4.14.0 leanprover/lean4:v4.30.0
python3 code/check_results.py
python3 code/check_refit.py
~~~

The dependency reports list foundational axioms, while hypotheses and the scalar laws remain visible in the theorem signatures. The file assumes a scalar structure with the stated laws. It supplies no concrete real-number implementation. Lean checks exact algebra only. The results check uses the standard library. The CPU test requires PyTorch and exercises the Flux, SeedVR2 and Qwen3-VL fitting functions on synthetic matrices. Neither check requires checkpoints.

To refresh the tables after replacing benchmark records, run `python3 code/check_results.py --write` and review all prose and figures against the new run.
