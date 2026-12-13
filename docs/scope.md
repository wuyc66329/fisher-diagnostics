# Scope

This is a diagnostic toolkit, not a training method. A reusable interface does not make its interpretation or intervention automatically universal.

## What is exact

- The implemented SNR proxy is exactly the ratio documented in `README.md`, computed from provider-supplied first and second raw moments.
- The default provider computes its own bias-corrected exponential gradient moments and does not read optimizer state.
- The optional Adam provider reads and bias-corrects `exp_avg` and `exp_avg_sq`; it does not synthesize those states for non-Adam optimizers.
- Channel formulas for T1, T2, T3, and T_diff may follow from continuity and Fokker–Planck equations under the regularity conditions of their source papers. Those formulas and assumptions must be checked against the actual references; this repository does not reproduce or verify them.

## What is heuristic

- The SNR proxy `r_l` measures a moment-based signal-to-variability ratio, not a calibrated `T2/T_diff` value.
- The learning-rate controller `eta_l = eta_0 * clamp(r_l / r_target, r_min, 1)` has no convergence proof in the nonlinear regime.
- Automatic grouping is a naming-and-module heuristic. Alternative groupings can produce different diagnostics, and the mapping must be inspected.
- Early/tail diagnostic intervals are cost-control configurations, not theoretically optimal sampling schemes.
- Thresholds such as 0.1 or 0.3 are not universal signs of failure or health. They require task-specific calibration and should not alone trigger intervention.
- No T4 boundary estimator is implemented. Any future discrete boundary proxy should be labeled heuristic unless a separate result establishes otherwise.

## Transferability

### Directly reusable

- The provider interface and read-only aggregation pipeline.
- The default gradient provider for standard PyTorch modules with exposed dense `.grad` fields, including runs using SGD, Adam-family optimizers, or Lion.
- CSV, metadata, and trajectory reporting.

### Requires adaptation

- Grouping for custom architectures and parameter-sharing schemes.
- Frequency and EMA decay for the training length, compute budget, and sampling noise.
- Interpretation and controller hyperparameters for the task and parameterization.
- A custom provider when the desired moments have a different source or meaning.

### Unsupported or invalid interpretations

- Sparse-gradient-only runs are not currently handled; sparse gradients are skipped, and an error is raised if no dense moments are available.
- `provider="adam"` does not support SGD, Lion, or other optimizers lacking compatible Adam state.
- Larger layers do not universally have higher SNR estimation variance. Dimension can interact with coordinate aggregation in either direction; correlations, effective sample size, parameterization, and scale also matter.
- Absolute SNR values are not calibrated for cross-layer or cross-model ranking.
- Valid curves do not imply that silent failure exists. If the target optimization problem is absent, lack of intervention benefit is not a diagnostic failure.

## What is not claimed

- No claim that diagnostic intervention improves pretraining at scale.
- No claim that `r_l` predicts FID, accuracy, or generalization.
- No claim that the demos are evidence for theory papers.
- No claim that a low value identifies a redundant layer or justifies pruning.
- No claim that the synthetic demos guarantee silent failure or a beneficial intervention.

## What would be evidence

- A controlled experiment on a real pretraining task with matched compute.
- A systematic sweep of `r_target`, `r_min`, EMA decay, grouping, and diagnostic interval.
- Comparisons with standard schedulers such as cosine, step decay, and OneCycle.
- Ablations showing whether outcomes come from the diagnostic signal or merely from changing per-layer learning rates.
- Calibration studies for within-group trends versus cross-group absolute values.
- Reports across seeds, architectures, batch sizes, and parameterizations, including negative results.

None of these are established by the bundled demos. They are natural next steps.
