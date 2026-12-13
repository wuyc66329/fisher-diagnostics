# Channels and the SNR proxy

## Moment sources

`SNRDiagnostic` consumes a `MomentProvider`. The two built-in providers have different ownership and timing rules:

- `GradientMomentProvider` maintains its own EMA of dense `.grad` values. It is called after `backward()` and before `zero_grad()` and is independent of the optimizer.
- `AdamMomentProvider` reads `exp_avg` and `exp_avg_sq` from Adam-compatible optimizer state. It is called after `optimizer.step()` and skips parameters without initialized state.

A custom provider must return bias-corrected first and second raw moments with matching shapes for each parameter it observes.

## Default gradient EMA

For each parameter \(p\), let \(g_t\) be its current dense mini-batch gradient. The default provider updates

\[
m_t = \beta m_{t-1} + (1-\beta)g_t,\qquad
v_t = \beta v_{t-1} + (1-\beta)g_t\odot g_t.
\]

After \(n\) observations, it applies the corrections \(\hat m_t=m_t/(1-\beta^n)\) and \(\hat v_t=v_t/(1-\beta^n)\). The Adam provider instead uses that optimizer's beta values and step count for the equivalent bias corrections of its own states.

## Aggregation

For a group \(l\) containing a set of parameters, the diagnostic computes

\[
s_l = \sum_{p\in l}\lVert \hat m_p\rVert^2,\qquad
q_l = \sum_{p\in l}\sum_i \max(\hat v_{p,i}-\hat m_{p,i}^2,0),
\]

and reports \(r_l=s_l/(s_l+q_l)\), with the zero-denominator convention \(r_l=0\). The maximum protects the variance estimate from negative floating-point residuals; negative raw second moments are rejected by the standalone NumPy helper.

The low-level `SNRDiagnostic` default grouper removes common terminal parameter suffixes. The high-level `Diagnostics` API uses `auto_group_layers`: common Transformer blocks are grouped by prefixes such as `layers.0`, while other models are grouped by computational modules. A regex pattern or custom callable can override this behavior. Always inspect the actual mapping in `report()` metadata.

## Interpretation limits

- This is a coordinate-aggregated moment ratio, not a direct estimate of Fisher information.
- It is sensitive to mini-batch sampling, moment decay, parameterization, gradient scale, coordinate correlations, and grouping.
- Bias correction removes zero-initialization bias; it does not remove sampling bias or make the ratio calibrated.
- Dimension alone does not determine estimation variance. Larger coordinate aggregates can have different, including smaller, relative fluctuations depending on their correlation structure.
- Sparse gradients are skipped. If no dense moments are found, the provider raises an error rather than silently returning an empty result.
- The first bias-corrected observation has zero empirical variance and therefore unit SNR by construction; it is an initialization artifact.

## Theory channels

`ChannelSnapshot` is only a typed record with fields `t1`, `t2`, `t3`, `t_diff`, and an optional `step`. It is provided so an external, model-specific calculation can be logged without conflating it with `r_l`.

**The package does not compute T1, T2, T3, T_diff, or T4 from gradients or optimizer state.** In particular, first and second moments do not identify the terms in a continuity-equation or Fokker–Planck decomposition. Implementations of those channels should include their own equations, regularity assumptions, discretization, and validation tests.
