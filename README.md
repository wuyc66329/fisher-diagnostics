# Fisher Diagnostics

Runnable per-layer Fisher-information-inspired diagnostics for training. **Not a new training method, and not automatically universal.**

![Spiral demo: training loss and per-layer SNR](results/spiral_curves.png)

The toolkit reads gradient or optimizer moments, aggregates an SNR proxy by parameter group, and saves inspectable trajectories. The high-level `Diagnostics` API is **diagnose-only by default**. It does not change gradients, model parameters, or learning rates unless intervention is explicitly configured.

## Why diagnostic?

Generative AI is about producing outputs. Diagnostic AI is about knowing when
the outputs are structurally misaligned — not just that a metric got worse,
but *where* the mechanism is failing, *why*, and whether an intervention is
justified. As models scale, silent layer failure — dying units, vanishing
gradients, straggler workers polluting an all-reduce, normalization
saturation — becomes the norm, not the exception. Global loss curves hide
this. fisher-diagnostics provides the per-layer "vital signs" ($r_l$): it
detects silent failure, localizes the mechanism, and leaves the intervention
decision to you. In real networks, $r_l$ drops not just because of input
noise; the diagnostic gives you a per-layer heartbeat. The companion theory
("Information Dynamics of Generative Models") supplies the mechanism layer
behind these vital signs: what a drop *means*, which null model calibrates
"how low is abnormal", and when a targeted intervention is algebraically
justified.

## Quick start

```bash
git clone <your-repository-url> fisher-diagnostics
cd fisher-diagnostics
python -m pip install -e ".[dev]"
python demos/01_spiral.py
python demos/05_transformer_diagnostics.py
python demos/06_fault_injection.py
python demos/07_instantaneous_balance.py
python demos/08_mismatch_residual_audit.py
```

The Transformer demo uses **SGD + momentum**, reviews its automatic grouping, and verifies that diagnose-only mode leaves the learning rate unchanged.

## How to use on your model

### 1. Run diagnose-only first

```python
from fisher_diagnostics import Diagnostics

diag = Diagnostics(
    model,
    mode="diagnose_only",
    every=100,
    warmup_frac=0.2,
    tail_every=1000,
    total_steps=total_steps,
)

for step, batch in enumerate(loader):
    optimizer.zero_grad()
    loss = objective(model(batch))
    loss.backward()
    diag.step(step)       # default gradient provider: before optimizer.step()
    optimizer.step()

paths = diag.report("diagnostics")
```

This uses the first 20% of steps for relatively frequent diagnostics and the remainder for cheaper monitoring. Those intervals are starting configurations, not universal recommendations. Every sample traverses parameters and performs reductions and host synchronization; no extra forward or backward pass is required, but overhead is not zero.

`report()` writes `snr.csv`, `snr.png`, and `metadata.json`. The metadata records the exact grouping and configuration used.

### 2. Inspect the grouping and trajectories

```python
from fisher_diagnostics import auto_group_layers
print(auto_group_layers(model))
```

Automatic grouping recognizes common `layers.N`, `layer.N`, `blocks.N`, and `h.N` Transformer prefixes; otherwise it groups computational modules such as Linear, Conv, and MultiheadAttention. It is a heuristic, not an architecture parser. Supply `layer_pattern=...` when the naming convention differs.

Look at **within-group changes over time**. Do not assume that an absolute value is calibrated across layers, architectures, batch sizes, or parameterizations.

### 3. Decide whether an intervention experiment is justified

Only enable intervention after forming a testable hypothesis from the diagnostics. Use a matched-compute baseline, multiple seeds, and explicit controller hyperparameters. Values such as `0.1` and `0.3` are demo settings or visualization references, **not validated decision boundaries**.

If the optimization problem the controller is meant to address is absent, there is no reason to expect a benefit merely because SNR curves can be produced.

## What transfers, what needs adaptation, and what fails

| Category | Scope |
|---|---|
| Directly reusable | `named_parameters()` integration, read-only aggregation, CSV/figure reports, and the default gradient-moment provider for standard dense PyTorch gradients |
| Needs adaptation | Group boundaries, diagnostic frequency, EMA decay, controller thresholds, and the interpretation of module names |
| Not supported without work | Models with no exposed dense gradients; sparse-gradient-only paths; `provider="adam"` with a non-Adam optimizer; claims requiring calibrated cross-layer comparisons |
| Not a tool failure | Producing valid diagnostics in a run where no silent optimization problem exists and intervention therefore has no useful target |

The default provider maintains its own gradient EMA and is optimizer-independent. It works with SGD, Adam/AdamW, Lion, and other optimizers when dense `.grad` fields are available. Compatibility of the **calculation** does not establish compatibility of the **interpretation or intervention**.

## Transformer example

```python
diag = Diagnostics(
    model,
    layer_pattern=r"layers\.(\d+)\.",
    mode="diagnose_only",
    every=100,
    warmup_frac=0.2,
    tail_every=1000,
    total_steps=total_steps,
)

for step, batch in enumerate(loader):
    optimizer.zero_grad()
    loss = model(batch)
    loss.backward()
    diag.step(step)       # must precede zero_grad() for the default provider
    optimizer.step()

diag.report("transformer_diagnostics")
```

This is “change the grouping configuration and review it,” not “zero configuration for every Transformer.” Custom modules, shared parameters, sparse gradients, and unconventional names may need a custom `MomentProvider` or `SNRDiagnostic(layer_grouper=...)`.

## Moment providers and call timing

| Provider | Moment source | When to call | Optimizer dependency |
|---|---|---|---|
| `provider="gradient"` | Toolkit-owned EMA of `.grad` and `.grad.square()` | After `backward()`, before `zero_grad()` | None |
| `provider="adam"` | Adam `exp_avg` and `exp_avg_sq`, with bias correction | After `optimizer.step()` | Requires compatible Adam state |
| Custom `MomentProvider` | User-defined first and second raw moments | Defined by the provider | Defined by the provider |

Adam-state access avoids maintaining a second set of EMA tensors, but it does not make the SNR ratio a calibrated Fisher quantity.

## What it computes

For the default provider, gradients \(g\) produce bias-corrected exponential moments \(m\) and \(v\). For each selected group \(l\):

\[
r_l = \frac{\sum_{p\in l}\lVert m_p\rVert^2}
{\sum_{p\in l}\lVert m_p\rVert^2 + \sum_{p\in l}\lVert\max(v_p-m_p^2,0)\rVert_1}.
\]

The optional controller uses

\[
\eta_l = \eta_0\,\operatorname{clamp}(r_l/r_{\text{target}}, r_{\min}, 1).
\]

`SNRDiagnostic` and `Diagnostics(mode="diagnose_only")` do not alter optimization. `SNRLayerLRScheduler` only changes explicitly named optimizer groups. See [the channel definitions](docs/channels.md) for numerical details.

## What it does NOT claim

- \(r_l\) is not a calibrated \(T_2/T_{\mathrm{diff}}\) ratio or a direct Fisher-information estimate.
- Absolute SNR values are not automatically comparable across layers or models.
- The nonlinear controller has no convergence theorem here.
- Synthetic demos are not evidence for large-scale pretraining.
- A low value does not prove redundancy, silent failure, or a need for pruning.
- \(r_l\) is not claimed to predict FID, accuracy, or generalization.

## Demos

| Demo | What it shows | Runtime target |
|---|---|---|
| `01_spiral.py` | Basic diagnostic output and verdicts | < 1 min, CPU |
| `02_noisy_input.py` | Matched baseline/intervention on 5 signal + 25 noise inputs | < 1 min, CPU |
| `03_cnn_mnist.py` | Small CNN on MNIST | < 5 min, GPU optional |
| `04_custom_hook.py` | Ten-line low-level integration | < 1 min, CPU |
| `05_transformer_diagnostics.py` | Auto-grouping, adaptive frequency, SGD, diagnose-only reporting | < 1 min, CPU |
| `06_fault_injection.py` | Intermittent gradient explosion under SGD+momentum: blind vs uniform vs per-layer diagnostic reaction | < 1 min, CPU |
| `07_instantaneous_balance.py` | Instantaneous three-channel balance identity: machine-precision verification, then detection of a silent drift change with mode localization | < 1 min, CPU |
| `08_mismatch_residual_audit.py` | Sampling-free model audit: the mismatch residual R separates contraction faults from shear faults | < 1 min, CPU |

Examples:

```bash
python demos/02_noisy_input.py --seed 3
python demos/03_cnn_mnist.py --device auto --steps 300
python demos/03_cnn_mnist.py --device cuda --intervene
python demos/04_custom_hook.py
python demos/05_transformer_diagnostics.py
```

MNIST is downloaded on first use. Generated figures and CSV files go to `results/` by default. The synthetic tasks expose mechanisms under controlled conditions; they do not guarantee silent failure or intervention benefits.

## FAQ

### Isn't this just using Adam-style moments to adjust learning rates?

The default path does not read Adam state at all: it computes its own gradient moments. The numerical ingredients are deliberately conventional. The object being tested is the diagnostic mapping—what is grouped, what trend is observed, and whether a controlled intervention is justified.

### Why is the first SNR value exactly one?

After one observation, the bias-corrected raw second moment equals the squared mean by construction, so the empirical variance term is zero. Treat the first point as initialization, not evidence of a healthy group.

### Does a larger layer necessarily have a noisier SNR estimate?

No such general monotonic claim is made. Dimension, coordinate correlations, effective sample size, parameterization, and gradient scale all affect the aggregate. These effects are one reason to avoid uncalibrated cross-layer thresholds.

### Are T1, T2, T3, and T_diff computed from these moments?

No. `ChannelSnapshot` accepts externally computed values, but this repository does not identify theory channels from gradient or optimizer statistics.

## Scope

See [docs/scope.md](docs/scope.md) before interpreting an intervention result. The project welcomes additional providers, grouping rules, controlled comparisons, and failure reports.

## Development

```bash
python -m pytest tests/
python demos/01_spiral.py
python demos/02_noisy_input.py --seed 3
python demos/05_transformer_diagnostics.py
python demos/06_fault_injection.py
python demos/07_instantaneous_balance.py
python demos/08_mismatch_residual_audit.py
```

Release steps are listed in [docs/release-checklist.md](docs/release-checklist.md).

## Theory references

See [docs/theory_refs.md](docs/theory_refs.md). No arXiv identifiers are bundled because verified identifiers were not supplied. The demos are heuristic extensions, not implementations of unnamed papers.

## Citation and license

See `CITATION.cff`. A Zenodo DOI should be added only after it has actually been minted. Released under the MIT License.
