# Reference outputs

These files were produced by the checked-in demo commands with the default seeds. They are examples for visual inspection, not benchmark evidence.

- `spiral_curves.png` and `spiral_snr.csv`: 240-step CPU spiral classification run; final mini-batch loss 0.4318.
- `noisy_input_comparison.png`, `noisy_input_snr.png`, and `noisy_input_summary.csv`: two matched 300-step runs with five informative inputs and 25 independent noise inputs. In the intervention run, the final learning rates are approximately 0.010000 for `signal`, 0.004434 for `noise`, and 0.003708 for `readout`.
- The reference noisy-input run does **not** improve the tail-loss standard deviation: baseline 0.026303 versus SNR-scaled 0.027056 over the last 60 steps. This negative result is retained deliberately; the figure demonstrates a mechanism, not a benefit.
- `mnist_cnn_curves.png` and `mnist_cnn_snr.csv`: 300-step CPU run of the small CNN; final mini-batch loss 0.1398.
- `transformer/snr.png`, `transformer/snr.csv`, and `transformer/metadata.json`: 30-step diagnose-only Transformer encoder run using SGD + momentum. The learning rate remains 0.02, and metadata records the four automatic groups (`input`, two Transformer blocks, and `readout`). The late-phase interval intentionally produces fewer points.

- `fault_injection_comparison.png`, `fault_injection_runs.csv`, and `fault_injection_layers.csv`: matched 500-step runs with an intermittent gradient explosion injected into `fc2` from step 250 under SGD+momentum. Blind training diverges; a uniform global clamp stabilizes at a worse plateau; the per-layer controller recovers to the pre-fault loss and concentrates its clamping budget on the faulted layer and its downstream victim. Mechanism demonstration, not a universal benefit claim.
- `instantaneous_balance.png` and `instantaneous_balance.csv`: verification and detection runs of the instantaneous channel-balance identity for linear-Gaussian SGD. With the true drift assumed, the balance residual is at machine precision at every recorded instant; a silent drift change lifts it by ~13 orders of magnitude until the monitor re-fits the drift. The three-term sum vanishing is not a health certificate (multimode cancellation).
- `mismatch_residual_audit.png` and `mismatch_residual_audit.csv`: sampling-free audit of an estimated Ornstein-Uhlenbeck drift. The clean arm sets the estimation-noise floor; a contraction fault lights up the trace part of R (~9x floor) while a shear fault lights up the traceless part (~28x floor), matching the channel attribution of the companion theory.

Exact floating-point values can vary with PyTorch version, BLAS backend, and device. `summary.csv` contains the compact spiral summary; the other CSV files retain full histories or intervention-specific fields.
