# Release checklist

- [ ] Create an empty GitHub repository named `fisher-diagnostics`.
- [ ] Confirm the directory tree and remove local data, environments, and caches.
- [ ] Run `python demos/01_spiral.py`; inspect the SNR figure and verdicts.
- [ ] Run `python demos/02_noisy_input.py --seed 3`; inspect both matched runs and LR trajectories.
- [ ] Run `python demos/04_custom_hook.py`.
- [ ] Run `python demos/05_transformer_diagnostics.py`; review `results/transformer/metadata.json` and confirm diagnose-only leaves LR unchanged.
- [ ] Run `python -m pytest tests/`.
- [ ] Open the README on GitHub and verify that `results/spiral_curves.png` renders.
- [ ] Replace `<your-repository-url>` in the README with the real clone URL.
- [ ] Add verified paper identifiers in `docs/theory_refs.md`; leave the current note if none exist.
- [ ] Update author and repository metadata in `CITATION.cff` and `pyproject.toml`.
- [ ] Review `docs/scope.md`; do not turn heuristic thresholds into universal recommendations.
- [ ] Push the repository, then create and push tag `v0.2.0`.
- [ ] Archive the release with Zenodo if desired; add its DOI only after it resolves.
- [ ] Link the real repository from any paper artifact section only after the link is public.
