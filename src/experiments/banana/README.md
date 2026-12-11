# Banana pullback experiments

This workflow reproduces the eight Banana cases in §5 and Appendix C.1. This folder contains the adopted December 8 float64 inputs and trajectories, both methods' histories and summaries, and the IRN arclength checks. The 16 manuscript panels are in [the paper figure directory](../../../paper_figures/banana/).

Use the Python environment from the [root setup](../../../README.md#setup). The commands below work from any directory after you set `irn_root` and `irn_python` using the [replay setup](../../README.md#replay-saved-results).

```sh
"$irn_python" -IB "$irn_root/src/experiments/banana/banana.py" reconstruct
"$irn_python" -IB "$irn_root/src/experiments/banana/banana.py" smoke
```

- **Reconstruct** reads the saved coordinates. It generates the target-error and projected-gradient panels, both appendix tables as LaTeX, and the outcomes table as CSV. `build/reconstruct/figure-comparison.json` records reference and regenerated PNG hashes and pixel differences.
- **Smoke** runs both frozen Newton methods from the eight saved inputs. It checks the accepted coordinates, stop statuses, update counts and IRN length defects against the archive. `build/smoke/numerical-smoke.json` records the comparisons, including exact coordinate equality. Cross-platform coordinate comparison uses `rtol=atol=5e-13`; the solver settings are separate and fixed.
- Each invocation requires a new output directory. Pass `--output another-name` to select a fresh directory inside `build/`. Plotting is headless. Temporary files and Matplotlib's cache are local to `.cache/`.

[manifest.json](manifest.json) maps the four figure labels and panels to archived case IDs. It also records the eight input configurations, hashes of the saved data and [paper figures](../../../paper_figures/banana/), and the frozen source hashes. Numerical code in [the preserved Banana solvers](../../solvers/banana/) is byte-identical to the adopted snapshot. [roundoff.py](roundoff.py) binds the unchanged arclength fallback function from that snapshot to the local entry point. All inputs are synthetic and require no downloads.

The shared stopping order is target, projected gradient, then budget. Target recovery is `1e-8`, the projected-gradient tolerance is `1e-10`, and the rounded proposed latent-step threshold is `1e-13`. The scalar Jacobian guard is `1e-14`, the escape radius is `1e10`, and the analytic iso-exponential uses relative length tolerance `1e-8`. Each case's 30- or 40-step cap is recorded in the manifest.

The scalar updates follow `eq:RN-z-update` and `eq:IRN-z-update`. The shared checks are in `tab:banana-stopping-tests`.
