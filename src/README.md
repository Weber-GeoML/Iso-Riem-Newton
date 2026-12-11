# Source layout

The implementation files live in the functional directories below. Each study retains the source used for its paper runs.

| Directory | What it contains |
|---|---|
| [diffeomorphisms/](diffeomorphisms/) | Synthetic maps and the pinned upstream MNIST flow loader |
| [geometry/](geometry/) | Pullback geometry, Banana and River iso-exponential kernels, and MNIST chart preparation |
| [inverse_problems/](inverse_problems/) | Least-squares objectives and target validation |
| [solvers/](solvers/) | Separate Banana, River R1–R4, River R5, and MNIST solvers |
| [reporting/](reporting/) | Plotting, storage, and result inspection |
| [experiments/](experiments/) | Paper configurations, execution and replay workflows, and common runners |

The notebooks use `irn_sources.load(...)` to assemble the original relative import paths across the functional folders. [source-layout.json](source-layout.json) maps historical paths to the source files. MNIST retains its historical module name for serialized records. Its geometry kernel and the refinement modules are in `solvers/mnist/denoising/` so the original sibling-file provenance checks still work.

## Replay saved results

From a separate Terminal in the repository root, run the commands below after [Setup](../README.md#setup). Replay uses the included records. Choose new output names for each repeat.

```sh
irn_root="$PWD"
irn_python="$(conda run -n irn-mnist python -c 'import sys; print(sys.executable)')"
mkdir -p "$irn_root/verification/paper-replay"
"$irn_python" -IB "$irn_root/src/experiments/banana/banana.py" reconstruct --output paper-replay
"$irn_python" -IB "$irn_root/src/experiments/river/run.py" replay --protocol r1-r4 --output "$irn_root/verification/paper-replay/river-r1-r4"
"$irn_python" -IB "$irn_root/src/experiments/river/run.py" replay --protocol r5 --output "$irn_root/verification/paper-replay/river-r5"
"$irn_python" -IB "$irn_root/src/experiments/mnist/descent_refinement/reproduce.py" --output "$irn_root/verification/paper-replay/mnist-descent-refinement"
"$irn_python" -IB "$irn_root/src/experiments/mnist/continued_ird/replay.py" --output "$irn_root/verification/paper-replay/mnist-continued-ird"
```

| Workflow | Default replay output |
|---|---|
| Banana | `src/experiments/banana/build/paper-replay/` |
| River R1–R4 | `verification/paper-replay/river-r1-r4/` |
| River R5 | `verification/paper-replay/river-r5/` |
| MNIST Descent - Refinement | `verification/paper-replay/mnist-descent-refinement/` |
| MNIST continued IRD | `verification/paper-replay/mnist-continued-ird/` |

The [River runner guide](experiments/river/) also has a command for the combined R1–R5 recovery output.

## Paper output files

- [Banana](../banana.ipynb) groups the panels under `positive/` and `negative/`. A filename combines the case stem below with `_target_error.png` (Figures 5 and 7) or `_field_norm.png` (Figures 6 and 8). The fresh and replay directories and the [shipped panels](../paper_figures/banana/) share these names.

| Panel position | Positive case stem | Negative case stem |
|---|---|---|
| (a) top left | `positive_z0_10_run_c5e60f69` | `negative_z0_m1p010101_run_216e2760` |
| (b) top right | `positive_z0_100_run_7fb9f76c` | `negative_z0_1p818182_run_d8e268a5` |
| (c) bottom left | `positive_z0_1000_run_f301e48d` | `negative_z0_2p222222_run_35eaf76e` |
| (d) bottom right | `positive_z0_10000_run_e465a15d` | `negative_z0_20_run_e62cdf94` |

- [River R5](../river_r5.ipynb) lists the four matching PNG filenames under **Results**. The outcome maps put RN above IRN. The central-interval panels put RN to the left of IRN.

- [MNIST](../mnist.ipynb) displays its paper panels in manuscript order. In Figures 11–13, the top row runs from `clean.png`, `noisy.png`, and `baseline.png` (RD only for Figures 11 and 13, RD + RN for Figure 12) to `iso-irn.png` and `exp-irn.png`. The bottom row shows `full-history.png` and `newton-refinement.png`. The [recorded MNIST results](../paper_figures/mnist_descent_refinement/All%2030%20Cases/) include the full-cohort PDF, outcomes, and timing summaries.

Figures 1–4 and 14 are manuscript illustrations. Figure 3 (`fig:learned-map-newton-example`) uses the manuscript’s saved PDF.
