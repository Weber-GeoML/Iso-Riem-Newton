# MNIST Descent - Refinement

Use the [root setup](../../../../README.md#setup), then set `irn_root` and `irn_python` using the [replay setup](../../../README.md#replay-saved-results) and choose a new output directory.

```sh
"$irn_python" -IB "$irn_root/src/experiments/mnist/descent_refinement/reproduce.py" \
  --output "$irn_root/verification/paper-replay/mnist-descent-refinement"
```

The command checks its public input hashes and rebuilds the tables and all 21 panels. The only image inputs are the 15 native 28×28 grayscale display rasters for the three paper cases. They were computed from the October clean, noisy, and final endpoint tensors by undoing normalization, clipping to the display range, and rounding to 8 bits. Their native hashes and every expanded display pixel were checked against the archived panel evidence. The renderer expands those rasters and redraws six history panels from saved accepted-iterate records. The [paper PNGs](../../../../paper_figures/mnist_descent_refinement/) are copies for inspection. Replay compares its outputs against the paper hashes stored in `reference/paper.json`.

| Paper label | Generated output |
|---|---|
| `tab:mnist-overview` | `mnist-overview.tex` |
| `tab:mnist-algorithm-settings` | `mnist-algorithm-settings.tex` |
| `fig:mnist-capped-digit-zero` | `mnist_figures/digit0/`, case `002_seed31-val-p050-i41126-d0-o3` |
| `fig:mnist-digit-one` | `mnist_figures/digit1/`, case `004_seed31-val-p003-i33433-d1-o2` |
| `fig:mnist-digit-eight` | `mnist_figures/digit8/`, case `026_seed31-val-p024-i03517-d8-o3` |

`data/matched-results.json` holds 90 scalar pipeline outcomes and the per-target unclipped, normalized RMSE used for the tables. `data/paper-figure-inputs.json` holds the three plotted traces and their paper rasters. `data/provenance.json` records original archive, target, figure-input, and frozen-source identities. `verification.json` reports the regenerated counts and per-panel pixel and file matches. Saved-output replay needs Pillow and Matplotlib with the paper setup versions. The continuation timing uses the separate [MNIST continued IRD](../continued_ird/).

The shared October numerical routine is in `campaign/shared3_runner.py` with its original settings in `configs/`. Its frozen [solvers](../../../solvers/mnist/denoising/), [chart preparation](../../../geometry/mnist/denoising/), and [upstream model loader](../../../diffeomorphisms/mnist/denoising/) are grouped by function. [Source layout](../../../source-layout.json) resolves historical `src/irn_experiments/` entries. The scoped public results support the paper figures and tables. The fresh notebook fetches and verifies the original public inputs. See [attribution and asset status](../../../../NOTICE.md) for the paper images.

## Fresh paper case

Use [mnist.ipynb](../../../../mnist.ipynb) after the root setup. Set `CASE` to a number from 1 to 30 and choose **Run → Run All Cells**. The setup fetches the pinned Iso-Riem-Opt checkout, verifies the pretrained flow and MNIST data, and rebuilds the 30 paired inputs. It loads the included rank-20 chart. The pictured digits are CASE 5 (digit 1), CASE 27 (digit 8), and CASE 3 (digit 0).

The notebook then starts the matched-start comparison from the fresh IRD switch, with up to 1,200 seconds per method. The original denoising run took about 28 minutes for CASE 5 and 40 minutes for CASE 27. Set `INPUT_ONLY = True` in the setup cell to verify inputs and evaluate the initial objective without solving or timing.

The finished descent cell shows the fresh table, reconstructions, and residual histories inline. For a displayed digit it also saves the seven paper-style panels under `descent_refinement/paper-panels/`. Output defaults to the sibling `irn-mnist-runs/` directory. Use `OUTPUT_ROOT` to choose another location outside the checkout and input trees.

The endpoint retry check below is a separate historical verification command with its own fixtures.

## Fresh endpoint retry

Use the Conda environment from the [root setup](../../../../README.md#setup). Choose a private fixture directory outside the checkout and obtain the pinned upstream checkout there.

```sh
mnist_fixtures="/absolute/path/to/private-mnist-fixtures"
mkdir -p "$mnist_fixtures"
git clone https://github.com/Weber-GeoML/Iso-Riem-Opt.git "$mnist_fixtures/Iso-Riem-Opt"
git -C "$mnist_fixtures/Iso-Riem-Opt" checkout --detach 1aea1b16f28932610761cf62adf0012aa65b3427
```

Verify the checkout's `models/mnist_28x28/model.pth` against SHA-256 `c932c6159bf59c09e44bc60718d04581312fce9d39b4ca140ec42ffe2e949871`. The numerical entry point validates the revision and the scientific files it uses. Request the other exact archived files from an authorized custodian and verify them before placing them in the same private fixture directory.

| File | SHA-256 |
|---|---|
| `mnist_rank20_seed31_1aea1b.pt` | `ca943efddffd696a22e94e7db4bbcb31c380e62b2d5860f33d99a29a454a2915` |
| `endpoint-retry-50527.pt` | `ab902bd7e10e1892c6f68271dfebb516b5d6df832c1322f39662cf11eac31ce2` |
| `endpoint-retry-50527-reference.json` | `14922780209d20215a990497867ae749bac9ce556777d8e7266f4598b8c6452f` |

With the absolute project path and Python from the replay setup above, run from any directory.

```sh
mnist_smoke="/absolute/path/to/verification/mnist-endpoint"
"$irn_python" -IB "$irn_root/src/experiments/mnist/run_smoke.py" \
    --fixtures "$mnist_fixtures" --output "$mnist_smoke"
```

The command writes `result.json` under `$mnist_smoke`. Add `--preflight` to verify the inputs and imports without running a solver. It exercises the archived late-Newton state through the shared-target runner in `alg:mnist-matched-arms`. The projected-nullspace direction follows `prop:projected-nullspace`, and the endpoint retry is specified in `app:mnist-settings`.
