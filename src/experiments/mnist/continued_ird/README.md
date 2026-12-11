# MNIST continued IRD

This separate workflow supports the Introduction's Numerical Evidence contribution, the 20-minute comparison in §5.2's Results (`subsubsec:denoising-results`), and Appendix C's Matched-start timing subsection. The paper presents the timing finding in prose. The pipeline comparison and its named LaTeX tables are in [MNIST Descent - Refinement](../descent_refinement/).

## Rebuild the paper result

Run from any directory after the [root setup](../../../../README.md#setup) and [replay setup](../../../README.md#replay-saved-results). The replay uses Python's standard library and the retained scalar records.

```sh
mkdir -p "$irn_root/verification/paper-replay"
"$irn_python" -IB "$irn_root/src/experiments/mnist/continued_ird/replay.py" --output "$irn_root/verification/paper-replay/mnist-continued-ird"
```

The output directory must be new. Omit `--output` to check all hashes and recompute the result without writing. The command derives the prose and companion LaTeX table from the 30 original continued-IRD scalar traces and the October IRN return records. It also writes the paired outcomes and explicitly missing equal-time observations as CSV. The command checks its counts, equal-time coverage, and median IRD wall time against the saved November summary.

`data/fixture_manifest.json` identifies every target, accepted prefix length, saved coordinate, decoded image, noisy datum, and matching October checkpoint. `data/source_records.json` records the original manifests and historical driver hashes. The source archive ID is `paired_switch_benchmark_20261111/ird_only_run_02`; its October source is `matched30_v2_shared3_20261027_01`. The packaged JSON traces are the original records. The portable IRN archive strips local filesystem prefixes and omits the two separate fresh IRN pilots.

The reconstructed comparison counts a recorded IRN return at or below `rho = 0.002` within 1,200 seconds. All 30 continued IRD measurements were stopped by their clock. The archived IRN runs used their original 20-update cap and had no per-iterate timestamps. An IRN return later than the cutoff leaves its cutoff residual unknown. See the generated report for the later IRN outcomes.

## Fresh timing from a new switch

[mnist.ipynb](../../../../mnist.ipynb) starts this comparison automatically after its denoising run reaches an eligible IRD switch. Continued Armijo IRD and Iso-Exp IRN use independent copies of that fresh switch. Each gets a separate clock and up to 1,200 seconds. The notebook setup verifies the public inputs. The worker checks the selected datum, switch and bundled chart before measuring. Input-only checks and cases without an eligible fresh switch skip timing. The paper uses archived IRN return times, and the notebook times both methods anew.

## Standalone continued-IRD check

The [shared MNIST smoke](../run_smoke.py) checks the numerical kernels. `measure_ird.py` is the standalone, single-target counterpart for continued IRD. It reuses the recorded solver settings. Its recorder traces accepted states, map trials, length calls, and costs. Startup and warm-up are outside its clock. Fresh measurements have their own environment and observation costs and do not replace the archived results.

Follow the [shared MNIST fixture instructions](../descent_refinement/README.md#fresh-endpoint-retry) for the Python environment, pinned Iso-Riem-Opt checkout and rank-20 cache. The private November bundle belongs in the external fixture directory as `november-matched-switch-inputs.pt` and has SHA-256 `357a355317a1f36646c90b8ed8b3903b54d97301a18e0df7a543bbabf1ab65e6`. The private files are external to this workflow. An authorized custodian can supply the byte-exact archived November `inputs.pt`; verify it against `data/fixture_manifest.json`. The original preparation packed each October target's saved Armijo IRD `z_checkpoint`, `x_checkpoint`, and noisy `datum` under `<case_id>/z`, `<case_id>/x`, and `<case_id>/datum`. The loader also checks the individual tensor identities. An equivalent repack has different archive bytes and does not substitute for the archived bundle in the CLI. A caller with an already prepared chart can use `measure_case` directly with verified tensors.

```sh
"$irn_python" -IB "$irn_root/src/experiments/mnist/continued_ird/measure_ird.py" \
  --upstream "$mnist_fixtures/Iso-Riem-Opt" \
  --cache "$mnist_fixtures/mnist_rank20_seed31_1aea1b.pt" \
  --inputs "$mnist_fixtures/november-matched-switch-inputs.pt" \
  --target seed31-val-p037-i20215-d0-o1 \
  --wall-seconds 60 --max-updates 1
```

The command writes one new timing record to stdout and progress to stderr. Redirect them separately into a local verification directory outside the checkout to keep a local receipt. The 60-second, one-update example is just a smoke cap. For a selected case under the original policy, use `--wall-seconds 1200` and omit `--max-updates`. The loader verifies the stored chart/model identities. The record reports the actual kernel files and runtime used.
