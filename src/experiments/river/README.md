# River

Use the Python environment from the [root setup](../../../README.md#setup). The commands below work from any directory after you set `irn_root` and `irn_python` using the [replay setup](../../README.md#replay-saved-results). Pass a new output directory whose parent exists.

```sh
mkdir -p "$irn_root/verification/paper-replay"
"$irn_python" -IB "$irn_root/src/experiments/river/run.py" replay --protocol r1-r4 --output "$irn_root/verification/paper-replay/river-r1-r4"
"$irn_python" -IB "$irn_root/src/experiments/river/run.py" replay --protocol r5 --output "$irn_root/verification/paper-replay/river-r5"
"$irn_python" -IB "$irn_root/src/experiments/river/run.py" tables --output "$irn_root/verification/paper-replay/river-all-tables"
```

- **December R1–R4.** Replays 655 configurations and 695 case memberships. Outputs the main and appendix local coefficient tables and the R1–R4 rows of the supplementary recovery table.
- **November R5.** Replays 6,174 main-grid and 459 boundary cases. Outputs four figure panels, the underlying counts and central intervals, the R5 summary table and the R5 rows of the supplementary recovery table.
- **Combined tables.** Rebuilds all four paper tables as CSV. Use it to obtain the full `river_supplementary_recovery.csv` in paper order.

Each replay compares its outputs with the recorded paper cells or figure references. For fresh trajectories, open [River R1–R4](../../../river_r1_r4.ipynb) or [River R5](../../../river_r5.ipynb) and choose **Run All**.

The source snapshots are in [the R1–R4 solver directory](../../solvers/river_r1_r4/) and [the R5 solver directory](../../solvers/river_r5/). [Provenance](reference/provenance.json) records the versions and case IDs. The shared December stopping rules and the separate November native stopping and physical outcome classification follow `app:river-protocol`. R5 uses nominal relative arclength tolerance `1e-8`, with a separate floating-point fallback.
