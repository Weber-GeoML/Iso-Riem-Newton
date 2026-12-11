"""Search and inspect completed experiment runs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def search_runs(
    results_root: str | Path,
    *,
    experiment: str | None = None,
    case_name: str | None = None,
    method: str | None = None,
    status: str | None = None,
    run_id_contains: str | None = None,
) -> pd.DataFrame:
    """Return matching rows from banana and/or river ``run_index.csv`` files."""

    root = Path(results_root)
    experiments = [experiment] if experiment else ["banana", "river"]
    frames: list[pd.DataFrame] = []
    for name in experiments:
        index_path = root / name / "run_index.csv"
        if not index_path.exists():
            continue
        frame = pd.read_csv(index_path)
        frame.insert(0, "experiment", name)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()

    runs = pd.concat(frames, ignore_index=True)
    if case_name:
        runs = runs[runs["case_name"].str.contains(case_name, case=False, na=False)]
    if run_id_contains:
        runs = runs[runs["run_id"].str.contains(run_id_contains, case=False, na=False)]
    if method:
        method_column = f"{method.lower()}_status"
        if method_column not in runs:
            raise ValueError("method must be 'rn' or 'irn'")
        runs = runs[runs[method_column].fillna("") != ""]
        if status:
            runs = runs[runs[method_column] == status]
    elif status:
        runs = runs[
            (runs["rn_status"] == status)
            | (runs["irn_status"] == status)
            | (runs["run_status"] == status)
        ]
    return runs.sort_values("created_at", ascending=False).reset_index(drop=True)


def load_summary(run_directory: str | Path) -> dict:
    with (Path(run_directory) / "summary.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def load_history(run_directory: str | Path, method: str) -> pd.DataFrame:
    if method not in {"rn", "irn"}:
        raise ValueError("method must be 'rn' or 'irn'")
    return pd.read_csv(Path(run_directory) / "history" / f"{method}.csv")

