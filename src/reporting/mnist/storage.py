"""Human-readable run folders and a searchable CSV index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .solvers import MethodResult


def json_safe(value: Any) -> Any:
    """Convert arrays and non-finite diagnostic values to strict JSON."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2, allow_nan=False)
        handle.write("\n")


def method_summary(result: MethodResult) -> dict:
    final = result.history[-1] if result.history else {}
    summary = {
        "status": result.status,
        "message": result.message,
        "reached_target": result.reached_target,
        "num_steps": result.num_steps,
        "z_final": result.z_final,
        "y_final": result.y_final,
        "x_final": result.x_final,
        "final_objective": final.get("objective"),
    }
    if result.method == "rn":
        summary.update(
            {
                "target_criterion": "||z_k-z_star||_2",
                "final_target_error_z": final.get("target_error_z"),
                "field_norm": "||q_k||_2",
                "final_q_norm": final.get("q_norm"),
            }
        )
    else:
        summary.update(
            {
                "target_criterion": "||x(z_k)-x(z_star)||_2",
                "final_target_error_x": final.get("target_error_x"),
                "field_norm": "||U_k xi_k||_2",
                "final_irn_field_norm_l2": final.get("irn_field_norm_l2"),
            }
        )
    return summary


def save_method_result(run_directory: Path, result: MethodResult) -> None:
    history_directory = run_directory / "history"
    array_directory = run_directory / "arrays"
    history_directory.mkdir(parents=True, exist_ok=True)
    array_directory.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(result.history)
    for column in dataframe.columns:
        if column.endswith("_json"):
            dataframe[column] = dataframe[column].map(
                lambda item: json.dumps(item) if item is not None else ""
            )
    dataframe.to_csv(history_directory / f"{result.method}.csv", index=False)
    np.savez_compressed(array_directory / f"{result.method}.npz", **result.arrays)


def append_run_index(
    results_directory: Path,
    *,
    run_id: str,
    created_at: str,
    case_name: str,
    z0: list[float],
    z_star: list[float],
    selected_methods: list[str],
    summary: dict,
    run_directory: Path,
) -> None:
    index_path = results_directory / "run_index.csv"
    row = {
        "run_id": run_id,
        "created_at": created_at,
        "case_name": case_name,
        "z0": json.dumps(z0),
        "z_star": json.dumps(z_star),
        "methods": json.dumps(selected_methods),
        "run_status": summary["run_status"],
        "rn_status": summary.get("methods", {}).get("rn", {}).get("status", ""),
        "irn_status": summary.get("methods", {}).get("irn", {}).get("status", ""),
        "run_directory": str(run_directory.resolve()),
    }
    new_row = pd.DataFrame([row])
    if index_path.exists():
        existing = pd.read_csv(index_path)
        combined = pd.concat([existing, new_row], ignore_index=True)
        combined = combined.drop_duplicates(subset=["run_id"], keep="last")
    else:
        combined = new_row
    combined.to_csv(index_path, index=False)

