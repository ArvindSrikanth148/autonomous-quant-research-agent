"""Integration tests for normalized-dataset bridge evaluation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT2_ROOT = Path(__file__).resolve().parents[2]
BRIDGE_PATH = PROJECT2_ROOT / "src" / "quant_agent" / "adapters" / "project1_bridge.py"
DEFAULT_PROJECT1_ROOT = PROJECT2_ROOT / "vendor" / "project1_engine"


def get_project1_root() -> Path:
    """Resolve Project 1's repository root."""
    configured_root = os.environ.get("QUANT_PROJECT1_ROOT")
    return Path(configured_root).resolve() if configured_root else DEFAULT_PROJECT1_ROOT


def run_bridge(
    request: dict,
    project1_root: Path,
) -> subprocess.CompletedProcess:
    """Run the bridge using Project 1's own Python interpreter."""
    python_exe = project1_root / ".venv" / "Scripts" / "python.exe"
    if not python_exe.is_file():
        python_exe = project1_root / ".venv" / "bin" / "python"
    if not python_exe.is_file():
        vendored_root = (PROJECT2_ROOT / "vendor" / "project1_engine").resolve()
        if project1_root.resolve() == vendored_root:
            python_exe = Path(sys.executable).resolve()
        else:
            pytest.skip(f"Project 1 Python interpreter not found: {project1_root}")

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(project1_root)

    return subprocess.run(
        [str(python_exe), str(BRIDGE_PATH)],
        input=json.dumps(request, allow_nan=False),
        text=True,
        capture_output=True,
        cwd=project1_root,
        env=environment,
        timeout=60,
        check=False,
    )


def make_normalized_panel(path: Path) -> pd.DataFrame:
    """Write normalized panel data with an existing numeric target."""
    rows = []
    dates = pd.date_range("2025-01-01", periods=8, freq="D")
    offsets = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}

    for entity, offset in offsets.items():
        for index, timestamp in enumerate(dates):
            rows.append(
                {
                    "timestamp": timestamp,
                    "entity": entity,
                    "signal": offset + index * 0.1,
                    "research_target": offset * 0.01 + index * 0.001,
                }
            )

    df = pd.DataFrame(rows).sort_values(["entity", "timestamp"]).reset_index(drop=True)
    df.to_parquet(path, index=False)
    return df


def normalized_request(
    artifact_path: Path,
    *,
    feature: str = "signal",
) -> dict:
    """Build the normalized-artifact request contract."""
    return {
        "operation": "evaluate_normalized_dataset_ic",
        "dataset_id": "test_panel",
        "artifact_path": str(artifact_path.resolve()),
        "timestamp_column": "timestamp",
        "entity_column": "entity",
        "target_column": "research_target",
        "feature_columns": ["signal"],
        "signal_name": "configured_signal",
        "expression": {"kind": "feature", "feature": feature},
    }


@pytest.mark.integration
def test_bridge_evaluates_normalized_parquet_artifact(
    tmp_path: Path,
) -> None:
    """A normalized artifact is evaluated without source-column mappings."""
    project1_root = get_project1_root()
    artifact_path = tmp_path / "normalized_panel.parquet"
    make_normalized_panel(artifact_path)

    completed = run_bridge(
        normalized_request(artifact_path),
        project1_root,
    )
    assert completed.returncode == 0, f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"

    response = json.loads(completed.stdout)
    assert response["ok"] is True
    assert response["operation"] == "evaluate_normalized_dataset_ic"
    assert response["dataset_id"] == "test_panel"
    assert response["signal"] == "configured_signal"
    assert response["target"] == "research_target"
    assert response["rows_loaded"] == 32
    assert response["rows_evaluated"] == 32
    assert response["symbols"] == 4
    assert response["ic_observations"] > 0
    assert response["rank_ic_observations"] > 0
    assert response["date_start"] == "2025-01-01"
    assert response["date_end"] == "2025-01-08"


@pytest.mark.integration
def test_bridge_preserves_missing_targets_in_normalized_artifact(
    tmp_path: Path,
) -> None:
    """Rows with missing targets are excluded from evaluation, not loading."""
    project1_root = get_project1_root()
    artifact_path = tmp_path / "normalized_panel.parquet"
    df = make_normalized_panel(artifact_path)

    last_rows = df.groupby("entity").tail(1).index
    df.loc[last_rows, "research_target"] = float("nan")
    df.to_parquet(artifact_path, index=False)

    completed = run_bridge(
        normalized_request(artifact_path),
        project1_root,
    )
    assert completed.returncode == 0, f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"

    response = json.loads(completed.stdout)
    assert response["ok"] is True
    assert response["rows_loaded"] == 32
    assert response["rows_evaluated"] == 28
    assert response["symbols"] == 4


@pytest.mark.integration
def test_bridge_rejects_feature_not_in_declared_contract(
    tmp_path: Path,
) -> None:
    """The expression cannot access a column omitted from feature_columns."""
    project1_root = get_project1_root()
    artifact_path = tmp_path / "normalized_panel.parquet"
    make_normalized_panel(artifact_path)

    completed = run_bridge(
        normalized_request(artifact_path, feature="entity"),
        project1_root,
    )
    assert completed.returncode != 0

    response = json.loads(completed.stdout)
    assert response["ok"] is False
    assert response["error_type"] == "ValueError"
    assert "not allowlisted" in response["error"]


@pytest.mark.integration
def test_bridge_rejects_missing_normalized_artifact(
    tmp_path: Path,
) -> None:
    """A nonexistent normalized artifact produces a structured error."""
    project1_root = get_project1_root()
    request = normalized_request(tmp_path / "missing.parquet")

    completed = run_bridge(request, project1_root)
    assert completed.returncode != 0

    response = json.loads(completed.stdout)
    assert response["ok"] is False
    assert response["error_type"] == "FileNotFoundError"
    assert "Normalized dataset artifact not found" in response["error"]
