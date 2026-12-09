"""Integration test for the Project 1 execution bridge.

This test uses the real Project 1 Python environment and processed dataset.
It is intentionally separate from the fast, isolated unit-test suite.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT2_ROOT = Path(__file__).resolve().parents[2]
BRIDGE_PATH = PROJECT2_ROOT / "src" / "quant_agent" / "adapters" / "project1_bridge.py"

DEFAULT_PROJECT1_ROOT = PROJECT2_ROOT / "vendor" / "project1_engine"


def get_project1_root() -> Path:
    """Resolve Project 1's repository root from the environment or local default."""
    configured_root = os.environ.get("QUANT_PROJECT1_ROOT")
    return Path(configured_root).resolve() if configured_root else DEFAULT_PROJECT1_ROOT


def project1_python(root: Path) -> Path | None:
    """Use the vendored test environment when no separate engine venv exists."""
    candidates = (root / ".venv" / "Scripts" / "python.exe", root / ".venv" / "bin" / "python")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if root.resolve() == (PROJECT2_ROOT / "vendor" / "project1_engine").resolve():
        return Path(sys.executable).resolve()
    return None


@pytest.mark.integration
def test_bridge_executes_real_project1_reversal_ic_evaluation() -> None:
    """Run the bridge against Project 1 and validate its structured response."""
    project1_root = get_project1_root()
    python_exe = project1_python(project1_root)
    dataset_path = project1_root / "data" / "processed" / "nifty100_research_panel.parquet"

    if python_exe is None:
        pytest.skip(f"Project 1 Python interpreter not found: {project1_root}")

    if not dataset_path.is_file():
        pytest.skip(f"Project 1 research panel not found: {dataset_path}")

    if not BRIDGE_PATH.is_file():
        pytest.fail(f"Bridge script not found: {BRIDGE_PATH}")

    request = {
        "operation": "evaluate_reversal_ic",
        "dataset_id": "nifty100_research_panel",
    }

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(project1_root)

    completed = subprocess.run(
        [str(python_exe), str(BRIDGE_PATH)],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        cwd=project1_root,
        env=environment,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, (
        "Project 1 bridge execution failed.\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )

    response = json.loads(completed.stdout)

    assert response["ok"] is True
    assert response["operation"] == "evaluate_reversal_ic"
    assert response["dataset_id"] == "nifty100_research_panel"
    assert response["signal"] == "reversal_5d"
    assert response["target"] == "forward_return_1d"

    assert response["rows_loaded"] > 0
    assert response["rows_evaluated"] > 0
    assert response["symbols"] > 0
    assert response["ic_observations"] > 0
    assert response["rank_ic_observations"] > 0

    assert response["date_start"] <= response["date_end"]
    assert response["mean_ic"] is None or isinstance(response["mean_ic"], (int, float))
    assert response["mean_rank_ic"] is None or isinstance(response["mean_rank_ic"], (int, float))


@pytest.mark.integration
def test_bridge_rejects_unsupported_operation() -> None:
    """Ensure the bridge refuses operations outside its explicit allowlist."""
    project1_root = get_project1_root()
    python_exe = project1_python(project1_root)

    if python_exe is None:
        pytest.skip(f"Project 1 Python interpreter not found: {project1_root}")

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(project1_root)

    completed = subprocess.run(
        [str(python_exe), str(BRIDGE_PATH)],
        input=json.dumps({"operation": "execute_arbitrary_code"}),
        text=True,
        capture_output=True,
        cwd=project1_root,
        env=environment,
        timeout=30,
        check=False,
    )

    assert completed.returncode != 0
    response = json.loads(completed.stdout)
    assert response["ok"] is False
    assert response["error_type"] == "ValueError"
    assert "Unsupported operation" in response["error"]
