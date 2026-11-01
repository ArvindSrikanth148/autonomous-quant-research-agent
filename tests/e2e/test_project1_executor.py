from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from quant_agent.adapters.project1_adapter import Project1Adapter
from quant_agent.research.experiment_executor import (
    ExecutionContext,
    build_default_executor,
)
from quant_agent.schemas.execution import ExperimentPlan, OperationStep

PROJECT1_ROOT = Path(
    os.environ.get(
        "QUANT_PROJECT1_ROOT",
        str(Path(__file__).resolve().parents[2] / "vendor" / "project1_engine"),
    )
)


@pytest.mark.integration
def test_executor_runs_plan_through_real_project1_adapter() -> None:
    """Verify the real Project 2 executor-to-Project 1 execution path."""

    # Deterministic panel: 8 dates x 4 entities = 32 observations.
    dates = pd.date_range("2025-01-01", periods=8, freq="D")
    entities = ["A", "B", "C", "D"]
    signal_values = [1.0, 2.0, 3.0, 4.0]

    rows = []
    for date in dates:
        for entity, signal in zip(entities, signal_values, strict=True):
            rows.append(
                {
                    "timestamp": date,
                    "entity": entity,
                    "signal": signal,
                    "research_target": signal * 0.01,
                }
            )

    dataset = pd.DataFrame(rows).sort_values(["entity", "timestamp"]).reset_index(drop=True)

    context = ExecutionContext(
        dataset=dataset,
        dataset_id="e2e_deterministic_panel",
        feature_columns=["signal"],
        target_column="research_target",
        timestamp_column="timestamp",
        entity_column="entity",
    )

    plan = ExperimentPlan(
        name="Real adapter integration check",
        research_question=(
            "Does the deterministic signal correlate with the research target across entities?"
        ),
        dataset_id="e2e_deterministic_panel",
        steps=[
            OperationStep(
                step_id="ic",
                operation="project1.cross_sectional_ic",
                inputs={
                    "expression": {
                        "kind": "feature",
                        "feature": "signal",
                    },
                    "signal_name": "deterministic_signal",
                    "target_column": "research_target",
                    "feature_columns": ["signal"],
                },
            )
        ],
        output_steps=["ic"],
    )

    # Real adapter: no mock or fake handler.
    adapter = Project1Adapter(project1_root=PROJECT1_ROOT)
    executor = build_default_executor(project1_adapter=adapter)

    # Exercise the actual Project 2 execution path.
    result = executor.execute_plan(plan, context)

    assert result.status == "succeeded"
    assert "ic" in result.step_results
    metrics = result.step_results["ic"]

    assert metrics["ok"] is True
    assert metrics["operation"] == "evaluate_normalized_dataset_ic"
    assert metrics["dataset_id"] == "e2e_deterministic_panel"
    assert metrics["signal"] == "deterministic_signal"
    assert metrics["target"] == "research_target"
    assert metrics["rows_loaded"] == 32
    assert metrics["rows_evaluated"] == 32
    assert metrics["symbols"] == 4

    # Independent expected result: target is a positive linear
    # transformation of signal within every date.
    assert metrics["mean_ic"] == pytest.approx(1.0, abs=1e-9)
    assert metrics["mean_rank_ic"] == pytest.approx(1.0, abs=1e-9)
