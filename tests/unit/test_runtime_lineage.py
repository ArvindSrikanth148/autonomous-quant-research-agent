from __future__ import annotations

import pandas as pd
import pytest

from quant_agent.research.experiment_executor import (
    ExecutionContext, ExperimentExecutor, build_default_executor,
)
from quant_agent.research.operation_contracts import (
    LineageMode, LineagePolicy, OutputLineageRule, PortContract,
)
from quant_agent.research.operation_registry import OperationDefinition
from quant_agent.research.plan_validator import PlanValidationError
from quant_agent.research.research_request_service import fingerprint_execution_context
from quant_agent.schemas.execution import ExperimentPlan


def _plan(steps, outputs=None):
    return ExperimentPlan(
        name="Context binding test",
        research_question="Does the trusted context binding preserve lineage?",
        dataset_id="lineage-panel",
        steps=steps,
        output_steps=outputs or [],
    )


def _context():
    frame = pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=8).repeat(3),
        "Symbol": ["A", "B", "C"] * 8,
        "Close": [10.0 + i for i in range(24)],
        "x": [float(i) for i in range(24)],
        "y": [float(i) / 100 for i in range(24)],
    })
    return ExecutionContext(
        dataset=frame, dataset_id="lineage-panel", feature_columns=["x"],
        target_column="y", timestamp_column="Date", entity_column="Symbol",
    )


def test_project1_panel_operation_binds_root_dataset_without_serializing_frame():
    context = _context()
    plan = _plan([{
        "step_id": "returns", "operation": "p1.alpha.future_returns",
        "inputs": {
            "panel": {"$context": "research_dataset"},
            "price_column": "Close", "date_column": "Date", "group_column": "Symbol",
            "horizon": 1,
        },
    }], ["returns"])

    result = build_default_executor().execute_plan(plan, context)
    assert isinstance(result.outputs["returns"]["data"], pd.DataFrame)
    assert "future_return_1d" in result.outputs["returns"]["data"].columns
    assert plan.model_dump(mode="json")["steps"][0]["inputs"]["panel"] == {
        "$context": "research_dataset"
    }
    lineage = result.runtime_lineage["returns"]["data"]
    assert lineage["trusted"] is True
    assert lineage["dataset_fingerprint"] == fingerprint_execution_context(context)
    from quant_agent.research.runtime_lineage import root_lineage
    root = root_lineage(
        context.dataset, dataset_id=context.dataset_id,
        dataset_fingerprint=fingerprint_execution_context(context),
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
    )
    assert lineage["row_alignment_id"] != root.row_alignment_id


@pytest.mark.parametrize(
    "binding,context_resources,error",
    [
        ({"$context": "missing"}, {}, "unknown context resource"),
        ({"$context": "text"}, {"text": "not a frame"}, "expects dataframe"),
        ({"$context": "research_dataset", "dataset_id": "forged"}, {}, "must contain only"),
    ],
)
def test_context_binding_rejects_unknown_wrong_type_and_provenance_injection(
    binding, context_resources, error,
):
    context = _context()
    context.context_resources = context_resources
    plan = _plan([{
        "step_id": "returns", "operation": "p1.alpha.future_returns",
        "inputs": {"panel": binding, "price_column": "Close", "date_column": "Date",
                   "group_column": "Symbol"},
    }])
    with pytest.raises(PlanValidationError, match=error):
        build_default_executor().execute_plan(plan, context)


def test_lineage_policies_are_generic_and_distinguish_preservation_from_transform():
    executor = build_default_executor()
    registry = executor._operation_registry
    assert registry is not None
    registry.register(OperationDefinition(
        "custom.copy_panel", lambda ctx, inputs: {"frame": inputs["frame"].copy()},
        required_inputs=frozenset({"frame"}), output_keys=frozenset({"frame"}),
        input_types={"frame": "dataframe"}, output_types={"frame": "dataframe"},
        input_contracts={"frame": PortContract("dataframe", "panel")},
        output_contracts={"frame": PortContract("dataframe", "panel")},
        lineage_policy=LineagePolicy(outputs={"frame": OutputLineageRule(
            LineageMode.PRESERVE, input_name="frame",
        )}),
    ))
    executor.register_operation("custom.copy_panel", lambda ctx, inputs: {"frame": inputs["frame"].copy()},
                                required_inputs={"frame"}, output_keys={"frame"})
    registry.register(OperationDefinition(
        "custom.add_column", lambda ctx, inputs: {
            "frame": inputs["frame"].assign(extra=1),
        },
        required_inputs=frozenset({"frame"}), output_keys=frozenset({"frame"}),
        input_types={"frame": "dataframe"}, output_types={"frame": "dataframe"},
        input_contracts={"frame": PortContract("dataframe", "panel")},
        output_contracts={"frame": PortContract("dataframe", "panel")},
        lineage_policy=LineagePolicy(outputs={"frame": OutputLineageRule(
            LineageMode.PRESERVE, input_name="frame",
        )}),
    ))
    executor.register_operation("custom.add_column", lambda ctx, inputs: {
        "frame": inputs["frame"].assign(extra=1),
    }, required_inputs={"frame"}, output_keys={"frame"})
    registry.register(OperationDefinition(
        "custom.filter_panel", lambda ctx, inputs: {"frame": inputs["frame"].iloc[1:].copy()},
        required_inputs=frozenset({"frame"}), output_keys=frozenset({"frame"}),
        input_types={"frame": "dataframe"}, output_types={"frame": "dataframe"},
        input_contracts={"frame": PortContract("dataframe", "panel")},
        output_contracts={"frame": PortContract("dataframe", "panel")},
        lineage_policy=LineagePolicy(outputs={"frame": OutputLineageRule(
            LineageMode.TRANSFORM, input_name="frame",
        )}),
    ))
    executor.register_operation("custom.filter_panel", lambda ctx, inputs: {"frame": inputs["frame"].iloc[1:].copy()},
                                required_inputs={"frame"}, output_keys={"frame"})
    registry.register(OperationDefinition(
        "custom.sort_panel", lambda ctx, inputs: {
            "frame": inputs["frame"].sort_values("x", ascending=False).reset_index(drop=True),
        },
        required_inputs=frozenset({"frame"}), output_keys=frozenset({"frame"}),
        input_types={"frame": "dataframe"}, output_types={"frame": "dataframe"},
        input_contracts={"frame": PortContract("dataframe", "panel")},
        output_contracts={"frame": PortContract("dataframe", "panel")},
        lineage_policy=LineagePolicy(outputs={"frame": OutputLineageRule(
            LineageMode.TRANSFORM, input_name="frame",
        )}),
    ))
    executor.register_operation("custom.sort_panel", lambda ctx, inputs: {
        "frame": inputs["frame"].sort_values("x", ascending=False).reset_index(drop=True),
    }, required_inputs={"frame"}, output_keys={"frame"})
    plan = _plan([
        {"step_id": "copy", "operation": "custom.copy_panel",
         "inputs": {"frame": {"$context": "research_dataset"}}},
        {"step_id": "augmented", "operation": "custom.add_column", "depends_on": ["copy"],
         "inputs": {"frame": {"$ref": "copy.frame"}}},
        {"step_id": "filter", "operation": "custom.filter_panel", "depends_on": ["augmented"],
         "inputs": {"frame": {"$ref": "augmented.frame"}}},
        {"step_id": "sorted", "operation": "custom.sort_panel", "depends_on": ["copy"],
         "inputs": {"frame": {"$ref": "copy.frame"}}},
    ], ["filter"])
    result = executor.execute_plan(plan, _context())
    root = result.runtime_lineage["copy"]["frame"]
    copied = result.runtime_lineage["copy"]["frame"]
    filtered = result.runtime_lineage["filter"]["frame"]
    assert root["dataset_fingerprint"] == fingerprint_execution_context(_context())
    assert copied["row_alignment_id"] == root["row_alignment_id"]
    assert result.runtime_lineage["augmented"]["frame"]["row_alignment_id"] == root["row_alignment_id"]
    assert filtered["dataset_fingerprint"] == root["dataset_fingerprint"]
    assert filtered["row_alignment_id"] != root["row_alignment_id"]
    assert result.runtime_lineage["sorted"]["frame"]["row_alignment_id"] != root["row_alignment_id"]


def test_temporal_split_lineage_has_shared_ancestry_distinct_roles_and_rows():
    context = _context()
    plan = _plan([{
        "step_id": "split", "operation": "validation.temporal_split",
        "inputs": {"split_date": "2025-01-05"},
    }], ["split"])
    result = build_default_executor().execute_plan(plan, context)
    train = result.runtime_lineage["split"]["discovery"]
    validation = result.runtime_lineage["split"]["validation"]
    assert train["dataset_fingerprint"] == validation["dataset_fingerprint"]
    assert train["split_id"] == validation["split_id"]
    assert train["partition_role"] == "train"
    assert validation["partition_role"] == "validation"
    assert train["row_alignment_id"] != validation["row_alignment_id"]
    assert pd.Timestamp(train["end_date"]) < pd.Timestamp(validation["start_date"])


def test_signal_lineage_uses_explicitly_bound_dataset_not_context_default():
    context = _context()
    alternate = context.dataset.iloc[::2].copy()
    context.context_resources = {"alternate_panel": alternate}
    plan = _plan([{
        "step_id": "signal", "operation": "signal.evaluate",
        "inputs": {
            "dataset": {"$context": "alternate_panel"},
            "expression": {"kind": "feature", "feature": "x"},
        },
    }], ["signal"])
    result = build_default_executor().execute_plan(plan, context)
    lineage = result.runtime_lineage["signal"]["signal"]
    assert lineage["dataset_id"] == "lineage-panel:alternate_panel"
    assert lineage["dataset_fingerprint"] != fingerprint_execution_context(context)
    assert len(result.outputs["signal"]["signal"]) == len(alternate)


def test_portfolio_weight_transformation_preserves_dataset_ancestry_not_row_alignment():
    rows = [
        {"Date": date, "Symbol": f"S{entity}", "signal": entity, "ret": entity / 100}
        for date in pd.date_range("2025-01-01", periods=5)
        for entity in range(10)
    ]
    frame = pd.DataFrame(rows)
    context = ExecutionContext(
        dataset=frame, dataset_id="lineage-panel", feature_columns=["signal"],
        target_column="ret", timestamp_column="Date", entity_column="Symbol",
    )
    plan = _plan([{
        "step_id": "weights", "operation": "p1.portfolio.build_equal_weight_long_short",
        "inputs": {"panel": {"$context": "research_dataset"}, "signal_column": "signal",
                   "return_column": "ret", "date_column": "Date", "group_column": "Symbol",
                   "n_quantiles": 2},
    }], ["weights"])
    result = build_default_executor().execute_plan(plan, context)
    from quant_agent.research.runtime_lineage import root_lineage
    root = root_lineage(
        frame, dataset_id=context.dataset_id,
        dataset_fingerprint=fingerprint_execution_context(context),
        timestamp_column="Date", entity_column="Symbol",
    )
    weights = result.outputs["weights"]["result_1"]
    evidence = result.runtime_lineage["weights"]["result_1"]
    assert isinstance(weights, pd.DataFrame)
    assert evidence["dataset_fingerprint"] == root.dataset_fingerprint
    assert evidence["row_alignment_id"] != root.row_alignment_id
    assert evidence["schema_roles"]["portfolio_weight"] == "weight"


def test_context_resource_fingerprint_change_is_detected_by_execution_fingerprint():
    first = _context()
    first.context_resources = {"alternate_panel": first.dataset.copy()}
    second = _context()
    changed = second.dataset.copy()
    changed.loc[0, "x"] += 100
    second.context_resources = {"alternate_panel": changed}
    assert fingerprint_execution_context(first) != fingerprint_execution_context(second)


def test_runtime_split_evidence_composes_with_ridge_joint_input_constraints():
    context = _context()
    plan = _plan([
        {"step_id": "split", "operation": "validation.temporal_split",
         "inputs": {"split_date": "2025-01-06"}},
        {"step_id": "fit", "operation": "model.fit_ridge", "depends_on": ["split"],
         "inputs": {"train_df": {"$ref": "split.discovery"},
                    "validation_df": {"$ref": "split.validation"},
                    "feature_columns": ["x"], "target_column": "y",
                    "date_column": "Date", "alphas": [1.0]}},
    ], ["fit"])
    result = build_default_executor().execute_plan(plan, context)
    assert result.status == "succeeded"
    assert result.outputs["fit"]["model"]
