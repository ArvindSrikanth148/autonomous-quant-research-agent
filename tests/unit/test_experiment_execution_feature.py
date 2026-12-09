"""End-to-end unit tests for composable experiment-plan execution."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from quant_agent.research.experiment_executor import (
    ExecutionContext,
    ExperimentExecutionError,
    ExperimentExecutor,
    build_default_executor,
)
from quant_agent.research.operation_contracts import (
    LineageContract, LineageMode, LineagePolicy, OutputLineageRule, PortContract,
)
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry
from quant_agent.schemas.execution import ExperimentPlan


def panel() -> pd.DataFrame:
    rows = []
    for date_idx, date in enumerate(pd.date_range("2025-01-01", periods=5, freq="D")):
        for entity_idx, entity in enumerate(["A", "B", "C", "D"]):
            x = float(entity_idx + 1 + date_idx * 0.2)
            rows.append({"timestamp": date, "entity": entity, "x": x,
                         "y": float((entity_idx + 1) * 0.01 + date_idx * 0.001),
                         "sector": "large" if entity_idx < 2 else "small"})
    return pd.DataFrame(rows).sort_values(["entity", "timestamp"]).reset_index(drop=True)


def context(df: pd.DataFrame | None = None) -> ExecutionContext:
    return ExecutionContext(dataset=df if df is not None else panel(), dataset_id="toy_panel",
                            feature_columns=["x"], target_column="y")


def base_plan(steps: list[dict], outputs: list[str] | None = None) -> ExperimentPlan:
    return ExperimentPlan(name="Composable test plan",
                          research_question="Does a candidate signal predict next-period returns?",
                          dataset_id="toy_panel", steps=steps, output_steps=outputs or [])


def test_plan_schema_describes_step_reference_contract() -> None:
    schema = ExperimentPlan.model_json_schema()
    plan_fields = schema["properties"]
    step_fields = schema["$defs"]["OperationStep"]["properties"]

    assert "step_id.output_key" in step_fields["inputs"]["description"]
    assert "depends_on" in step_fields["inputs"]["description"]
    assert "step_id only" in step_fields["depends_on"]["description"]
    assert "step IDs only" in plan_fields["output_steps"]["description"]


def test_required_runtime_evidence_rejects_consumer_before_handler_invocation() -> None:
    consumer_calls: list[bool] = []

    def producer(_context, _inputs):
        return {"signal": pd.Series([0.1, 0.2], index=pd.date_range("2025-01-01", periods=2))}

    def consumer(_context, _inputs):
        consumer_calls.append(True)
        return {"value": 1.0}

    registry = OperationRegistry()
    registry.register(OperationDefinition(
        "test.untracked_signal", producer, output_keys=frozenset({"signal"}),
        output_types={"signal": "series"}, output_roles={"signal": "predictive_signal"},
    ))
    registry.register(OperationDefinition(
        "test.aligned_consumer", consumer, required_inputs=frozenset({"signal"}),
        input_types={"signal": "series"}, input_roles={"signal": "predictive_signal"},
        input_contracts={"signal": PortContract(
            "series", "predictive_signal",
            lineage=LineageContract(same_dataset=True, same_row_alignment=True),
            require_runtime_confirmation=True,
        )}, output_keys=frozenset({"value"}), output_types={"value": "scalar"},
    ))
    executor = ExperimentExecutor(registry)
    registry.install_on(executor)
    plan = base_plan([
        {"step_id": "signal", "operation": "test.untracked_signal", "inputs": {}},
        {"step_id": "consume", "operation": "test.aligned_consumer",
         "depends_on": ["signal"], "inputs": {"signal": {"$ref": "signal.signal"}}},
    ], ["consume"])

    with pytest.raises(ExperimentExecutionError, match="Required runtime evidence is unavailable"):
        executor.execute_plan(plan, context())
    assert consumer_calls == []


def test_multi_input_date_mismatch_rejects_consumer_before_handler_invocation() -> None:
    consumer_calls: list[bool] = []

    def date_series(offset: int):
        def handler(_context, _inputs):
            index = pd.date_range("2025-01-01", periods=3) + pd.Timedelta(days=offset)
            return {"value": pd.Series([1.0, 2.0, 3.0], index=index)}
        return handler

    registry = OperationRegistry()
    for name, offset in (("test.left_source", 0), ("test.right_source", 1)):
        registry.register(OperationDefinition(
            name, date_series(offset), required_inputs=frozenset({"dataset"}),
            input_types={"dataset": "dataframe"}, output_keys=frozenset({"value"}),
            output_contracts={"value": PortContract("series", "numeric_series")},
            lineage_policy=LineagePolicy(outputs={"value": OutputLineageRule(
                LineageMode.TRANSFORM, input_name="dataset")}),
        ))

    def consume(_context, _inputs):
        consumer_calls.append(True)
        return {"value": 1.0}

    registry.register(OperationDefinition(
        "test.aligned_pair", consume, required_inputs=frozenset({"left", "right"}),
        input_contracts={
            "left": PortContract("series", "numeric_series", lineage=LineageContract(
                same_date_index=True, same_as="right"), require_runtime_confirmation=True),
            "right": PortContract("series", "numeric_series", lineage=LineageContract(
                same_date_index=True, same_as="left"), require_runtime_confirmation=True),
        },
        output_keys=frozenset({"value"}), output_types={"value": "scalar"},
    ))
    executor = ExperimentExecutor(registry)
    registry.install_on(executor)
    plan = base_plan([
        {"step_id": "left", "operation": "test.left_source", "inputs": {"dataset": {"$context": "research_dataset"}}},
        {"step_id": "right", "operation": "test.right_source", "inputs": {"dataset": {"$context": "research_dataset"}}},
        {"step_id": "pair", "operation": "test.aligned_pair", "depends_on": ["left", "right"],
         "inputs": {"left": {"$ref": "left.value"}, "right": {"$ref": "right.value"}}},
    ], ["pair"])
    with pytest.raises(ExperimentExecutionError, match="date-index identity differs"):
        executor.execute_plan(plan, context())
    assert consumer_calls == []


def test_plan_composes_signal_evaluation_and_ic() -> None:
    executor = build_default_executor()
    plan = base_plan([
        {"step_id": "signal", "operation": "signal.evaluate",
         "inputs": {"expression": {"kind": "feature", "feature": "x"}}},
        {"step_id": "ic", "operation": "stats.cross_sectional_ic",
         "depends_on": ["signal"],
         "inputs": {"signal": {"$ref": "signal.signal"}, "target_column": "y"}},
    ], ["ic"])

    result = executor.execute_plan(plan, context())
    assert result.status == "succeeded"
    assert result.outputs["ic"]["mean_ic"] == pytest.approx(1.0)
    assert result.outputs["ic"]["mean_rank_ic"] == pytest.approx(1.0)
    assert result.step_results["signal"]["signal"]["type"] == "Series"
    assert result.step_results["signal"]["signal"]["rows"] == len(panel())


def test_signal_expression_json_string_is_rejected_before_execution() -> None:
    from quant_agent.research.plan_validator import PlanValidationError

    executor = build_default_executor()
    plan = base_plan([
        {
            "step_id": "signal",
            "operation": "signal.evaluate",
            "inputs": {"expression": '{"kind": "feature", "feature": "x"}'},
        },
    ])

    with pytest.raises(PlanValidationError, match="does not match SignalExpression"):
        executor.execute_plan(plan, context())


@pytest.mark.parametrize(
    "expression",
    [
        {"kind": "feature", "feature": "x"},
        {"kind": "constant", "value": 2},
        {"kind": "unary", "operator": "negate", "children": [{"kind": "feature", "feature": "x"}]},
        {"kind": "binary", "operator": "add", "children": [
            {"kind": "feature", "feature": "x"}, {"kind": "constant", "value": 1}
        ]},
        {"kind": "rolling", "operator": "mean", "window": 2,
         "children": [{"kind": "feature", "feature": "x"}]},
    ],
)
def test_signal_expression_nested_forms_validate_before_handler_execution(expression) -> None:
    executor = build_default_executor()
    plan = base_plan([{
        "step_id": "signal",
        "operation": "signal.evaluate",
        "inputs": {"expression": expression},
    }])
    assert executor.execute_plan(plan, context()).status == "succeeded"


@pytest.mark.parametrize(
    "expression",
    [
        {"kind": "regression", "target": "future_return"},
        {"kind": "feature"},
        {"kind": "feature", "feature": "x", "target_column": "y"},
    ],
)
def test_invalid_or_unsupported_signal_expression_fails_preflight(expression) -> None:
    from quant_agent.research.plan_validator import PlanValidationError

    executor = build_default_executor()
    plan = base_plan([{
        "step_id": "signal",
        "operation": "signal.evaluate",
        "inputs": {"expression": expression},
    }])
    with pytest.raises(PlanValidationError, match="does not match SignalExpression"):
        executor.execute_plan(plan, context())


def test_plan_composes_signal_series_into_permutation_inference() -> None:
    executor = build_default_executor()
    plan = base_plan([
        {
            "step_id": "signal",
            "operation": "signal.evaluate",
            "inputs": {"expression": {"kind": "feature", "feature": "x"}},
        },
        {
            "step_id": "inference",
            "operation": "stats.permutation_test",
            "inputs": {
                "signal": {"$ref": "signal.signal"},
                "n_permutations": 100,
                "random_seed": 7,
            },
        },
    ], ["inference"])

    result = executor.execute_plan(plan, context())

    assert result.status == "succeeded"
    assert result.outputs["inference"]["permutations"] == 100
    assert 0 <= result.outputs["inference"]["permutation_p_value"] <= 1
    assert result.runtime_compatibility[
        "signal.evaluate.signal->stats.permutation_test.signal"
    ]["status"] == "CONFIRMED", result.runtime_compatibility


def test_plan_rejects_scalar_output_connected_to_series_input() -> None:
    from quant_agent.research.plan_validator import PlanValidationError

    executor = build_default_executor()
    plan = base_plan([
        {
            "step_id": "signal",
            "operation": "signal.evaluate",
            "inputs": {"expression": {"kind": "feature", "feature": "x"}},
        },
        {
            "step_id": "correlation",
            "operation": "stats.correlation",
            "inputs": {
                "left": {"$ref": "signal.signal"},
                "right": {"$ref": "signal.signal"},
            },
        },
        {
            "step_id": "inference",
            "operation": "stats.permutation_test",
            "inputs": {"signal": {"$ref": "correlation.correlation"}},
        },
    ])

    with pytest.raises(PlanValidationError, match="expects series.*produces scalar"):
        executor.execute_plan(plan, context())


def test_builtin_correlation_matches_independent_pairwise_reference_and_validates_inputs() -> None:
    from quant_agent.research.operation_registry import build_builtin_registry

    handler = build_builtin_registry().get("stats.correlation").handler
    left = pd.Series([1.0, 2.0, 4.0, 8.0], index=["a", "b", "c", "d"])
    right = pd.Series([2.0, 1.0, 4.0, 7.0], index=["a", "b", "c", "d"])
    # Independent Pearson reference: center both vectors and divide their
    # dot product by the geometric mean of their centered sums of squares.
    x = left.to_numpy() - left.mean()
    y = right.to_numpy() - right.mean()
    expected = float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))

    result = handler(None, {"left": left, "right": right, "method": "pearson"})
    assert result == {
        "correlation": pytest.approx(expected),
        "method": "pearson",
        "observations": 4,
    }

    with pytest.raises(ValueError, match="method must be"):
        handler(None, {"left": left, "right": right, "method": "kendall"})
    with pytest.raises(ValueError, match="identical indexes"):
        handler(None, {"left": left, "right": right.rename(index={"d": "e"})})


def test_builtin_subgroup_ic_matches_independent_group_daily_references_and_errors() -> None:
    from quant_agent.research.operation_registry import build_builtin_registry

    handler = build_builtin_registry().get("stats.subgroup_ic").handler
    df = pd.DataFrame(
        {
            "timestamp": ["2025-01-01"] * 8,
            "entity": list("ABCDEFGH"),
            "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
            "y": [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0],
            "sector": ["large"] * 4 + ["small"] * 4,
        }
    )
    expected = {"large": 1.0, "small": -1.0}
    result = handler(
        context(df),
        {
            "signal": pd.Series(df["x"]),
            "group_column": "sector",
            "target_column": "y",
            "timestamp_column": "timestamp",
        },
    )
    actual = result["daily_metrics"].set_index("group")["ic"].to_dict()
    assert actual == pytest.approx(expected)
    assert result["summary"].set_index("group")["dates"].to_dict() == {
        "large": 1,
        "small": 1,
    }

    with pytest.raises(ValueError, match="Required subgroup column is missing"):
        handler(
            context(df),
            {"signal": pd.Series(df["x"]), "group_column": "missing"},
        )
    with pytest.raises(ValueError, match="No subgroup/date cells"):
        handler(
            context(df),
            {"signal": pd.Series([1.0] * len(df)), "group_column": "sector"},
        )


def test_custom_operation_can_be_registered_without_changing_plan_schema() -> None:
    executor = build_default_executor()
    executor.register_operation(
        "custom.robustness_probe",
        lambda ctx, inputs: {
            "rows": len(inputs["dataset"]),
            "median": float(inputs["dataset"]["x"].median()),
        },
        optional_inputs={"dataset"},
        output_keys={"rows", "median"},
    )
    plan = base_plan([{"step_id": "probe", "operation": "custom.robustness_probe",
                       "inputs": {"dataset": {"$ref": "split.discovery"}},
                       "depends_on": ["split"]},
                      {"step_id": "split", "operation": "validation.temporal_split",
                       "inputs": {"split_date": "2025-01-04"}}], ["probe"])
    # The plan can list steps out of dependency order; executor topologically sorts it.
    result = executor.execute_plan(plan, context())
    assert result.outputs["probe"]["rows"] > 0
    assert result.outputs["probe"]["median"] > 0


def test_temporal_split_produces_disjoint_chronological_periods() -> None:
    executor = build_default_executor()
    plan = base_plan([{"step_id": "split", "operation": "validation.temporal_split",
                       "inputs": {"split_date": "2025-01-04"}}], ["split"])
    result = executor.execute_plan(plan, context())
    discovery = result.outputs["split"]["discovery"]
    validation = result.outputs["split"]["validation"]
    assert discovery.timestamp.max() < validation.timestamp.min()
    assert len(discovery) + len(validation) == len(panel())


def test_legacy_temporal_split_id_adapts_project1_and_preserves_plan_outputs() -> None:
    from quant_agent.adapters.project1_operations import build_composable_registry

    source = panel().rename(columns={"timestamp": "observed_at"})
    source["observed_at"] = source["observed_at"].dt.strftime("%Y-%m-%d")
    source.index = [index // 2 for index in range(len(source))]
    split_date = "2025-01-04"
    context_with_strings = ExecutionContext(
        dataset=source,
        dataset_id="toy_panel",
        feature_columns=["x"],
        target_column="y",
        timestamp_column="observed_at",
    )

    # Differential reference: invoke the registered Project 1 contract on the
    # normalized copy and use its result row markers to recover source records.
    normalized = source.copy()
    normalized["__reference_row_id__"] = np.arange(len(normalized))
    normalized["observed_at"] = pd.to_datetime(normalized["observed_at"], errors="raise")
    p1_split = build_composable_registry(include_builtin=False).get(
        "p1.validation.oos_split"
    ).handler
    p1_result = p1_split(
        context_with_strings,
        {"panel": normalized, "split_date": split_date, "date_column": "observed_at"},
    )
    expected_discovery = source.iloc[
        p1_result["result_1"]["__reference_row_id__"].to_numpy(dtype=int)
    ]
    expected_validation = source.iloc[
        p1_result["result_2"]["__reference_row_id__"].to_numpy(dtype=int)
    ]

    plan = base_plan([{
        "step_id": "split",
        "operation": "validation.temporal_split",
        "inputs": {"split_date": split_date},
    }], ["split"])
    result = build_default_executor().execute_plan(plan, context_with_strings)

    assert result.status == "succeeded"
    pd.testing.assert_frame_equal(result.outputs["split"]["discovery"], expected_discovery)
    pd.testing.assert_frame_equal(result.outputs["split"]["validation"], expected_validation)
    assert result.outputs["split"]["split_date"] == pd.Timestamp(split_date)
    assert result.outputs["split"]["discovery_rows"] == len(expected_discovery)
    assert result.outputs["split"]["validation_rows"] == len(expected_validation)


@pytest.mark.parametrize("split_date", ["2024-12-31", "2025-01-06"])
def test_temporal_split_outside_observed_range_fails_preflight(split_date: str) -> None:
    from quant_agent.research.plan_validator import PlanValidationError

    executor = build_default_executor()
    plan = base_plan([{
        "step_id": "split",
        "operation": "validation.temporal_split",
        "inputs": {"split_date": split_date},
    }])
    with pytest.raises(PlanValidationError, match="observed range"):
        executor.execute_plan(plan, context())


def test_temporal_split_preflight_uses_context_timestamp_column() -> None:
    from quant_agent.research.plan_validator import PlanValidationError

    df = panel().rename(columns={"timestamp": "observed_at"})
    custom_context = ExecutionContext(
        dataset=df,
        dataset_id="toy_panel",
        feature_columns=["x"],
        target_column="y",
        timestamp_column="observed_at",
    )
    executor = build_default_executor()
    plan = base_plan([{
        "step_id": "split",
        "operation": "validation.temporal_split",
        "inputs": {"split_date": "2024-12-31"},
    }])
    with pytest.raises(PlanValidationError, match="observed range"):
        executor.execute_plan(plan, custom_context)


def test_plan_rejects_missing_dependency_and_unknown_reference() -> None:
    with pytest.raises(ValidationError, match="unknown dependencies"):
        base_plan([{"step_id": "a", "operation": "stats.correlation", "depends_on": ["missing"]}])
    with pytest.raises(ValidationError, match="references unknown step"):
        base_plan([{"step_id": "a", "operation": "stats.correlation",
                    "inputs": {"left": {"$ref": "missing.signal"}}}])


def test_plan_rejects_dependency_cycle() -> None:
    with pytest.raises(ValidationError, match="cycle"):
        base_plan([
            {"step_id": "a", "operation": "custom.a", "depends_on": ["b"]},
            {"step_id": "b", "operation": "custom.b", "depends_on": ["a"]},
        ])


def test_plan_infers_dependency_from_explicit_step_output_reference() -> None:
    plan = base_plan([
        {"step_id": "a", "operation": "signal.evaluate",
         "inputs": {"expression": {"kind": "feature", "feature": "x"}}},
        {"step_id": "b", "operation": "stats.correlation",
         "inputs": {"left": {"$ref": "a.signal"}}},
    ])

    assert plan.steps[1].depends_on == ["a"]


def test_unknown_operation_fails_with_step_context() -> None:
    executor = build_default_executor()
    plan = base_plan(
        [{"step_id": "bad", "operation": "custom.not_registered"}],
    )
    plan.required_capabilities = ["custom.not_registered"]
    with pytest.raises(ExperimentExecutionError, match="Unsupported required capabilities.*custom.not_registered"):
        executor.execute_plan(plan, context())


def test_preflight_reports_required_capability_omitted_from_workflow() -> None:
    from quant_agent.research.plan_validator import PlanValidationError

    plan = base_plan(
        [{"step_id": "corr", "operation": "stats.correlation",
          "inputs": {"left": [1.0, 2.0], "right": [2.0, 3.0]}}]
    )
    plan.required_capabilities = ["stats.permutation_test"]
    with pytest.raises(PlanValidationError, match="declared but absent from the workflow"):
        build_default_executor().execute_plan(plan, context())


@pytest.mark.parametrize(
    ("reference", "message"),
    [("signal.not_a_real_output", "undeclared output"),
     ("signal.expression", "expects series.*produces mapping")],
)
def test_static_reference_contract_rejects_missing_keys_and_known_type_mismatch(reference, message) -> None:
    from quant_agent.research.plan_validator import PlanValidationError

    plan = base_plan([
        {"step_id": "signal", "operation": "signal.evaluate",
         "inputs": {"expression": {"kind": "feature", "feature": "x"}}},
        {"step_id": "corr", "operation": "stats.correlation", "depends_on": ["signal"],
         "inputs": {"left": {"$ref": reference}, "right": pd.Series([1.0, 2.0])}},
    ])
    with pytest.raises(PlanValidationError, match=message):
        build_default_executor().execute_plan(plan, context())


def test_ridge_fit_rejects_inputs_that_do_not_follow_chronological_split() -> None:
    from quant_agent.research.plan_validator import PlanValidationError

    df = panel()
    plan = base_plan([{
        "step_id": "fit", "operation": "model.fit_ridge",
        "inputs": {
            "train_df": df.iloc[:8].copy(), "validation_df": df.iloc[8:].copy(),
            "feature_columns": ["x"], "target_column": "y",
        },
    }])
    with pytest.raises(PlanValidationError, match="reference a chronological split output directly"):
        build_default_executor().execute_plan(plan, context(df))


def test_ridge_fit_rejects_known_feature_construction_before_split() -> None:
    from quant_agent.research.plan_validator import PlanValidationError

    df = panel()
    plan = base_plan([
        {"step_id": "features", "operation": "p1.features.returns",
         "inputs": {"panel": df, "price_column": "x", "periods": [1]}},
        {"step_id": "split", "operation": "p1.validation.oos_split", "depends_on": ["features"],
         "inputs": {"panel": {"$ref": "features.data"}, "split_date": "2025-01-04",
                    "date_column": "timestamp"}},
        {"step_id": "fit", "operation": "model.fit_ridge", "depends_on": ["split"],
         "inputs": {"train_df": {"$ref": "split.result_1"},
                    "validation_df": {"$ref": "split.result_2"},
                    "feature_columns": ["x"], "target_column": "y",
                    "date_column": "timestamp"}},
    ])
    with pytest.raises(PlanValidationError, match="feature operations ran before split"):
        build_default_executor().execute_plan(plan, context(df))


def test_operation_exception_is_wrapped_with_step_id() -> None:
    executor = build_default_executor()
    executor.register_operation(
        "custom.fail",
        lambda ctx, inputs: (_ for _ in ()).throw(RuntimeError("boom")),
        required_inputs=set(),
        output_keys={"error"},
    )
    plan = base_plan([{"step_id": "broken", "operation": "custom.fail"}])
    with pytest.raises(ExperimentExecutionError, match="broken.*boom"):
        executor.execute_plan(plan, context())


def test_permutation_test_is_reproducible_and_returns_valid_p_value() -> None:
    executor = build_default_executor()
    plan = base_plan([
        {"step_id": "signal", "operation": "signal.evaluate",
         "inputs": {"expression": {"kind": "feature", "feature": "x"}}},
        {"step_id": "permutation", "operation": "stats.permutation_test", "depends_on": ["signal"],
         "inputs": {"signal": {"$ref": "signal.signal"}, "n_permutations": 100, "random_seed": 7}},
    ], ["permutation"])
    first = executor.execute_plan(plan, context()).outputs["permutation"]
    second = executor.execute_plan(plan, context()).outputs["permutation"]
    assert first["permutation_p_value"] == second["permutation_p_value"]
    assert 0 < first["permutation_p_value"] <= 1


def test_context_rejects_missing_feature_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        ExecutionContext(dataset=pd.DataFrame({"timestamp": ["2025-01-01"], "y": [1]}),
                         dataset_id="toy_panel", feature_columns=["x"], target_column="y")


def test_project1_ic_is_an_operation_inside_a_general_plan() -> None:
    class FakeAdapter:
        def __init__(self):
            self.calls = []

        def evaluate_signal_metrics(self, df, **kwargs):
            self.calls.append((df, kwargs))
            return {"ok": True, "mean_ic": 0.12, "mean_rank_ic": 0.15,
                    "rows_evaluated": len(df)}

    from quant_agent.research.experiment_executor import register_project1_ic_operation

    adapter = FakeAdapter()
    executor = build_default_executor()
    register_project1_ic_operation(executor, adapter)
    plan = base_plan([{
        "step_id": "p1_ic", "operation": "project1.cross_sectional_ic",
        "inputs": {"expression": {"kind": "feature", "feature": "x"},
                   "signal_name": "candidate_x"},
    }], ["p1_ic"])

    result = executor.execute_plan(plan, context())
    assert result.outputs["p1_ic"]["mean_ic"] == pytest.approx(0.12)
    assert adapter.calls[0][0] is not None
    assert adapter.calls[0][1]["signal_name"] == "candidate_x"


def test_conditional_step_runs_only_when_metric_meets_predicate() -> None:
    executor = build_default_executor()
    executor.register_operation(
        "custom.metric", lambda ctx, inputs: {"score": 0.8},
        required_inputs=set(), output_keys={"score"},
    )
    executor.register_operation(
        "custom.follow_up", lambda ctx, inputs: {"ran": True},
        required_inputs=set(), output_keys={"ran"},
    )
    plan = base_plan([
        {"step_id": "baseline", "operation": "custom.metric"},
        {"step_id": "follow_up", "operation": "custom.follow_up",
         "depends_on": ["baseline"],
         "condition": {"ref": "baseline.score", "operator": "gt", "value": 0.5}},
    ], ["follow_up"])
    result = executor.execute_plan(plan, context())
    assert result.outputs["follow_up"]["ran"] is True


def test_conditional_step_is_marked_skipped_when_predicate_is_false() -> None:
    executor = build_default_executor()
    executor.register_operation(
        "custom.metric", lambda ctx, inputs: {"score": 0.2},
        required_inputs=set(), output_keys={"score"},
    )
    executor.register_operation(
        "custom.follow_up", lambda ctx, inputs: {"ran": True},
        required_inputs=set(), output_keys={"ran"},
    )
    plan = base_plan([
        {"step_id": "baseline", "operation": "custom.metric"},
        {"step_id": "follow_up", "operation": "custom.follow_up",
         "depends_on": ["baseline"],
         "condition": {"ref": "baseline.score", "operator": "gt", "value": 0.5}},
    ], ["follow_up"])
    result = executor.execute_plan(plan, context())
    assert result.outputs["follow_up"]["skipped"] is True


def test_condition_reference_infers_dependency() -> None:
    plan = base_plan([
        {"step_id": "baseline", "operation": "custom.metric"},
        {"step_id": "follow_up", "operation": "custom.follow_up",
         "condition": {"ref": "baseline.score", "operator": "gt", "value": 0.5}},
    ])

    assert plan.steps[1].depends_on == ["baseline"]
def test_invalid_plan_is_rejected_before_any_handler_runs() -> None:
    executor = ExperimentExecutor()
    calls = []

    executor.register_operation(
        "custom.first",
        lambda ctx, inputs: calls.append("first") or {"value": 1},
    )
    executor.register_operation(
        "custom.second",
        lambda ctx, inputs: calls.append("second") or {"value": 2},
    )

    # The first step is valid, but the second operation is not registered.
    plan = base_plan([
        {"step_id": "first", "operation": "custom.first", "inputs": {}},
        {
            "step_id": "second",
            "operation": "custom.not_registered",
            "depends_on": ["first"],
            "inputs": {},
        },
    ])

    with pytest.raises(ExperimentExecutionError):
        executor.execute_plan(plan, context())

    assert calls == []
def test_missing_required_input_is_rejected_before_any_handler_runs() -> None:
    from quant_agent.research.operation_registry import (
        OperationDefinition,
        OperationRegistry,
    )
    from quant_agent.research.plan_validator import (
        PlanValidationError,
        validate_plan,
    )

    calls = []
    registry = OperationRegistry()
    registry.register(
        OperationDefinition(
            name="custom.requires_input",
            handler=lambda ctx, inputs: calls.append("ran") or {"value": 1},
            required_inputs=frozenset({"required_value"}),
            output_keys=frozenset({"value"}),
        )
    )

    plan = base_plan([
        {
            "step_id": "first",
            "operation": "custom.requires_input",
            "inputs": {},
        }
    ])

    with pytest.raises(PlanValidationError, match="missing inputs"):
        validate_plan(
            plan,
            registry,
            dataset=panel(),
            feature_columns=["x"],
        )

    assert calls == []
