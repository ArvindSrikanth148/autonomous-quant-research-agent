from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from langchain_core.runnables import RunnableLambda

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.decomposed_scientific_planner import DecomposedPlanningError, DecomposedScientificPlanner
from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.expression_translation import ExpressionTranslationError, translate_signal_formula
from quant_agent.research.scientific_templates import ScientificTemplateRegistry
from quant_agent.schemas.decomposed_planning import (
    LogicalMethodGraph, ScientificDecisionResolution, ScientificHandoff,
)
from quant_agent.schemas.scientific_artifacts import ScientificGraphBinding


def _panel() -> pd.DataFrame:
    rows = []
    for d in range(32):
        for i in range(8):
            rows.append({"Date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=d),
                "Symbol": f"S{i}", "Close": 100 + i + d * (0.2 + i * 0.01),
                "Volume": 1000 + 30 * i + 4 * d, "future": i * 0.002 + d * 0.0001,
                "regime": "low" if i < 4 else "high"})
    return pd.DataFrame(rows)


class _ScriptedModel:
    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def with_structured_output(self, schema: type, **kwargs: Any):
        self.calls.append({"schema": schema, "kwargs": kwargs})
        response = self.responses.pop(0)
        return RunnableLambda(lambda _: response)


def _handoff(*, question: str = "Does this feature predict the declared future outcome?",
             rationale: str = "The test isolates a predictive association with an available target.",
             steps: list[str] | None = None, **changes: Any) -> dict[str, Any]:
    data = {"status": "ready", "question": question, "rationale": rationale,
        "steps": steps or ["Construct the specified signal.", "Evaluate daily predictive association."]}
    data.update(changes)
    return data


def _planner(graph: dict[str, Any], *, third: Any | None = None,
             catalog: ScientificTemplateRegistry | None = None,
             handoff: dict[str, Any] | None = None):
    handoff = handoff or _handoff()
    if "step_implementations" not in graph:
        components = ([f"method:{node['id']}" for node in graph.get("methods", [])]
                      + [f"signal:{item['name']}" for item in graph.get("signals", [])]
                      + [f"transform:{index}" for index, _ in enumerate(graph.get("feature_transforms", []))])
        graph["step_implementations"] = {f"S{index + 1}": components for index, _ in enumerate(handoff["steps"])}
    first = _ScriptedModel([handoff])
    second = _ScriptedModel([graph])
    third_model = _ScriptedModel([third] if third is not None else [])
    return DecomposedScientificPlanner(first, second, third_model, template_registry=catalog), first, second, third_model


def _compile(planner: DecomposedScientificPlanner, *, artifacts=None, bindings=None):
    frame = _panel()
    registry = build_composable_registry(include_builtin=True)
    result = planner.plan(objective="Study whether available predictors forecast the future outcome.",
        research_question="Study whether available predictors forecast the future outcome.", context="Synthetic deterministic fixture.",
        dataset=frame, dataset_id="fixture-v1", feature_columns=["Close", "Volume"],
        target_column="future", timestamp_column="Date", entity_column="Symbol", registry=registry,
        artifact_descriptions=artifacts or [], artifact_bindings=bindings or {})
    return frame, result


def test_expression_parser_preserves_precedence_and_allowlisted_ast() -> None:
    expr = translate_signal_formula("-return_3d * log(volume_ratio) + abs(Close / 2)",
        available_features={"return_3d", "volume_ratio", "Close"})
    assert expr.kind.value == "binary" and expr.operator.value == "add"
    assert expr.children[0].operator.value == "multiply"
    assert expr.children[0].children[0].operator.value == "negate"
    rolling = translate_signal_formula("mean(Close, 20)", available_features={"Close"})
    assert rolling.kind.value == "rolling" and rolling.window == 20


@pytest.mark.parametrize("formula", [
    "__import__('os').system('x')", "Close ** 2", "mean(Close, 1)", "log(Unknown)",
    "Close /", "abs(Close, 2)",
])
def test_expression_parser_rejects_unsupported_or_ambiguous_syntax(formula: str) -> None:
    with pytest.raises(ExpressionTranslationError):
        translate_signal_formula(formula, available_features={"Close"})


def test_baseline_predictive_pipeline_compiles_executes_and_skips_llm3() -> None:
    graph = {"methods": [{"id": "evaluate", "template": "predictive_association"}],
        "signals": [{"name": "existing", "formula": "Close"}],
        "step_implementations": {"S1": ["signal:existing"], "S2": ["method:evaluate"]}}
    handoff = _handoff(question="Does the existing close-price signal associate with the next-period outcome?",
        rationale="The signal and declared future target already exist; measure date-wise cross-sectional association.",
        steps=["Use the existing close-price signal.", "Evaluate daily cross-sectional association against the declared future outcome."])
    planner, first, second, third = _planner(graph, handoff=handoff)
    frame, result = _compile(planner)
    assert third.calls == [] and result.trace["llm3"]["invoked"] is False
    assert "operation IDs" not in result.trace["stages"][0]["prompt"]
    stage1_payload = json.loads(result.trace["stages"][0]["prompt"].split("\nHUMAN\n", 1)[1])
    assert "supported_methods" in stage1_payload["active_capability_overview"]
    assert stage1_payload["active_capability_overview"]["enforced_experiment_complexity_limits"]["method_nodes"] == 12
    stage2_payload = json.loads(result.trace["stages"][1]["prompt"].split("\nHUMAN\n", 1)[1])
    assert {item["name"] for item in stage2_payload["dataset_resources"]["columns"]} >= {"Close", "Volume", "future"}
    assert stage2_payload["dataset_resources"]["date_boundaries"]["start"].startswith("2024-01-01")
    assert "generated_features" in stage2_payload["feature_signal_capabilities"]["transforms"]["returns"]
    assert all("required_parameters" in item for item in stage2_payload["method_contracts"])
    assert result.trace["scientific_step_mapping"] == {"S1": ["signal:existing"], "S2": ["method:evaluate"]}
    run = build_default_executor().execute_plan(result.compilation.plan,
        ExecutionContext(frame, "fixture-v1", ["Close", "Volume"], "future", "Date", "Symbol"))
    assert run.status == "succeeded"
    assert run.outputs["evaluate_predictive_association"]["daily_metrics"].shape[0] > 0
    assert result.trace["model_invocations"] == 2


def test_novel_formula_and_features_translate_and_execute() -> None:
    graph = {"methods": [{"id": "evaluate", "template": "predictive_association"}],
        "signals": [{"name": "abnormal_volume_reversal", "formula": "-return_3d * log(volume_ratio)"}],
        "feature_transforms": [
            {"template": "returns", "parameters": {"price_column": "Close", "periods": [3]}},
            {"template": "volume", "parameters": {"volume_column": "Volume", "window": 5}},
        ], "step_implementations": {"S1": ["transform:0", "transform:1"],
            "S2": ["signal:abnormal_volume_reversal"], "S3": ["method:evaluate"]}}
    handoff = _handoff(question="Does negative three-day return weighted by abnormal volume predict the future outcome?",
        rationale="This isolates whether volume context changes the predictive content of short-horizon reversal.",
        steps=["Calculate three-day returns and volume relative to its trailing five-day mean.",
               "Construct negative three-day return multiplied by log relative volume.",
               "Evaluate that signal against the declared future outcome."],
        required_signal_formulas=["-return_3d * log(volume_ratio)"],
        required_parameters=[{"name": "periods", "value": [3]}, {"name": "window", "value": 5}])
    planner, _, _, third = _planner(graph, handoff=handoff)
    frame, result = _compile(planner)
    assert not third.calls
    run = build_default_executor().execute_plan(result.compilation.plan,
        ExecutionContext(frame, "fixture-v1", ["Close", "Volume"], "future", "Date", "Symbol"))
    assert run.status == "succeeded"
    transformed = run.outputs["feature_1_volume"]["data"]
    expected = -transformed.groupby("Symbol")["Close"].pct_change(3) * np.log(
        transformed["Volume"] / transformed.groupby("Symbol")["Volume"].transform(
            lambda x: x.rolling(5, min_periods=5).mean()))
    signal_step = next(step.step_id for step in result.compilation.plan.steps if step.operation == "signal.evaluate")
    np.testing.assert_allclose(run.outputs[signal_step]["signal"], expected, equal_nan=True)


def test_analysis_to_inference_composition_resolves_explicit_output_without_llm3() -> None:
    graph = {"methods": [
        {"id": "inference", "template": "ic_statistics_inference", "inputs": {
            "ic_observations": {"kind": "method_output", "producer": "evaluation", "output": "ic_observations"}}},
        {"id": "evaluation", "template": "predictive_association"}],
        "signals": [{"name": "close_signal", "formula": "Close"}],
        "step_implementations": {"S1": ["signal:close_signal", "method:evaluation"], "S2": ["method:inference"]}}
    handoff = _handoff(question="Is the close signal's daily predictive association statistically distinguishable from zero?",
        rationale="First obtain date-level IC observations, then summarize their mean, dispersion and t statistic.",
        steps=["Evaluate the close-price signal using daily cross-sectional IC.",
               "Summarize the resulting daily IC observations with statistical inference."])
    planner, _, _, third = _planner(graph, handoff=handoff)
    frame, result = _compile(planner)
    assert result.compilation.graph_order == ("evaluation", "inference")
    assert third.calls == []
    run = build_default_executor().execute_plan(result.compilation.plan,
        ExecutionContext(frame, "fixture-v1", ["Close", "Volume"], "future", "Date", "Symbol"))
    assert run.status == "succeeded"


def test_ambiguous_multi_output_relationship_calls_only_llm3_for_output_choice() -> None:
    graph = {"methods": [
        {"id": "inference", "template": "ic_statistics_inference", "inputs": {
            "ic_observations": {"kind": "method_output", "producer": "evaluation"}}},
        {"id": "evaluation", "template": "predictive_association"}],
        "signals": [{"name": "close_signal", "formula": "Close"}],
        "step_implementations": {"S1": ["signal:close_signal", "method:evaluation"], "S2": ["method:inference"]}}
    handoff = _handoff(question="Estimate close-signal daily association and summarize it inferentially.",
        rationale="The second method consumes the daily IC output of the predictive analysis.",
        steps=["Evaluate the close signal against the declared outcome.", "Summarize daily IC observations with statistical inference."])
    choice = {"status": "resolved", "choices": {"inference.ic_observations": "evaluation.ic_observations"}}
    planner, _, _, third = _planner(graph, third=choice, handoff=handoff)
    _, result = _compile(planner)
    assert len(third.calls) == 1
    prompt = result.trace["stages"][2]["prompt"]
    assert "inference.ic_observations" in prompt
    assert "version" not in prompt and "feature_transforms" not in prompt
    assert result.trace["llm3"]["invoked"] is True


def test_two_named_signals_and_paired_comparison_compile() -> None:
    graph = {"methods": [
        {"id": "left", "template": "predictive_association", "inputs": {"signal": {"kind": "signal", "entity": "up"}}},
        {"id": "right", "template": "predictive_association", "inputs": {"signal": {"kind": "signal", "entity": "down"}}},
        {"id": "comparison", "template": "compare_ic_evaluations", "inputs": {
            "left": {"kind": "method_output", "producer": "left", "output": "ic_observations"},
            "right": {"kind": "method_output", "producer": "right", "output": "ic_observations"}}}],
        "signals": [{"name": "up", "formula": "Close"}, {"name": "down", "formula": "-Close"}],
        "step_implementations": {"S1": ["signal:up", "method:left"], "S2": ["signal:down", "method:right"], "S3": ["method:comparison"]}}
    handoff = _handoff(question="Does the close-price ranking outperform its sign-reversed counterpart?",
        rationale="Both signals need daily association estimates on the same sample before paired comparison.",
        steps=["Evaluate the close-price signal against the future outcome.",
               "Evaluate the sign-reversed close signal against the same outcome and dates.",
               "Compare their aligned daily IC observations with paired inference."])
    planner, _, _, third = _planner(graph, handoff=handoff)
    _, result = _compile(planner)
    assert len(result.design.signal_definitions) == 2
    assert not third.calls
    assert len(result.compilation.plan.steps) == 5


def test_temporal_partition_conditional_binding_and_parameter_are_preserved() -> None:
    graph = {"methods": [
        {"id": "split", "template": "temporal_partition", "parameters": {"split_date": "2024-01-20"}},
        {"id": "conditional", "template": "conditional_association", "parameters": {"group_column": "regime"},
         "inputs": {"panel": {"kind": "method_output", "producer": "split", "output": "validation_partition"}}}],
        "signals": [{"name": "close_signal", "formula": "Close"}],
        "step_implementations": {"S1": ["method:split"], "S2": ["signal:close_signal", "method:conditional"]}}
    handoff = _handoff(question="Does close-price predictiveness differ between the existing low- and high-volatility regimes?",
        rationale="Restrict subgroup estimates to later validation dates and use the existing regime labels.",
        steps=["Create a chronological partition at 2024-01-20.",
               "Evaluate close-price association within existing regime groups in the validation partition."],
        required_parameters=[{"name": "split_date", "value": "2024-01-20"}, {"name": "group_column", "value": "regime"}])
    planner, _, _, third = _planner(graph, handoff=handoff)
    _, result = _compile(planner)
    assert result.design.analyses[1].parameters["group_column"] == "regime"
    assert result.design.analyses[1].inputs["panel"] == "split.validation_partition"
    assert not third.calls


def test_artifact_binding_reuses_explicit_compatible_daily_ic_artifact() -> None:
    frame = _panel(); frame.attrs["prediction_horizon"] = "1d"; fingerprint = "fingerprint-v1"
    binding = ScientificGraphBinding(reference="@artifact:A1", structural_type="dataframe",
        semantic_role="daily_ic_series", dataset_id="fixture-v1", dataset_fingerprint=fingerprint,
        alignment_key="row-domain", row_alignment="dataset", target_identity="future", prediction_horizon="1d")
    graph = {"methods": [{"id": "inference", "template": "ic_statistics_inference", "inputs": {
        "ic_observations": {"kind": "artifact", "artifact_alias": "A1"}}}],
        "step_implementations": {"S1": ["method:inference"], "S2": ["method:inference"]}}
    handoff = _handoff(question="Does the saved daily IC evidence support a nonzero mean association?",
        rationale="A compatible daily IC artifact exists, so reuse it and calculate the requested summary inference.",
        steps=["Reuse the compatible saved daily IC observations.", "Calculate statistical summary inference for their mean."])
    planner, _, _, third = _planner(graph, handoff=handoff)
    planner_result = planner.plan(objective="Assess the significance of the daily signal association.",
        research_question="Assess the significance of the daily signal association.", context="Reuse the listed daily IC artifact.",
        dataset=frame, dataset_id="fixture-v1", feature_columns=["Close", "Volume"], target_column="future",
        timestamp_column="Date", entity_column="Symbol", registry=build_composable_registry(include_builtin=True),
        artifact_descriptions=[{"reference": "@artifact:A1", "logical_name": "Prior daily IC", "semantic_role": "daily_ic_series",
            "structural_type": "dataframe", "availability_status": "available"}],
        artifact_bindings={"A1": {"binding": binding, "status": "available", "resource_name": "artifact_a1"}},
        compile_kwargs={"dataset_fingerprint": fingerprint, "prediction_horizon": "1d"})
    assert planner_result.design.analyses[0].inputs["ic_observations"] == "@artifact:A1"
    assert not third.calls


def test_missing_and_unsupported_outcomes_do_not_call_llm3() -> None:
    first = _ScriptedModel([_handoff(status="needs_prerequisite", steps=[], unresolved_prerequisites=["declared target is absent"])])
    second = _ScriptedModel([]); third = _ScriptedModel([])
    planner = DecomposedScientificPlanner(first, second, third)
    frame = _panel()
    with pytest.raises(DecomposedPlanningError, match="needs_prerequisite"):
        planner.plan(objective="Investigate target predictiveness.", research_question="Investigate target predictiveness.",
            context="", dataset=frame, dataset_id="fixture-v1", feature_columns=["Close"], target_column="future",
            timestamp_column="Date", entity_column="Symbol", registry=build_composable_registry(include_builtin=True))
    assert not third.calls


def test_ambiguous_column_parameter_invokes_llm3_and_never_guesses() -> None:
    graph = {"methods": [{"id": "liquidity", "template": "liquidity_features", "parameters": {
        "price_column": "price", "volume_column": "Volume"}}]}
    choice = {"status": "resolved", "choices": {"liquidity.parameters.price_column": "Close"}}
    planner, _, _, third = _planner(graph, third=choice, catalog=ScientificTemplateRegistry.expanded_catalog())
    _, result = _compile(planner)
    assert result.design.analyses[0].parameters["price_column"] == "Close"
    assert len(third.calls) == 1


def test_expanded_portfolio_cost_risk_graph_uses_same_generic_resolver() -> None:
    graph = {"methods": [
        {"id": "portfolio", "template": "long_short_portfolio", "parameters": {
            "signal_column": "Close", "return_column": "future", "n_quantiles": 4}},
        {"id": "costs", "template": "transaction_cost_analysis", "parameters": {"cost_rate": 0.001},
         "inputs": {"gross_returns": {"kind": "method_output", "producer": "portfolio", "output": "gross_returns"},
                    "turnover": {"kind": "method_output", "producer": "portfolio", "output": "turnover"}}},
        {"id": "risk", "template": "portfolio_risk_profile", "inputs": {
            "returns": {"kind": "method_output", "producer": "portfolio", "output": "gross_returns"}}}],
        "signals": []}
    planner, _, _, third = _planner(graph, catalog=ScientificTemplateRegistry.expanded_catalog())
    frame, result = _compile(planner)
    run = build_default_executor().execute_plan(result.compilation.plan,
        ExecutionContext(frame, "fixture-v1", ["Close", "Volume"], "future", "Date", "Symbol"))
    assert run.status == "succeeded"
    assert result.compilation.selected_templates == ("long_short_portfolio", "transaction_cost_analysis", "portfolio_risk_profile")
    assert not third.calls


def test_expanded_ridge_prediction_and_unsupported_signal_portfolio_are_explicit() -> None:
    graph = {"methods": [{"id": "ridge", "template": "ridge_oos_evaluation", "parameters": {
        "feature_columns": ["Close", "Volume"], "validation_start": "2024-01-10", "test_start": "2024-01-20"}}]}
    planner, _, _, _ = _planner(graph, catalog=ScientificTemplateRegistry.expanded_catalog())
    frame, result = _compile(planner)
    run = build_default_executor().execute_plan(result.compilation.plan,
        ExecutionContext(frame, "fixture-v1", ["Close", "Volume"], "future", "Date", "Symbol"))
    assert run.status == "succeeded"
    assert run.outputs["ridge_predict"]["data"]["Date"].min() >= pd.Timestamp("2024-01-20")

    unsupported = {"methods": [{"id": "portfolio", "template": "long_short_portfolio", "parameters": {
        "signal_column": "Close", "return_column": "future"}}], "signals": [{"name": "generated", "formula": "Close"}]}
    planner, _, _, third = _planner(unsupported, catalog=ScientificTemplateRegistry.expanded_catalog())
    with pytest.raises(DecomposedPlanningError, match="cannot currently bind") as exc:
        _compile(planner)
    assert exc.value.classification == "unsupported_capability"
    assert not third.calls


def test_expanded_feature_producer_composes_into_predictive_method() -> None:
    graph = {"methods": [
        {"id": "liquidity", "template": "liquidity_features", "parameters": {
            "price_column": "Close", "volume_column": "Volume", "window": 5}},
        {"id": "evaluation", "template": "predictive_association", "inputs": {
            "panel": {"kind": "method_output", "producer": "liquidity", "output": "feature_panel"}}}],
        "signals": [{"name": "amihud", "formula": "rolling_amihud"}]}
    planner, _, _, third = _planner(graph, catalog=ScientificTemplateRegistry.expanded_catalog())
    frame, result = _compile(planner)
    run = build_default_executor().execute_plan(result.compilation.plan,
        ExecutionContext(frame, "fixture-v1", ["Close", "Volume"], "future", "Date", "Symbol"))
    assert run.status == "succeeded"
    assert "rolling_amihud" in run.outputs["liquidity_liquidity"]["data"].columns
    assert not third.calls


def test_unsupported_model_score_and_second_dataset_are_rejected_without_repair() -> None:
    graph = {"status": "unsupported", "unsupported_requirements": ["generic model scoring is unavailable"]}
    planner, _, _, third = _planner(graph)
    with pytest.raises(DecomposedPlanningError, match="unsupported") as exc:
        _compile(planner)
    assert exc.value.classification == "unsupported_capability" and not third.calls


def test_over_budget_graph_is_rejected_without_silent_truncation_or_llm3() -> None:
    graph = {"methods": [
        {"id": "first", "template": "predictive_association"},
        {"id": "second", "template": "permutation_inference"}],
        "signals": [{"name": "close_signal", "formula": "Close"}]}
    first = _ScriptedModel([_handoff()])
    second = _ScriptedModel([graph])
    third = _ScriptedModel([])
    planner = DecomposedScientificPlanner(first, second, third, max_methods=1)
    frame = _panel()
    with pytest.raises(DecomposedPlanningError, match="exceeds configured") as exc:
        planner.plan(objective="Evaluate the declared predictive hypothesis.",
            research_question="Evaluate the declared predictive hypothesis.", context="",
            dataset=frame, dataset_id="fixture-v1", feature_columns=["Close", "Volume"],
            target_column="future", timestamp_column="Date", entity_column="Symbol",
            registry=build_composable_registry(include_builtin=True))
    assert exc.value.classification == "invalid_representation"
    assert len(exc.value.planning_trace["stages"][1]["output"]["methods"]) == 2
    assert not third.calls

    frame = _panel(); fingerprint = "fp-current"
    other = ScientificGraphBinding(reference="@artifact:A1", structural_type="dataframe",
        semantic_role="daily_ic_series", dataset_id="different-dataset", dataset_fingerprint="fp-other",
        alignment_key="other", row_alignment="dataset", target_identity="future", prediction_horizon="1d")
    graph = {"methods": [{"id": "inference", "template": "ic_statistics_inference", "inputs": {
        "ic_observations": {"kind": "artifact", "artifact_alias": "A1"}}}]}
    planner, _, _, third = _planner(graph)
    with pytest.raises(DecomposedPlanningError, match="multi-dataset") as exc:
        planner.plan(objective="Assess the significance of the daily signal association.",
            research_question="Assess the significance of the daily signal association.", context="",
            dataset=frame, dataset_id="fixture-v1", feature_columns=["Close", "Volume"], target_column="future",
            timestamp_column="Date", entity_column="Symbol", registry=build_composable_registry(include_builtin=True),
            artifact_descriptions=[{"reference": "@artifact:A1", "logical_name": "Other source", "semantic_role": "daily_ic_series", "structural_type": "dataframe"}],
            artifact_bindings={"A1": {"binding": other, "status": "available", "resource_name": "artifact_a1"}},
            compile_kwargs={"dataset_fingerprint": fingerprint})
    assert exc.value.classification == "unsupported_capability" and not third.calls


def test_step_coverage_and_explicit_formula_parameter_constraints_are_enforced() -> None:
    handoff = _handoff(steps=["Use a five-day volume average.", "Evaluate the specified signal."],
        required_signal_formulas=["-return_3d * log(volume_ratio)"],
        required_parameters=[{"name": "window", "value": 5}])
    graph = {"methods": [{"id": "evaluate", "template": "predictive_association"}],
        "signals": [{"name": "candidate", "formula": "return_3d * log(volume_ratio)"}],
        "step_implementations": {"S1": ["method:evaluate"], "S2": ["signal:candidate"]}}
    planner, _, _, third = _planner(graph, handoff=handoff)
    with pytest.raises(DecomposedPlanningError, match="explicit scientific constraints") as exc:
        _compile(planner)
    assert exc.value.classification == "invalid_representation"
    assert not third.calls

    graph = {"methods": [{"id": "evaluate", "template": "predictive_association"}],
        "signals": [{"name": "candidate", "formula": "-return_3d * log(volume_ratio)"}],
        "step_implementations": {"S1": ["method:evaluate"]}}
    planner, _, _, third = _planner(graph, handoff=handoff)
    with pytest.raises(DecomposedPlanningError, match="must cover each step exactly"):
        _compile(planner)
    assert not third.calls


def test_legacy_node_purpose_is_accepted_but_removed_from_current_schema() -> None:
    node = LogicalMethodGraph.model_validate({"methods": [{"id": "eval", "template": "predictive_association",
        "purpose": "legacy descriptive field"}], "step_implementations": {"S1": ["method:eval"]}})
    assert node.methods[0].id == "eval"
    assert "purpose" not in LogicalMethodGraph.model_json_schema()["$defs"]["LogicalMethodNode"]["properties"]
