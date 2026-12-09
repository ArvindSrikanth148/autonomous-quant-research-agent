from __future__ import annotations

import pandas as pd
import numpy as np
import pytest

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.research_design_compiler import ScientificGraphError, compile_research_design
from quant_agent.research.scientific_templates import ScientificTemplateRegistry
from quant_agent.research.scientific_templates import ScientificTemplate, TemplateExpansion
from quant_agent.schemas.scientific_artifacts import ScientificPortContract
from quant_agent.schemas.scientific_artifacts import ScientificArtifactMetadata
from quant_agent.schemas.execution import OperationStep
from quant_agent.schemas.research_design import ResearchDesign


def _panel() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=30)
    return pd.DataFrame([
        {"Date": day, "Symbol": f"S{i}", "Close": 100 + i + j * .3,
         "Volume": 1000 + i * 50 + j, "target": i * .001 + j * .0001,
         "regime": "calm" if j < 15 else "stress"}
        for j, day in enumerate(dates) for i in range(6)
    ])


def _design() -> ResearchDesign:
    return ResearchDesign(
        question="Does a short return and abnormal volume composite predict the outcome?",
        signal={"kind": "binary", "operator": "multiply", "children": [
            {"kind": "unary", "operator": "negate", "children": [
                {"kind": "feature", "feature": "return_3d"}]},
            {"kind": "unary", "operator": "log", "children": [
                {"kind": "feature", "feature": "volume_ratio"}]},
        ]},
        feature_transforms=[
            {"template": "returns", "parameters": {"price_column": "Close", "periods": [3]}},
            {"template": "volume", "parameters": {"volume_column": "Volume", "window": 20}},
        ],
        analyses=[
            {"template": "predictive_association"},
            {"template": "permutation_inference", "parameters": {"n_permutations": 100, "random_seed": 42}},
        ],
    )


def _compile(design: ResearchDesign):
    frame = _panel()
    context = ExecutionContext(frame, "synthetic-panel-v1", ["Close", "Volume"], "target", "Date", "Symbol")
    registry = build_composable_registry(include_builtin=True)
    compiled = compile_research_design(
        design, registry, dataset=frame, dataset_id=context.dataset_id,
        feature_columns=context.feature_columns, target_column=context.target_column,
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
    )
    return frame, context, compiled


def test_novel_composite_signal_lowers_and_executes_through_trusted_registry() -> None:
    _, context, compiled = _compile(_design())
    plan = compiled.plan.model_copy(update={
        "output_steps": ["feature_1_volume", "signal_dataset", *compiled.plan.output_steps]
    })
    result = build_default_executor().execute_plan(plan, context)
    assert result.status == "succeeded"
    assert {"p1.features.returns", "p1.features.volume", "signal.evaluate",
            "stats.cross_sectional_ic", "stats.permutation_test"}.issubset(compiled.required_operations)
    assert result.outputs["analysis_0_predictive_association"]["ic_observations"] > 0
    assert 0 <= result.outputs["analysis_1_permutation_inference"]["permutation_p_value"] <= 1
    assert result.runtime_lineage["signal_dataset"]["signal"]["transform_ancestry"]
    transformed = result.outputs["feature_1_volume"]["data"]
    expected_return = transformed.groupby("Symbol", sort=False)["Close"].pct_change(3)
    average_volume = transformed.groupby("Symbol", sort=False)["Volume"].transform(
        lambda values: values.rolling(20, min_periods=20).mean()
    )
    ratio = transformed["Volume"] / average_volume
    expected_signal = -expected_return * np.log(ratio.where(ratio > 0))
    np.testing.assert_allclose(
        result.outputs["signal_dataset"]["signal"].to_numpy(),
        expected_signal.to_numpy(), equal_nan=True,
    )


def test_generated_signal_cannot_reference_target_or_untrusted_operation_id() -> None:
    design = _design()
    design.signal = {"kind": "feature", "feature": "target"}
    with pytest.raises(ValueError, match="outcome or identity"):
        _compile(design)
    payload = _design().model_dump(mode="json")
    payload["feature_transforms"][0]["operation_id"] = "python.run"
    with pytest.raises(ValueError):
        ResearchDesign.model_validate(payload)


def test_unknown_templates_and_unknown_parameters_fail_closed() -> None:
    payload = _design().model_dump(mode="json")
    payload["analyses"][0]["template"] = "arbitrary_python"
    with pytest.raises(ValueError, match="Unsupported scientific template"):
        _compile(ResearchDesign.model_validate(payload))

    payload = _design().model_dump(mode="json")
    payload["feature_transforms"][0]["parameters"]["unexpected"] = True
    with pytest.raises(ValueError, match="Unsupported 'returns' parameters"):
        _compile(ResearchDesign.model_validate(payload))


def test_temporal_partition_can_feed_explicit_validation_signal_evaluation() -> None:
    design = ResearchDesign(
        question="Does the feature retain predictive association on later dates?",
        signal={"kind": "feature", "feature": "Close"},
        analyses=[
            {"template": "temporal_partition", "parameters": {"split_date": "2024-01-16"}},
            {"template": "predictive_association", "source": "validation_partition",
             "parameters": {"min_observations": 3}},
        ],
    )
    _, context, compiled = _compile(design)
    run = build_default_executor().execute_plan(compiled.plan, context)
    assert run.status == "succeeded"
    daily = run.outputs["analysis_1_predictive_association"]["daily_metrics"]
    assert daily["date"].min() >= pd.Timestamp("2024-01-16")
    assert daily["date"].max() <= pd.Timestamp("2024-01-30")


def test_conditional_template_resolves_exact_existing_group_column() -> None:
    design = ResearchDesign(
        question="Does the feature association differ across supplied regimes?",
        signal={"kind": "feature", "feature": "Close"},
        analyses=[{"template": "conditional_association",
                   "parameters": {"group_column": "regime", "min_observations": 3}}],
    )
    _, context, compiled = _compile(design)
    run = build_default_executor().execute_plan(compiled.plan, context)
    assert run.status == "succeeded"
    summary = run.outputs["analysis_0_conditional_association"]["summary"]
    assert set(summary["group"]) == {"calm", "stress"}


def test_partition_source_without_explicit_temporal_template_is_rejected() -> None:
    design = ResearchDesign(
        question="Does the feature relate to the future outcome?",
        signal={"kind": "feature", "feature": "Close"},
        analyses=[{"template": "predictive_association", "source": "validation_partition"}],
    )
    with pytest.raises(ValueError, match="require an explicit temporal_partition"):
        _compile(design)


def test_template_registry_filters_compatibility_and_reports_missing_operations() -> None:
    catalog = ScientificTemplateRegistry()
    registry = build_composable_registry(include_builtin=True)
    available = set(registry.names())
    selected = catalog.compatible(
        available_input_roles={"dataset_panel", "predictive_signal", "forward_return_target"},
        available_operation_ids=available,
    )
    assert {item.key for item in selected} >= {"predictive_association", "permutation_inference"}
    gaps = catalog.capability_gaps(available - {"stats.permutation_test"})
    assert gaps["permutation_inference"] == ["stats.permutation_test"]
    assert "compare_ic_evaluations" not in gaps


def test_generic_sequential_composition_binds_daily_ic_to_trusted_inference() -> None:
    design = ResearchDesign(question="Does daily IC remain distinguishable from zero?",
        signal={"kind": "feature", "feature": "Close"}, analyses=[
            {"label": "inference", "template": "ic_statistics_inference",
             "inputs": {"ic_observations": "evaluation.ic_observations"},
             "parameters": {"ic_column": "ic"}},
            {"label": "evaluation", "template": "predictive_association"},
        ])
    _, context, compiled = _compile(design)
    assert compiled.graph_order == ("evaluation", "inference")
    inference = next(step for step in compiled.plan.steps if step.operation == "p1.alpha.ic_statistics")
    assert inference.inputs["ic_df"] == {"$ref": "evaluation_predictive_association.daily_metrics"}
    run = build_default_executor().execute_plan(compiled.plan, context)
    assert run.status == "succeeded"
    assert run.outputs["inference_statistics"]["t_statistic"] is not None


def test_generic_parallel_branches_have_distinct_outputs_and_order() -> None:
    design = ResearchDesign(question="Do two minimum-count choices change predictive estimates?",
        signal={"kind": "feature", "feature": "Close"}, analyses=[
            {"label": "strict", "template": "predictive_association", "parameters": {"min_observations": 5}},
            {"label": "loose", "template": "predictive_association", "parameters": {"min_observations": 3}},
        ])
    _, context, compiled = _compile(design)
    assert compiled.graph_order == ("strict", "loose")
    run = build_default_executor().execute_plan(compiled.plan, context)
    assert run.status == "succeeded"
    assert set(run.outputs) == {
        "signal_dataset", "strict_predictive_association", "loose_predictive_association",
    }


def test_custom_template_registers_and_executes_without_compiler_branch() -> None:
    from types import MappingProxyType

    def expand(node, params, inputs, ctx):
        step_id = f"{node}_custom"
        step = OperationStep(step_id=step_id, operation="stats.cross_sectional_ic", inputs={
            "signal": inputs["signal"], "dataset": inputs["panel"],
            "target_column": ctx["target_column"], "timestamp_column": ctx["timestamp_column"],
            "min_observations": 3,
        }, description="Custom registered predictive template")
        return TemplateExpansion((step,), {"ic_observations": (step_id, "daily_metrics")})

    template = ScientificTemplate(
        key="custom_predictive", version=1, family="predictive_evaluation",
        description="Test template added outside the generic compiler.",
        operation_ids=("stats.cross_sectional_ic",), requires_signal=True,
        input_ports=MappingProxyType({
            "panel": ScientificPortContract(structural_type="dataframe", semantic_role="dataset_panel"),
            "signal": ScientificPortContract(structural_type="series", semantic_role="predictive_signal", row_alignment="exact"),
        }),
        output_ports=MappingProxyType({"ic_observations": ScientificPortContract(
            structural_type="dataframe", semantic_role="daily_ic_series")}),
        expander=expand,
    )
    catalog = ScientificTemplateRegistry().register(template)
    frame = _panel()
    context = ExecutionContext(frame, "synthetic-panel-v1", ["Close", "Volume"], "target", "Date", "Symbol")
    design = ResearchDesign(question="Evaluate this feature with a newly registered method template.",
        signal={"kind": "feature", "feature": "Close"}, analyses=[{"template": "custom_predictive"}])
    compiled = compile_research_design(design, build_composable_registry(include_builtin=True),
        dataset=frame, dataset_id=context.dataset_id, feature_columns=context.feature_columns,
        target_column=context.target_column, timestamp_column=context.timestamp_column,
        entity_column=context.entity_column, template_registry=catalog)
    result = build_default_executor().execute_plan(compiled.plan, context)
    assert result.status == "succeeded"
    assert compiled.selected_templates == ("custom_predictive",)


def test_invalid_graphs_report_missing_role_type_mismatch_cycle_and_ambiguous_label() -> None:
    base = {"question": "Evaluate typed scientific references before trusted execution.",
            "signal": {"kind": "feature", "feature": "Close"}}
    missing = ResearchDesign(**base, analyses=[
        {"label": "a", "template": "predictive_association"},
        {"label": "b", "template": "ic_statistics_inference",
         "inputs": {"ic_observations": "a.unknown_role"}},
    ])
    with pytest.raises(ScientificGraphError) as error:
        _compile(missing)
    assert error.value.code == "MISSING_OUTPUT_PORT"

    incompatible = ResearchDesign(**base, analyses=[
        {"label": "a", "template": "predictive_association"},
        {"label": "b", "template": "ic_statistics_inference",
         "inputs": {"ic_observations": "a.ic_summary"}},
    ])
    with pytest.raises(ScientificGraphError) as error:
        _compile(incompatible)
    assert error.value.code == "INCOMPATIBLE_ROLE"

    cyclic = ResearchDesign(**base, analyses=[
        {"label": "a", "template": "ic_statistics_inference",
         "inputs": {"ic_observations": "b.inference_result"}},
        {"label": "b", "template": "ic_statistics_inference",
         "inputs": {"ic_observations": "a.inference_result"}},
    ])
    with pytest.raises(ScientificGraphError) as error:
        _compile(cyclic)
    assert error.value.code == "CYCLIC_DEPENDENCY"

    duplicate = ResearchDesign(**base, analyses=[
        {"label": "same", "template": "predictive_association"},
        {"label": "same", "template": "permutation_inference"},
    ])
    with pytest.raises(ScientificGraphError) as error:
        _compile(duplicate)
    assert error.value.code == "AMBIGUOUS_REFERENCE"


def test_expanded_catalog_is_opt_in_and_portfolio_cost_risk_graph_executes() -> None:
    frame = _panel()
    context = ExecutionContext(frame, "synthetic-panel-v1", ["Close", "Volume"], "target", "Date", "Symbol")
    registry = build_composable_registry(include_builtin=True)
    baseline = ScientificTemplateRegistry()
    expanded = ScientificTemplateRegistry.expanded_catalog()
    assert len(baseline.all()) == 6
    assert len(expanded.all()) > 6
    assert {item.key for item in baseline.all()} == {item.key for item in ScientificTemplateRegistry().all()}
    design = ResearchDesign(question="Build an equal-weight portfolio and inspect cost and risk evidence.", analyses=[
        {"label": "portfolio", "template": "long_short_portfolio", "parameters": {
            "signal_column": "Close", "return_column": "target", "n_quantiles": 3}},
        {"label": "costs", "template": "transaction_cost_analysis", "parameters": {"cost_rate": 0.001},
         "inputs": {"gross_returns": "portfolio.gross_returns", "turnover": "portfolio.turnover"}},
        {"label": "risk", "template": "portfolio_risk_profile", "inputs": {"returns": "portfolio.gross_returns"}},
    ])
    compiled = compile_research_design(design, registry, dataset=frame, dataset_id=context.dataset_id,
        feature_columns=context.feature_columns, target_column=context.target_column,
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
        template_registry=expanded)
    run = build_default_executor().execute_plan(compiled.plan, context)
    assert run.status == "succeeded", run.error
    assert "portfolio_returns" in run.outputs["portfolio_portfolio"]
    assert "series" in run.outputs["costs_costs"]
    assert "series" in run.outputs["costs_net_returns"]
    assert "risk_sortino" in run.outputs
    gross = run.outputs["portfolio_portfolio"]["portfolio_returns"]
    turnover = run.outputs["portfolio_turnover"]["turnover"]
    costs = run.outputs["costs_costs"]["series"]
    pd.testing.assert_series_equal(costs.reset_index(drop=True), (turnover * 0.001).reset_index(drop=True), check_names=False)
    ScientificArtifactMetadata(structural_type="series", semantic_role="transaction_costs",
        producing_experiment_id=run.experiment_id, producing_operation="p1.costs.transaction_costs",
        output_role="costs", dataset_id=context.dataset_id)
    ScientificArtifactMetadata(structural_type="series", semantic_role="portfolio_turnover",
        producing_experiment_id=run.experiment_id, producing_operation="p1.portfolio.calculate_turnover",
        output_role="turnover", dataset_id=context.dataset_id)
    assert len(gross) == len(turnover)


def test_expanded_liquidity_template_executes_trusted_feature_operation() -> None:
    frame = _panel()
    context = ExecutionContext(frame, "synthetic-panel-v1", ["Close", "Volume"], "target", "Date", "Symbol")
    design = ResearchDesign(question="Generate trusted liquidity features from market data.", analyses=[
        {"template": "liquidity_features", "parameters": {"price_column": "Close", "volume_column": "Volume", "window": 5}}
    ])
    compiled = compile_research_design(design, build_composable_registry(include_builtin=True), dataset=frame,
        dataset_id=context.dataset_id, feature_columns=context.feature_columns, target_column=context.target_column,
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
        template_registry=ScientificTemplateRegistry.expanded_catalog())
    run = build_default_executor().execute_plan(compiled.plan, context)
    assert run.status == "succeeded", run.error
    result = run.outputs["analysis_0_liquidity"]["data"]
    assert "rolling_amihud" in result.columns


def test_expanded_ridge_template_preserves_chronological_test_and_predictions() -> None:
    frame = _panel()
    context = ExecutionContext(frame, "synthetic-panel-v1", ["Close", "Volume"], "target", "Date", "Symbol")
    design = ResearchDesign(question="Fit Ridge on earlier dates and predict the later held-out period.", analyses=[
        {"template": "ridge_oos_evaluation", "parameters": {
            "feature_columns": ["Close", "Volume"], "validation_start": "2024-01-10",
            "test_start": "2024-01-20", "alphas": [0.1, 1.0]}}
    ])
    compiled = compile_research_design(design, build_composable_registry(include_builtin=True), dataset=frame,
        dataset_id=context.dataset_id, feature_columns=context.feature_columns, target_column=context.target_column,
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
        template_registry=ScientificTemplateRegistry.expanded_catalog())
    run = build_default_executor().execute_plan(compiled.plan, context)
    assert run.status == "succeeded", run.error
    model = run.outputs["analysis_0_fit"]["model"]
    predictions = run.outputs["analysis_0_predict"]["data"]
    assert model["validation_end"] == "2024-01-19T00:00:00"
    assert predictions["Date"].min() == pd.Timestamp("2024-01-20")
    np.testing.assert_allclose(predictions["prediction"], model["intercept"] +
        ((predictions[["Close", "Volume"]].to_numpy() - np.asarray(model["means"])) /
         np.asarray(model["scales"])) @ np.asarray(model["coefficients"]))


def test_multiple_named_signals_compile_and_execute_paired_ic_comparison() -> None:
    design = ResearchDesign(question="Compare two daily IC evaluations with paired inference.",
        signal_definitions={
            "positive": {"kind": "feature", "feature": "Close"},
            "negative": {"kind": "unary", "operator": "negate", "children": [
                {"kind": "feature", "feature": "Close"}]},
        }, analyses=[
            {"label": "left", "template": "predictive_association",
             "inputs": {"signal": "@signal:positive"}},
            {"label": "right", "template": "predictive_association",
             "inputs": {"signal": "@signal:negative"}},
            {"label": "comparison", "template": "compare_ic_evaluations",
             "inputs": {"left": "left.ic_observations", "right": "right.ic_observations"},
             "parameters": {"max_lag": 2}},
        ])
    _, context, compiled = _compile(design)
    assert compiled.graph_order == ("left", "right", "comparison")
    assert sum(step.operation == "signal.evaluate" for step in compiled.plan.steps) == 2
    compare_step = next(step for step in compiled.plan.steps
                        if step.operation == "stats.paired_ic_comparison")
    assert compare_step.inputs["left"] == {"$ref": "left_predictive_association.daily_metrics"}
    assert compare_step.inputs["right"] == {"$ref": "right_predictive_association.daily_metrics"}
    run = build_default_executor().execute_plan(compiled.plan, context)
    assert run.status == "succeeded"
    result = run.outputs["comparison_paired_ic_comparison"]["comparison"]
    assert result["n_common_dates"] == 30
    assert result["mean_ic_difference"] > 0
    assert result["hac_standard_error"] >= 0
    left = run.outputs["left_predictive_association"]["daily_metrics"].set_index("date")["ic"]
    right = run.outputs["right_predictive_association"]["daily_metrics"].set_index("date")["ic"]
    paired = (left - right).dropna().to_numpy()
    delta = paired - paired.mean()
    n, lag = len(paired), 2
    long_run_variance = float(delta @ delta / n)
    for offset in range(1, lag + 1):
        long_run_variance += 2 * (1 - offset / (lag + 1)) * float(delta[offset:] @ delta[:-offset] / n)
    assert result["mean_ic_difference"] == pytest.approx(float(paired.mean()))
    assert result["hac_standard_error"] == pytest.approx(np.sqrt(max(0.0, long_run_variance) / n))
    assert result["inference_status"] == "degenerate_zero_variance"
    assert result["p_value_two_sided"] is None


def test_paired_comparison_rejects_disjoint_temporal_partition_intervals() -> None:
    design = ResearchDesign(
        question="Compare daily IC on common dates across the selected evaluations.",
        signal_definitions={"a": {"kind": "feature", "feature": "Close"},
                            "b": {"kind": "unary", "operator": "negate", "children":[{"kind":"feature","feature":"Close"}]}},
        analyses=[
            {"label":"split", "template":"temporal_partition", "parameters":{"split_date":"2024-01-16"}},
            {"label":"left", "template":"predictive_association", "source":"discovery_partition", "inputs":{"signal":"@signal:a"}},
            {"label":"right", "template":"predictive_association", "source":"validation_partition", "inputs":{"signal":"@signal:b"}},
            {"label":"paired", "template":"compare_ic_evaluations", "inputs":{"left":"left.ic_observations","right":"right.ic_observations"}},
        ],
    )
    with pytest.raises(ScientificGraphError, match="intervals are provably disjoint") as error:
        _compile(design)
    assert error.value.code == "SCIENTIFIC_RESOURCE_INCOMPATIBILITY"
    assert error.value.node == "paired"


def test_paired_comparison_accepts_two_signals_from_same_partition() -> None:
    design = ResearchDesign(
        question="Compare the daily IC of two signals over common discovery dates.",
        signal_definitions={"a": {"kind":"feature","feature":"Close"},
                            "b": {"kind":"unary","operator":"negate","children":[{"kind":"feature","feature":"Close"}]}},
        analyses=[
            {"label":"split","template":"temporal_partition","parameters":{"split_date":"2024-01-16"}},
            {"label":"left","template":"predictive_association","source":"discovery_partition","inputs":{"signal":"@signal:a"}},
            {"label":"right","template":"predictive_association","source":"discovery_partition","inputs":{"signal":"@signal:b"}},
            {"label":"paired","template":"compare_ic_evaluations","inputs":{"left":"left.ic_observations","right":"right.ic_observations"}},
        ],
    )
    _, _, compiled = _compile(design)
    assert any(step.operation == "stats.paired_ic_comparison" for step in compiled.plan.steps)


def test_paired_comparison_accepts_provably_overlapping_partition_intervals() -> None:
    design = ResearchDesign(
        question="Compare daily IC on common dates across overlapping partitions.",
        signal_definitions={"a":{"kind":"feature","feature":"Close"},
                            "b":{"kind":"unary","operator":"negate","children":[{"kind":"feature","feature":"Close"}]}},
        analyses=[
            {"label":"early_split","template":"temporal_partition","parameters":{"split_date":"2024-01-25"}},
            {"label":"late_split","template":"temporal_partition","parameters":{"split_date":"2024-01-10"}},
            {"label":"left","template":"predictive_association","source":"discovery_partition","inputs":{"panel":"early_split.discovery_partition","signal":"@signal:a"}},
            {"label":"right","template":"predictive_association","source":"validation_partition","inputs":{"panel":"late_split.validation_partition","signal":"@signal:b"}},
            {"label":"paired","template":"compare_ic_evaluations","inputs":{"left":"left.ic_observations","right":"right.ic_observations"}},
        ],
    )
    _, _, compiled = _compile(design)
    assert any(step.operation == "stats.paired_ic_comparison" for step in compiled.plan.steps)
