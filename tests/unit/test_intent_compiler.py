from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.intent_compiler import (
    CompilationStatus, CompilerContext, compile_research_intent,
    registry_compiler_readiness,
)
from quant_agent.research.operation_contracts import PortContract
from quant_agent.research.operation_contracts import RuntimeConnectionEvidence, RuntimePortEvidence
from quant_agent.research.operation_registry import OperationDefinition
from quant_agent.schemas.research_intent import ResearchPlanIntent


def _data(rows: int = 60) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=rows // 4).repeat(4)
    symbol = [f"S{i}" for _ in range(rows // 4) for i in range(4)]
    x = np.tile(np.array([-1.5, -0.5, 0.5, 1.5]), rows // 4)
    return pd.DataFrame({
        "Date": dates, "Symbol": symbol, "reversal": x,
        "target": 0.01 * x + np.tile([0.002, -0.001, 0.001, -0.002], rows // 4),
        "forward_return": 0.01 * x + np.tile([0.001, -0.001, 0.002, -0.002], rows // 4),
        "Close": 100.0 + np.arange(rows),
    })


def _context(frame: pd.DataFrame | None = None) -> CompilerContext:
    execution = ExecutionContext(
        dataset=frame if frame is not None else _data(), dataset_id="synthetic-v1",
        feature_columns=["reversal"], target_column="target",
        timestamp_column="Date", entity_column="Symbol",
    )
    return CompilerContext.from_execution_context(
        execution, plan_created_at=datetime(2026, 1, 1, tzinfo=UTC)
    )


def _parse(value: dict) -> ResearchPlanIntent:
    return ResearchPlanIntent.model_validate(value)


def _intent_signal_test() -> ResearchPlanIntent:
    return _parse({
        "research_question": "Does reversal predict returns beyond randomized signal alignment?",
        "operations": [
            {"alias": "signal", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "reversal"}},
             "feature_choices": ["reversal"]},
            {"alias": "null_test", "operation_id": "stats.permutation_test",
             "selection": "execute", "parameters": {"n_permutations": 100, "random_seed": 23},
             "sources": {"signal": {"mode": "selected", "source_kind": "operation_output",
                                      "operation_alias": "signal", "output_key": "signal"}}},
        ],
        "relationships": [{"operation_aliases": ["signal", "null_test"], "relationship": "tests_robustness_of"}],
        "requested_outputs": [{"operation_alias": "null_test", "output_key": "permutation_p_value",
                                "description": "within-date permutation p-value"}],
    })


def test_signal_significance_compiles_deterministically_and_executes_real_synthetic_data() -> None:
    registry = build_composable_registry()
    context = _context()
    intent = _intent_signal_test()
    first = compile_research_intent(intent, registry, context)
    second = compile_research_intent(intent, registry, context)
    assert first.status is CompilationStatus.COMPILABLE
    assert first.plan is not None and second.plan is not None
    assert first.plan.model_dump(mode="json") == second.plan.model_dump(mode="json")
    assert first.plan.steps[1].inputs["signal"] == {"$ref": f"{first.alias_to_step['signal']}.signal"}
    assert first.plan.steps[1].depends_on == [first.alias_to_step["signal"]]
    assert "dataset" not in first.plan.steps[0].inputs
    assert first.plan.steps[1].inputs["n_permutations"] == 100
    assert first.runtime_obligations

    executor = build_default_executor()
    run = executor.execute_plan(first.plan, ExecutionContext(
        dataset=context.dataset, dataset_id=context.dataset_id,
        feature_columns=list(context.feature_columns), target_column=context.target_column,
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
    ))
    output = run.outputs[first.alias_to_step["null_test"]]
    assert run.status == "succeeded"
    assert 0 <= output["permutation_p_value"] <= 1
    assert output["permutations"] == 100
    assert any("signal.evaluate.signal->stats.permutation_test.signal" == key
               for key in run.runtime_compatibility)


def test_ic_dataframe_to_series_inference_is_blocked_without_invented_extraction() -> None:
    intent = _parse({
        "research_question": "Can daily IC inference be supported by this result?",
        "operations": [
            {"alias": "ic", "operation_id": "stats.cross_sectional_ic",
             "sources": {"signal": {"mode": "selected", "source_kind": "dataset_feature", "field_name": "reversal"}}},
            {"alias": "inference", "operation_id": "p1.alpha.ic_inference", "parameters": {"bandwidth": 3},
             "sources": {"daily_ic": {"mode": "selected", "source_kind": "operation_output",
                                       "operation_alias": "ic", "output_key": "daily_metrics"}}},
        ],
    })
    result = compile_research_intent(intent, build_composable_registry(), _context())
    assert result.status is CompilationStatus.INVALID_DAG
    assert result.plan is None
    assert any(item.code == "INCOMPATIBLE_SOURCE" for item in result.missing_prerequisites)


def test_ambiguous_inferred_signal_source_surfaces_both_candidates() -> None:
    registry = build_composable_registry()
    producer_contract = PortContract("series", "predictive_signal")
    for name in ("custom.signal_a", "custom.signal_b"):
        registry.register(OperationDefinition(
            name, lambda context, inputs: {"value": pd.Series(dtype=float)},
            output_keys=frozenset({"value"}), output_types={"value": "series"},
            output_roles={"value": "predictive_signal"},
            output_contracts={"value": producer_contract},
        ))
    registry.register(OperationDefinition(
        "custom.test", lambda context, inputs: {"score": 0.0},
        required_inputs=frozenset({"signal"}), input_types={"signal": "series"},
        input_roles={"signal": "predictive_signal"},
        input_contracts={"signal": PortContract("series", "predictive_signal")},
        output_keys=frozenset({"score"}), output_types={"score": "scalar"},
    ))
    intent = _parse({"research_question": "Which signal should enter the inferential test?", "operations": [
        {"alias": "a", "operation_id": "custom.signal_a"},
        {"alias": "b", "operation_id": "custom.signal_b"},
        {"alias": "test", "operation_id": "custom.test", "sources": {"signal": {"mode": "infer"}}},
    ]})
    result = compile_research_intent(intent, registry, _context())
    assert result.status is CompilationStatus.NEEDS_CLARIFICATION
    assert set(result.ambiguities[0].candidate_sources) == {"a.value", "b.value"}
    assert result.plan is None


def test_single_potential_inferred_signal_is_not_claimed_compilable() -> None:
    result = compile_research_intent(
        _parse({"research_question": "Can one signal source be inferred safely?", "operations": [
            {"alias": "signal", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "reversal"}}},
            {"alias": "test", "operation_id": "stats.permutation_test",
             "sources": {"signal": {"mode": "infer"}}},
        ]}), build_composable_registry(), _context(),
    )
    assert result.status is CompilationStatus.INSUFFICIENT_EVIDENCE
    assert result.plan is None
    assert result.missing_prerequisites[0].code == "INSUFFICIENT_SOURCE_EVIDENCE"


def test_omitted_source_does_not_silently_authorize_inference() -> None:
    result = compile_research_intent(_parse({
        "research_question": "Can the selected signal be evaluated against the target?",
        "operations": [{
            "alias": "test", "operation_id": "stats.permutation_test",
            "parameters": {"n_permutations": 100},
        }],
    }), build_composable_registry(), _context())
    assert result.status is CompilationStatus.INSUFFICIENT_EVIDENCE
    assert any(item.code == "SOURCE_DECISION_REQUIRED" for item in result.missing_prerequisites)


def test_unsealed_caller_runtime_ids_cannot_confirm_an_edge() -> None:
    context = _context()
    forged = RuntimeConnectionEvidence(
        producer=RuntimePortEvidence(dataset_id=context.dataset_id,
                                     row_alignment_id="invented-row-id", date_index_id="invented-date-id"),
        consumer=RuntimePortEvidence(dataset_id=context.dataset_id,
                                     row_alignment_id="invented-row-id", date_index_id="invented-date-id"),
    )
    context = CompilerContext(
        dataset=context.dataset, dataset_id=context.dataset_id,
        feature_columns=context.feature_columns, target_column=context.target_column,
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
        verified_runtime_connections={"signal.signal->null_test.signal": forged},
        plan_created_at=context.plan_created_at,
    )
    result = compile_research_intent(_intent_signal_test(), build_composable_registry(), context)
    assert result.status is CompilationStatus.COMPILABLE
    assert result.compatibility_diagnostics[0]["status"] == "POTENTIAL"
    assert result.runtime_obligations


def test_explicit_producer_with_unidentified_potential_port_is_not_guessed() -> None:
    result = compile_research_intent(_parse({
        "research_question": "Can a signal producer port be identified from contracts alone?",
        "operations": [
            {"alias": "producer", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "reversal"}}},
            {"alias": "test", "operation_id": "stats.permutation_test",
             "sources": {"signal": {"mode": "selected", "source_kind": "operation_output",
                                      "operation_alias": "producer"}}},
        ],
    }), build_composable_registry(), _context())
    assert result.status is CompilationStatus.INSUFFICIENT_EVIDENCE
    assert result.plan is None
    assert result.missing_prerequisites[0].code == "INSUFFICIENT_OUTPUT_PORT_EVIDENCE"


@pytest.mark.parametrize("edges,expected", [
    ([("a", "b"), ("b", "a")], ["a", "b", "a"]),
    ([ ("a", "b"), ("b", "c"), ("c", "a")], ["a", "b", "c", "a"]),
])
def test_schema_rejects_two_and_three_operation_cycles_with_exact_path(edges, expected) -> None:
    aliases = sorted({alias for edge in edges for alias in edge})
    by_alias = {alias: {"alias": alias, "operation_id": "stats.correlation",
                        "sources": {"left": {"mode": "selected", "source_kind": "operation_output",
                                               "operation_alias": next(dst for src, dst in edges if src == alias),
                                               "output_key": "correlation"}}}
                for alias in aliases}
    with pytest.raises(ValidationError) as exc:
        _parse({"research_question": "Can cyclic selected methods be rejected?",
                "operations": list(by_alias.values())})
    assert " -> ".join(expected) in str(exc.value)


def test_compiler_rechecks_cycle_even_for_constructed_unvalidated_intent() -> None:
    from quant_agent.schemas.research_intent import IntentOperation, IntentSource

    a = IntentOperation(alias="a", operation_id="stats.correlation", sources={
        "left": IntentSource(mode="selected", source_kind="operation_output", operation_alias="b", output_key="correlation")})
    b = IntentOperation(alias="b", operation_id="stats.correlation", sources={
        "left": IntentSource(mode="selected", source_kind="operation_output", operation_alias="a", output_key="correlation")})
    intent = ResearchPlanIntent.model_construct(research_question="Can compiler independently detect cycles?", operations=[a, b])
    result = compile_research_intent(intent, build_composable_registry(), _context())
    assert result.status is CompilationStatus.INVALID_DAG
    assert result.errors[0].reason == "a -> b -> a"


def test_comparison_relationship_does_not_create_dependencies_and_repeated_ops_get_distinct_ids() -> None:
    registry = build_composable_registry()
    registry.register(OperationDefinition(
        "custom.identity", lambda context, inputs: {"value": inputs["value"]},
        required_inputs=frozenset({"value"}), output_keys=frozenset({"value"}),
        input_types={"value": "scalar"}, output_types={"value": "scalar"},
    ))
    intent = _parse({"research_question": "Compare two independent values using the same method.", "operations": [
        {"alias": "method_a", "operation_id": "custom.identity", "parameters": {"value": 1}},
        {"alias": "method_b", "operation_id": "custom.identity", "parameters": {"value": 2}},
    ], "relationships": [{"operation_aliases": ["method_a", "method_b"], "relationship": "compares"}],
       "alternatives": [
           {"alternative_id": "comparison", "description": "Explicitly execute both methods for comparison.",
            "selection": "compare_selected", "operation_aliases": ["method_a", "method_b"]},
           {"alternative_id": "rank_note", "description": "Consider a rank-based interpretation.",
            "operation_aliases": ["method_a"]},
       ]})
    result = compile_research_intent(intent, registry, _context())
    assert result.status is CompilationStatus.COMPILABLE
    assert result.alias_to_step["method_a"] != result.alias_to_step["method_b"]
    assert result.dependencies[result.alias_to_step["method_a"]] == []
    assert result.dependencies[result.alias_to_step["method_b"]] == []


def test_shared_producer_branches_form_dependencies_only_for_selected_sources() -> None:
    registry = build_composable_registry()
    value_contract = PortContract("scalar", "diagnostic_value")
    registry.register(OperationDefinition(
        "custom.shared_source", lambda context, inputs: {"value": 1},
        output_keys=frozenset({"value"}), output_types={"value": "scalar"},
        output_roles={"value": "diagnostic_value"},
        output_contracts={"value": value_contract},
    ))
    for name in ("custom.branch_a", "custom.branch_b"):
        registry.register(OperationDefinition(
            name, lambda context, inputs: {"result": inputs["value"]},
            required_inputs=frozenset({"value"}), input_types={"value": "scalar"},
            input_roles={"value": "diagnostic_value"},
            input_contracts={"value": value_contract},
            output_keys=frozenset({"result"}), output_types={"result": "scalar"},
        ))
    intent = _parse({"research_question": "Compare two branches from a shared deterministic source.", "operations": [
        {"alias": "shared", "operation_id": "custom.shared_source"},
        *[{"alias": alias, "operation_id": operation,
           "sources": {"value": {"mode": "selected", "source_kind": "operation_output",
                                  "operation_alias": "shared", "output_key": "value"}}}
          for alias, operation in (("left", "custom.branch_a"), ("right", "custom.branch_b"))],
    ], "relationships": [{"operation_aliases": ["left", "right"], "relationship": "compares"}]})
    result = compile_research_intent(intent, registry, _context())
    assert result.status is CompilationStatus.COMPILABLE
    assert result.dependencies[result.alias_to_step["left"]] == [result.alias_to_step["shared"]]
    assert result.dependencies[result.alias_to_step["right"]] == [result.alias_to_step["shared"]]


def test_stage3_default_selection_and_informational_alternatives_are_backward_compatible() -> None:
    registry = build_composable_registry()
    intent = _parse({"research_question": "Does a single selected analysis remain executable?", "operations": [
        {"alias": "split", "operation_id": "validation.temporal_split", "parameters": {"split_date": "2025-01-10"}},
        {"alias": "informational", "operation_id": "stats.permutation_test", "selection": "consideration"}],
        "alternatives": [{"alternative_id": "rank", "description": "Consider rank correlation", "selection": "informational"}]})
    assert intent.operations[0].selection == "execute"
    result = compile_research_intent(intent, registry, _context())
    assert result.status is CompilationStatus.COMPILABLE
    assert len(result.plan.steps) == 1
    assert result.plan.steps[0].operation == "validation.temporal_split"


def test_unresolved_method_selection_is_not_executed_but_explicit_comparison_is() -> None:
    registry = build_composable_registry()
    unresolved = _parse({"research_question": "Which inference method should be selected?", "operations": [
        {"alias": "permutation", "operation_id": "stats.permutation_test", "selection": "unresolved"}]})
    result = compile_research_intent(unresolved, registry, _context())
    assert result.status is CompilationStatus.NEEDS_CLARIFICATION and result.plan is None

    comparison = _parse({"research_question": "Compare two distinct inference methods on one signal.", "operations": [
        {"alias": "permutation", "operation_id": "stats.permutation_test", "selection": "execute",
         "sources": {"signal": {"mode": "selected", "source_kind": "dataset_feature", "field_name": "reversal"}}},
        {"alias": "hac", "operation_id": "p1.alpha.ic_inference", "selection": "execute",
         "parameters": {"bandwidth": 3},
         "sources": {"daily_ic": {"mode": "unresolved", "clarification": "Needs an IC Series."}}},
    ], "relationships": [{"operation_aliases": ["permutation", "hac"], "relationship": "compares"}],
       "alternatives": [{"alternative_id": "both", "description": "Run both selected methods", "selection": "compare_selected",
                         "operation_aliases": ["permutation", "hac"]}]})
    result = compile_research_intent(comparison, registry, _context())
    # Both scientific methods remain selected; the missing IC Series source blocks compilation.
    assert result.status is CompilationStatus.INSUFFICIENT_EVIDENCE
    assert set(item.operation_alias for item in result.missing_prerequisites) >= {"hac"}


def test_dynamic_output_keys_are_not_assumed_to_exist() -> None:
    registry = build_composable_registry()
    registry.register(OperationDefinition(
        "custom.dynamic_source", lambda context, inputs: {}, allow_dynamic_output_keys=True,
    ))
    registry.register(OperationDefinition(
        "custom.dynamic_consumer", lambda context, inputs: {},
        required_inputs=frozenset({"value"}), input_types={"value": "scalar"},
        output_keys=frozenset({"result"}), output_types={"result": "scalar"},
    ))
    intent = _parse({"research_question": "Can unknown dynamic output ports be selected?", "operations": [
        {"alias": "producer", "operation_id": "custom.dynamic_source"},
        {"alias": "consumer", "operation_id": "custom.dynamic_consumer",
         "sources": {"value": {"mode": "infer"}}},
    ]})
    result = compile_research_intent(intent, registry, _context())
    assert result.status is CompilationStatus.INSUFFICIENT_EVIDENCE
    assert result.plan is None
    assert result.missing_prerequisites[0].code == "DYNAMIC_OUTPUT_UNVERIFIED"


def test_temporal_ridge_compiles_with_runtime_obligations_and_executes() -> None:
    data = _data(80)
    # Add a deliberately chronological split: early development, later holdout.
    registry = build_composable_registry()
    context = _context(data)
    intent = _parse({"research_question": "Does reversal improve prediction in an unseen chronological holdout?", "operations": [
        {"alias": "outer", "operation_id": "p1.validation.oos_split", "parameters": {"split_date": "2025-01-12"},
         "sources": {"panel": {"mode": "selected", "source_kind": "dataset"}}},
        {"alias": "inner", "operation_id": "p1.validation.oos_split", "parameters": {"split_date": "2025-01-08"},
         "sources": {"panel": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "outer", "output_key": "result_1"}}},
        {"alias": "fit", "operation_id": "model.fit_ridge",
         "parameters": {"feature_columns": ["reversal"], "target_column": "target", "alphas": [0.1, 1.0]},
         "sources": {"train_df": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "inner", "output_key": "result_1"},
                     "validation_df": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "inner", "output_key": "result_2"}}},
        {"alias": "predict", "operation_id": "model.predict_ridge",
         "sources": {"model": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "fit", "output_key": "model"},
                     "panel": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "outer", "output_key": "result_2"}}},
    ], "requested_outputs": [{"operation_alias": "predict", "output_key": "data", "description": "outer holdout predictions"}]})
    result = compile_research_intent(intent, registry, context)
    assert result.status is CompilationStatus.COMPILABLE, [d.model_dump() for d in result.missing_prerequisites] + [d.model_dump() for d in result.ambiguities] + [d.model_dump() for d in result.errors]
    assert result.runtime_obligations
    run = build_default_executor().execute_plan(result.plan, ExecutionContext(
        dataset=data, dataset_id=context.dataset_id, feature_columns=list(context.feature_columns),
        target_column=context.target_column, timestamp_column=context.timestamp_column,
        entity_column=context.entity_column,
    ))
    pred = run.outputs[result.alias_to_step["predict"]]["data"]
    assert run.status == "succeeded"
    assert len(pred) > 0 and "prediction" in pred.columns


def test_portfolio_weights_to_turnover_compiles_and_executes() -> None:
    data = _data()
    registry = build_composable_registry()
    context = _context(data)
    intent = _parse({"research_question": "Does a long-short portfolio change weights through time?", "operations": [
        {"alias": "portfolio", "operation_id": "p1.portfolio.build_equal_weight_long_short",
         "parameters": {"signal_column": "reversal", "return_column": "forward_return",
                        "date_column": "Date", "group_column": "Symbol", "n_quantiles": 2},
         "sources": {"panel": {"mode": "selected", "source_kind": "dataset"}}},
        {"alias": "turnover", "operation_id": "p1.portfolio.calculate_turnover",
         "parameters": {"weight_column": "weight", "date_column": "Date", "group_column": "Symbol"},
         "sources": {"weights": {"mode": "selected", "source_kind": "operation_output",
                                   "operation_alias": "portfolio", "output_key": "result_1"}}},
    ], "requested_outputs": [{"operation_alias": "turnover", "output_key": "turnover", "description": "daily turnover"}]})
    result = compile_research_intent(intent, registry, context)
    assert result.status is CompilationStatus.COMPILABLE, [d.model_dump() for d in result.missing_prerequisites] + [d.model_dump() for d in result.ambiguities] + [d.model_dump() for d in result.errors]
    assert result.dependencies[result.alias_to_step["turnover"]] == [result.alias_to_step["portfolio"]]
    run = build_default_executor().execute_plan(result.plan, ExecutionContext(
        dataset=data, dataset_id=context.dataset_id, feature_columns=list(context.feature_columns),
        target_column=context.target_column, timestamp_column=context.timestamp_column,
        entity_column=context.entity_column,
    ))
    assert run.status == "succeeded"
    weights = run.step_results[result.alias_to_step["portfolio"]]
    assert weights["ok"] is True


def test_unrelated_temporal_partitions_fail_existing_plan_validator() -> None:
    registry = build_composable_registry()
    intent = _parse({"research_question": "Does a model fit across unrelated chronological partitions?", "operations": [
        {"alias": "split_a", "operation_id": "p1.validation.oos_split", "parameters": {"split_date": "2025-02-01"},
         "sources": {"panel": {"mode": "selected", "source_kind": "dataset"}}},
        {"alias": "split_b", "operation_id": "p1.validation.oos_split", "parameters": {"split_date": "2025-03-01"},
         "sources": {"panel": {"mode": "selected", "source_kind": "dataset"}}},
        {"alias": "fit", "operation_id": "model.fit_ridge", "parameters": {"feature_columns": ["reversal"], "target_column": "target"},
         "sources": {"train_df": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "split_a", "output_key": "result_1"},
                     "validation_df": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "split_b", "output_key": "result_2"}}},
    ]})
    result = compile_research_intent(intent, registry, _context())
    assert result.status is CompilationStatus.VALIDATION_FAILED
    assert result.plan is None
    assert "same split or consecutive nested chronological splits" in result.errors[0].reason


def test_registry_wide_readiness_inventory_covers_all_68_operations() -> None:
    rows = registry_compiler_readiness(build_composable_registry())
    assert len(rows) == 68
    assert len({row["operation_id"] for row in rows}) == 68
    categories = {row["category"] for row in rows}
    assert categories <= {"sufficient_declared_metadata", "runtime_verification_obligations",
                         "requires_contract_enrichment", "dynamic_or_ambiguous_outputs"}
    from collections import Counter
    assert Counter(row["category"] for row in rows) == {
        "requires_contract_enrichment": 6,
        "dynamic_or_ambiguous_outputs": 58,
        "runtime_verification_obligations": 4,
    }
    dynamic = next(row for row in rows if row["operation_id"] == "p1.alpha.cross_sectional_ic")
    assert "data" in dynamic["stable_output_keys"]
    assert "series" in dynamic["conditional_output_keys"]
    assert dynamic["dynamic_outputs"] is True
