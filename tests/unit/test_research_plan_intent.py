from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.intent_validator import validate_research_intent
from quant_agent.research.operation_contracts import (
    LineageMode, OutputLineageRule,
)
from quant_agent.research.operation_registry import OperationDefinition
from quant_agent.research.runtime_lineage import propagate_output_lineage, root_lineage
from quant_agent.schemas.research_intent import ResearchPlanIntent


def _validate(payload: dict[str, Any]):
    return validate_research_intent(payload, build_composable_registry())


def test_single_operation_and_json_round_trip_are_additive_to_executable_plan() -> None:
    intent = ResearchPlanIntent.model_validate({
        "schema_version": "1.0",
        "research_question": "Does a reversal signal predict future returns?",
        "operations": [{
            "alias": "reversal", "operation_id": "signal.evaluate",
            "parameters": {"expression": {"kind": "feature", "feature": "reversal_5d"}},
            "feature_choices": ["reversal_5d"],
        }],
        "requested_outputs": [{"operation_alias": "reversal", "description": "row-aligned reversal signal"}],
    })
    assert _validate(intent.model_dump(mode="json")).valid
    assert ResearchPlanIntent.model_validate_json(intent.model_dump_json()) == intent
    assert "steps" not in intent.model_dump(mode="json")
    assert json.loads(intent.model_dump_json())["schema_version"] == "1.0"


def test_intent_validity_status_is_not_compilation_readiness_and_self_source_is_rejected() -> None:
    report = _validate({"research_question": "Can valid research intent defer source selection?", "operations": [
        {"alias": "test", "operation_id": "stats.permutation_test",
         "sources": {"signal": {"mode": "unresolved", "clarification": "Select a signal."}}}]})
    assert report.valid is True
    assert report.status == "INTENT_VALID"
    assert any(item["code"] == "UNRESOLVED_SOURCE" for item in report.diagnostics)
    with pytest.raises(ValidationError, match="cannot select its own output"):
        ResearchPlanIntent.model_validate({"research_question": "Can self-dependent intent be rejected?", "operations": [
            {"alias": "same", "operation_id": "stats.correlation",
             "sources": {"left": {"mode": "selected", "source_kind": "operation_output",
                                   "operation_alias": "same", "output_key": "correlation"}}}]})


def test_multi_operation_signal_significance_and_explicit_source_selection() -> None:
    report = _validate({
        "research_question": "Does reversal predict returns beyond randomized signal alignment?",
        "operations": [
            {"alias": "reversal", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "reversal_5d"}}},
            {"alias": "null_test", "operation_id": "stats.permutation_test",
             "parameters": {"n_permutations": 250, "random_seed": 7},
             "sources": {"signal": {"mode": "selected", "source_kind": "operation_output",
                                      "operation_alias": "reversal", "output_key": "signal",
                                      "rationale": "test this signal"}}},
        ],
        "relationships": [{"operation_aliases": ["reversal", "null_test"],
                            "relationship": "tests_robustness_of"}],
        "alternatives": [{"alternative_id": "rank_method", "description": "Compare rank-based IC inference",
                          "operation_aliases": ["null_test"]}],
        "requested_outputs": [{"operation_alias": "null_test", "output_key": "permutation_p_value",
                                "description": "empirical null p-value"}],
    })
    assert report.valid
    assert any(d["code"] == "DEPENDENCY_REQUIRING_COMPILATION" for d in report.diagnostics)


def test_representative_ic_portfolio_temporal_and_adaptive_intents() -> None:
    # Scientific choices stay explicit; absent root/input wiring is left for compilation.
    examples = [
        {"research_question": "How does daily Pearson IC vary through the sample?", "operations": [
            {"alias": "ic", "operation_id": "stats.cross_sectional_ic",
             "parameters": {"min_observations": 5},
             "sources": {"signal": {"mode": "unresolved", "clarification": "Choose which signal to evaluate."}}},
            {"alias": "ic_inference", "operation_id": "p1.alpha.ic_inference",
             "parameters": {"bandwidth": 3},
             "sources": {"daily_ic": {"mode": "unresolved", "clarification":
                                        "Cross-sectional IC emits a DataFrame; specify a supported daily Series source or extraction method."}}}],
            "alternatives": [{"alternative_id": "pearson", "description": "Linear Pearson IC"},
                             {"alternative_id": "rank", "description": "Monotonic Rank IC"}],
            "prior_evidence_ids": ["evidence-prior-1"],
            "relationships": [{"operation_aliases": ["ic", "ic_inference"],
                                "relationship": "jointly_interpreted"}]},
        {"research_question": "Does a long-short strategy retain returns after turnover costs?", "operations": [
            {"alias": "portfolio", "operation_id": "p1.portfolio.build_equal_weight_long_short"},
            {"alias": "turnover", "operation_id": "p1.portfolio.calculate_turnover",
             "sources": {"weights": {"mode": "selected", "source_kind": "operation_output",
                                       "operation_alias": "portfolio"}}}],
            "relationships": [{"operation_aliases": ["portfolio", "turnover"], "relationship": "follows_up_on"}]},
        {"research_question": "How does a Ridge signal perform under nested chronological validation and a frozen outer holdout?", "operations": [
            {"alias": "outer_split", "operation_id": "p1.validation.oos_split", "parameters": {"split_date": "2025-04-01"},
             "sources": {"panel": {"mode": "selected", "source_kind": "dataset"}}},
            {"alias": "inner_split", "operation_id": "p1.validation.oos_split", "parameters": {"split_date": "2025-03-01"},
             "sources": {"panel": {"mode": "selected", "source_kind": "operation_output",
                                     "operation_alias": "outer_split", "output_key": "result_1"}}},
            {"alias": "fit", "operation_id": "model.fit_ridge", "parameters": {"feature_columns": ["reversal_5d"], "target_column": "future_return_1d"},
             "sources": {"train_df": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "inner_split", "output_key": "result_1"},
                         "validation_df": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "inner_split", "output_key": "result_2"}}},
            {"alias": "predict", "operation_id": "model.predict_ridge",
             "sources": {"model": {"mode": "selected", "source_kind": "operation_output", "operation_alias": "fit", "output_key": "model"},
                         "panel": {"mode": "selected", "source_kind": "operation_output",
                                   "operation_alias": "outer_split", "output_key": "result_2"}}}],
            "relationships": [{"operation_aliases": ["outer_split", "inner_split", "fit", "predict"],
                                "relationship": "jointly_interpreted"}]},
        {"research_question": "Does prior positive IC persist under a different stability test?", "operations": [
            {"alias": "stability", "operation_id": "p1.falsification.subperiod_stability"}],
            "prior_evidence_ids": ["evidence-prior-1"],
            "requested_outputs": [{"description": "subperiod stability result"}]},
    ]
    for example in examples:
        report = _validate(example)
        assert report.valid, report.model_dump()


def test_two_uses_of_same_operation_have_aliases_and_can_express_ambiguity() -> None:
    report = _validate({
        "research_question": "Which of two distinct signals has a stronger return association?",
        "operations": [
            {"alias": "signal_a", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "reversal_5d"}}},
            {"alias": "signal_b", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "momentum_20d"}}},
            {"alias": "test", "operation_id": "stats.permutation_test",
             "sources": {"signal": {"mode": "unresolved", "clarification": "Select signal_a or signal_b."}}},
        ],
        "alternatives": [{"alternative_id": "choose_a", "description": "Test the reversal signal",
                          "operation_aliases": ["signal_a"]},
                         {"alternative_id": "choose_b", "description": "Test the momentum signal",
                          "operation_aliases": ["signal_b"]}],
    })
    assert report.valid
    unresolved = next(d for d in report.diagnostics if d["code"] == "UNRESOLVED_SOURCE")
    assert unresolved["input_name"] == "signal"


def test_invalid_operations_parameters_aliases_and_duplicate_aliases_are_diagnosed() -> None:
    unknown = _validate({"research_question": "Can an unknown analysis be registered?", "operations": [
        {"alias": "x", "operation_id": "custom.missing"}]})
    assert not unknown.valid and unknown.diagnostics[0]["code"] == "UNKNOWN_OPERATION"
    bad_parameter = _validate({"research_question": "Can a declared operation reject invalid inputs?", "operations": [
        {"alias": "signal", "operation_id": "signal.evaluate", "parameters": {"typo": 1}}]})
    assert any(d["code"] == "INVALID_PARAMETER" for d in bad_parameter.diagnostics)
    bad_schema = _validate({"research_question": "Can an invalid alias be rejected?", "operations": [
        {"alias": "not valid", "operation_id": "stats.correlation"}]})
    assert not bad_schema.valid and bad_schema.diagnostics[0]["code"] == "INVALID_SCIENTIFIC_INTENT"
    with pytest.raises(ValidationError, match="aliases must be unique"):
        ResearchPlanIntent.model_validate({"research_question": "Can aliases distinguish repeated uses?", "operations": [
            {"alias": "same", "operation_id": "stats.correlation"},
            {"alias": "same", "operation_id": "stats.correlation"}]})


def test_input_model_invalid_parameter_unknown_output_and_version_are_reported() -> None:
    invalid_model_value = _validate({"research_question": "Can malformed signal structures be rejected?", "operations": [
        {"alias": "signal", "operation_id": "signal.evaluate", "parameters": {"expression": {"kind": "feature"}}}]})
    assert any(d["code"] == "INVALID_PARAMETER" for d in invalid_model_value.diagnostics)
    unknown_output = _validate({"research_question": "Can an unknown result port be rejected?", "operations": [
        {"alias": "signal", "operation_id": "signal.evaluate"}], "requested_outputs": [
            {"operation_alias": "signal", "output_key": "not_a_port", "description": "bad output"}]})
    assert any(d["code"] == "UNKNOWN_OUTPUT" for d in unknown_output.diagnostics)
    unknown_source_output = _validate({"research_question": "Can a source output port be checked?", "operations": [
        {"alias": "producer", "operation_id": "signal.evaluate"},
        {"alias": "consumer", "operation_id": "stats.permutation_test",
         "sources": {"signal": {"mode": "selected", "source_kind": "operation_output",
                                  "operation_alias": "producer", "output_key": "missing"}}}]})
    assert any(d["code"] == "UNKNOWN_OUTPUT" for d in unknown_source_output.diagnostics)
    bad_version = _validate({"schema_version": "99.0", "research_question": "Can unsupported versions be rejected?", "operations": [
        {"alias": "x", "operation_id": "stats.correlation"}]})
    assert not bad_version.valid and bad_version.diagnostics[0]["code"] == "INVALID_SCIENTIFIC_INTENT"


def test_custom_operation_metadata_is_supported_without_intent_schema_changes() -> None:
    registry = build_composable_registry()
    registry.register(OperationDefinition(
        "custom.research_metric", lambda context, inputs: {},
        required_inputs=frozenset({"feature"}), optional_inputs=frozenset({"window"}),
        output_keys=frozenset({"score"}),
    ))
    report = validate_research_intent({
        "research_question": "Does the custom registered metric add predictive information?",
        "operations": [{"alias": "custom_metric", "operation_id": "custom.research_metric",
                        "parameters": {"window": 12},
                        "sources": {"feature": {"mode": "selected", "source_kind": "dataset_feature",
                                                  "field_name": "close_return"}}}],
        "requested_outputs": [{"operation_alias": "custom_metric", "output_key": "score",
                                "description": "custom predictive score"}],
    }, registry)
    assert report.valid
    assert not report.diagnostics


def test_missing_sources_are_warnings_and_inferred_sources_request_compilation() -> None:
    report = _validate({"research_question": "Can a signal source be selected for inference?", "operations": [
        {"alias": "test", "operation_id": "stats.permutation_test"}]})
    assert report.valid
    assert any(d["code"] == "UNRESOLVED_SOURCE" for d in report.diagnostics)
    inferred = _validate({"research_question": "Can the compiler infer a compatible signal?", "operations": [
        {"alias": "test", "operation_id": "stats.permutation_test",
         "sources": {"signal": {"mode": "infer"}}}]})
    assert inferred.valid
    assert any(d["code"] == "DEPENDENCY_REQUIRING_COMPILATION" for d in inferred.diagnostics)


def test_literal_dataframe_partition_fallback_remains_single_and_functional() -> None:
    import pandas as pd

    literal = pd.DataFrame({"TradeDate": pd.date_range("2025-01-01", periods=3), "value": [1, 2, 3]})
    context = pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=1), "value": [0]})
    root = root_lineage(context, dataset_id="context", dataset_fingerprint="abc",
                        timestamp_column="Date", entity_column=None)
    output = literal.iloc[:2].copy()
    lineage = propagate_output_lineage(
        rule=OutputLineageRule(LineageMode.PARTITION, input_name="panel", partition_role="train"),
        output=output, resolved_inputs={"panel": literal}, input_lineage={}, context_lineage=root,
        operation="custom.split", date_column="TradeDate",
    )
    assert lineage.row_alignment_id is not None
    assert lineage.date_index_id is not None
    assert lineage.start_date.isoformat().startswith("2025-01-01")
    assert lineage.end_date.isoformat().startswith("2025-01-02")
    assert lineage.dataset_id is None
