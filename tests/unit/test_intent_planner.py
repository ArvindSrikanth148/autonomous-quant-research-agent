from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.experiment_executor import ExecutionContext
from quant_agent.research.intent_planner import (
    IntentPlanningError, ToolAssistedIntentPlanner, _remove_redundant_linked_feature_choices,
    _system_prompt,
)
from quant_agent.research.intent_planner import OperationIdRepair, OperationIdRepairBatch
from quant_agent.schemas.llm_research_intent import LLMResearchIntent
from quant_agent.schemas.research_intent import ResearchPlanIntent


class FakeStructured:
    def __init__(self, result):
        self.result = result

    def invoke(self, messages):
        return self.result.pop(0) if isinstance(self.result, list) else self.result


class FakeModel:
    model = "fake-local"

    def __init__(self, responses, structured):
        self.responses = list(responses)
        self.structured = structured
        self.tools = None
        self.invocations = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.invocations.append(messages)
        return self.responses.pop(0)

    def with_structured_output(self, schema, **kwargs):
        assert schema in {
            LLMResearchIntent,
            OperationIdRepair,
            OperationIdRepairBatch,
            __import__("quant_agent.research.intent_planner", fromlist=["SourceClarification"]).SourceClarification,
        }
        assert kwargs["method"] == "json_schema"
        assert kwargs["include_raw"] is True
        return FakeStructured(self.structured)


def _execution_context():
    data = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=4),
                         "Symbol": ["A", "B", "A", "B"], "x": [1., 2., 3., 4.],
                         "y": [2., 4., 6., 8.]})
    return ExecutionContext(dataset=data, dataset_id="planner-test", feature_columns=["x"],
                            target_column="y", timestamp_column="Date", entity_column="Symbol")


def _llm_intent(operation_id="signal.evaluate"):
    return LLMResearchIntent.model_validate({
        "research_question": "Does the available feature predict the declared target?",
        "operations": [{"alias": "signal", "operation_id": operation_id,
                        "parameters": {"expression": {"kind": "feature", "feature": "x"}},
                        "feature_choices": ["x"]}],
        "requested_outputs": [{"operation_alias": "signal", "output_key": "signal",
                               "description": "row-aligned predictive signal"}],
    })


def test_tool_loop_can_search_inspect_dataset_then_return_intent_without_execution():
    registry = build_composable_registry()
    called = []
    original = registry.get("signal.evaluate")
    registry._definitions["signal.evaluate"] = original.__class__(
        **{**original.__dict__, "handler": lambda *args: called.append(args)}
    )
    model = FakeModel([
        AIMessage(content="", tool_calls=[{"name": "search_capabilities", "args": {"query": "predictive signal", "limit": 3}, "id": "s1", "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "inspect_dataset", "args": {"detail_level": "columns"}, "id": "d1", "type": "tool_call"}]),
        AIMessage(content="Ready to propose an intent."),
    ], {"raw": {}, "parsed": _llm_intent(), "parsing_error": None})
    result = ToolAssistedIntentPlanner(model).plan(
        objective="Does a feature predict a target?", context="synthetic task",
        registry=registry, execution_context=_execution_context(),
    )
    assert result.intent.operations[0].operation_id == "signal.evaluate"
    assert [item["name"] for item in result.trace["tool_calls"]] == ["search_capabilities", "inspect_dataset"]
    assert result.trace["tool_response_bytes"] > 0
    assert result.trace["model"] == "fake-local"
    assert called == []
    assert len(model.tools) == 4
    assert {item["function"]["name"] for item in model.tools} == {
        "search_capabilities", "get_operation_details", "inspect_dataset",
        "verify_research_operations",
    }
    initial_payload = model.invocations[0][1].content
    assert "initial_operation_candidates" in initial_payload
    assert "signal.evaluate" in initial_payload
    assert result.trace["initial_candidate_payload_bytes"] < 4_000
    assert result.trace["tool_schema_bytes"] > 0
    assert result.compilation is not None
    assert result.compilation.plan is not None
    assert result.trace["automatic_verifications"][-1]["status"] in {
        "VALID", "INSUFFICIENT_EVIDENCE",
    }


def test_model_can_call_read_only_operation_verification_tool():
    registry = build_composable_registry()
    called = []
    original = registry.get("signal.evaluate")
    registry._definitions["signal.evaluate"] = original.__class__(
        **{**original.__dict__, "handler": lambda *args: called.append(args)}
    )
    proposal = {"operations": [{
        "alias": "signal", "operation_id": "signal.evaluate",
        "parameters": {"expression": {"kind": "feature", "feature": "x"}},
    }]}
    model = FakeModel([
        AIMessage(content="", tool_calls=[{
            "name": "verify_research_operations", "args": proposal,
            "id": "verify-1", "type": "tool_call",
        }]),
        AIMessage(content="Verification received."),
    ], {"raw": {}, "parsed": _llm_intent(), "parsing_error": None})
    result = ToolAssistedIntentPlanner(model).plan(
        objective="Does a feature predict a target?", context="synthetic",
        registry=registry, execution_context=_execution_context(),
    )
    tool_result = json.loads(result.trace["tool_calls"][0]["response"])
    assert tool_result["status"] in {"VALID", "INSUFFICIENT_EVIDENCE"}
    assert called == []


def test_system_prompt_explains_verification_and_runtime_boundary():
    prompt = _system_prompt(build_composable_registry())
    assert "verify_research_operations" in prompt
    assert "automatically" in prompt
    assert "trusted executor must still confirm" in prompt


def test_tool_budget_exhaustion_is_structured_and_does_not_invent_intent():
    model = FakeModel([
        AIMessage(content="", tool_calls=[{"name": "search_capabilities", "args": {"query": "IC"}, "id": "s1", "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "search_capabilities", "args": {"query": "permutation"}, "id": "s2", "type": "tool_call"}]),
    ], {"raw": {}, "parsed": _llm_intent(), "parsing_error": None})
    with pytest.raises(IntentPlanningError, match="tool-call budget") as error:
        ToolAssistedIntentPlanner(model, max_tool_calls=1).plan(
            objective="Investigate a predictive relationship", context="",
            registry=build_composable_registry(), execution_context=_execution_context(),
        )
    assert error.value.planning_trace["tool_calls"][0]["name"] == "search_capabilities"


def test_malformed_structured_output_fails_with_trace():
    model = FakeModel([AIMessage(content="done")], {"raw": {}, "parsed": None,
                                                   "parsing_error": ValueError("schema mismatch")})
    with pytest.raises(IntentPlanningError, match="valid ResearchPlanIntent") as error:
        ToolAssistedIntentPlanner(model, max_structured_repairs=0).plan(
            objective="Investigate a predictive relationship", context="",
            registry=build_composable_registry(), execution_context=_execution_context(),
        )
    assert error.value.planning_trace["orchestration"] == (
        "deterministic_initial_search_then_tool_discovery_then_structured_intent"
    )


def test_source_clarification_is_a_candidate_bounded_patch():
    intent = ResearchPlanIntent.model_validate({
        "research_question": "Which of the registered signals is suitable for inference?",
        "operations": [
            {"alias": "reversal", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "x"}},
             "feature_choices": ["x"]},
            {"alias": "test", "operation_id": "stats.permutation_test",
             "sources": {"signal": {"mode": "infer"}}},
        ],
    })
    model = FakeModel([], {"raw": {}, "parsed": {"selected_candidate": "reversal.signal"},
                         "parsing_error": None})
    planner = ToolAssistedIntentPlanner(model)
    patched = planner.clarify_source(
        intent=intent,
        diagnostic={"operation_alias": "test", "port": "signal", "code": "AMBIGUOUS_SOURCE"},
        candidates=["reversal.signal", "momentum.signal"], trace={},
    )
    assert patched.operations[1].sources["signal"].source_kind == "operation_output"
    assert patched.operations[1].sources["signal"].operation_alias == "reversal"
    model.structured = {"raw": {}, "parsed": {"selected_candidate": "invented.signal"},
                        "parsing_error": None}
    with pytest.raises(IntentPlanningError, match="outside the compiler candidate"):
        planner.clarify_source(
            intent=intent,
            diagnostic={"operation_alias": "test", "port": "signal", "code": "AMBIGUOUS_SOURCE"},
            candidates=["reversal.signal", "momentum.signal"], trace={},
        )


def test_tagged_tool_json_is_normalized_and_registry_errors_are_repaired():
    tagged = AIMessage(content=(
        "<research_plan_intent>{\"tool_calls\":[{\"name\":\"search_capabilities\","
        "\"arguments\":{\"query\":\"predictive signal\",\"limit\":3}}]}</research_plan_intent>"
    ))
    model = FakeModel(
        [tagged, AIMessage(content="Discovery complete.")],
        [
            {"raw": AIMessage(content="invalid operation"), "parsed": _llm_intent("invented.association_test"), "parsing_error": None},
            {"raw": AIMessage(content="valid intent"), "parsed": {"patches": [{"operation_alias": "signal", "operation_id": "signal.evaluate", "decline": False}]}, "parsing_error": None},
        ],
    )
    result = ToolAssistedIntentPlanner(model).plan(
        objective="Does a feature predict a target?", context="synthetic",
        registry=build_composable_registry(), execution_context=_execution_context(),
    )
    assert result.intent.operations[0].operation_id == "signal.evaluate"
    assert result.trace["tool_call_transport"] == "tagged_json_content"
    assert result.trace["tool_calls"][0]["name"] == "search_capabilities"
    assert any("UNKNOWN_OPERATION" in str(item) for item in result.trace["structured_attempts"])
    assert result.trace["operation_id_repair_attempts"][0]["selected_operation_id"] == "signal.evaluate"
    assert result.trace["operation_id_repair_count"] == 1
    assert result.trace["structured_repairs"] == 0


def test_initial_retrieval_precedes_first_call_and_later_search_is_not_shortlist_limited(monkeypatch):
    import quant_agent.research.intent_planner as planner_module

    events = []
    original_search = planner_module.search_capabilities

    def record_search(*args, **kwargs):
        events.append(("search", kwargs.get("query")))
        return original_search(*args, **kwargs)

    monkeypatch.setattr(planner_module, "search_capabilities", record_search)
    model = FakeModel([
        AIMessage(content="", tool_calls=[{"name": "search_capabilities",
            "args": {"query": "regime subperiod robustness", "limit": 6},
            "id": "outside", "type": "tool_call"}]),
        AIMessage(content="Ready."),
    ], {"raw": {}, "parsed": _llm_intent(), "parsing_error": None})
    original_invoke = model.invoke

    def record_invoke(messages):
        events.append(("model", None))
        return original_invoke(messages)

    model.invoke = record_invoke
    result = ToolAssistedIntentPlanner(model).plan(
        objective="Does a feature predict a target?", context="synthetic",
        registry=build_composable_registry(), execution_context=_execution_context(),
    )
    initial_ids = {item["id"] for item in result.trace["initial_candidates"]}
    later_result = json.loads(result.trace["tool_calls"][0]["response"])
    assert [event[0] for event in events[:5]] == ["search", "search", "search", "search", "model"]
    assert "p1.falsification.regime_robustness" not in initial_ids
    assert "p1.falsification.regime_robustness" in {
        item["id"] for item in later_result["operations"]
    }
    assert result.trace["registry_operation_count"] == 68
    assert result.trace["initial_candidate_payload_bytes"] < 4_000
    assert len(result.trace["initial_retrieval_queries"]) == 4
    assert {"signal.evaluate", "stats.cross_sectional_ic", "stats.permutation_test"}.issubset(initial_ids)


def test_invalid_operation_patch_outside_candidates_fails_without_execution():
    registry = build_composable_registry()
    invoked = []
    original = registry.get("signal.evaluate")
    registry._definitions["signal.evaluate"] = original.__class__(
        **{**original.__dict__, "handler": lambda *args: invoked.append(args)}
    )
    model = FakeModel([AIMessage(content="done")], [
        {"raw": {}, "parsed": _llm_intent("invented.association_test"), "parsing_error": None},
        {"raw": {}, "parsed": {"patches": [{"operation_alias": "signal",
            "operation_id": "invented.association_test", "decline": False}]}, "parsing_error": None},
    ])
    with pytest.raises(IntentPlanningError, match="outside the registered candidate set"):
        ToolAssistedIntentPlanner(model).plan(
            objective="Does a feature predict a target?", context="",
            registry=registry, execution_context=_execution_context(),
        )
    assert invoked == []


def test_validation_repair_guidance_lists_only_registered_ports_and_supplied_evidence():
    from quant_agent.research.intent_planner import _validation_repair_guidance

    registry = build_composable_registry()
    intent = ResearchPlanIntent.model_validate({
        "research_question": "Does a signal predict a future target?",
        "operations": [{"alias": "ic", "operation_id": "stats.cross_sectional_ic"}],
    })
    guidance = _validation_repair_guidance([
        {"code": "UNKNOWN_OUTPUT", "operation_alias": "ic", "output_key": "ic"},
        {"code": "INVALID_PARAMETER", "operation_alias": "ic", "input_name": "bogus"},
        {"code": "UNKNOWN_PRIOR_EVIDENCE", "message": "unavailable evidence IDs"},
    ], intent, registry, [])
    assert guidance["operation_contracts"]["ic"]["declared_output_ports"] == [
        "daily_metrics", "mean_ic", "mean_rank_ic"
    ]
    assert guidance["allowed_prior_evidence_ids"] == []
    assert guidance["operation_contracts"]["ic"]["required_inputs"] == ["signal"]


def test_redundant_downstream_feature_choice_is_removed_only_when_source_expression_encodes_it():
    intent = ResearchPlanIntent.model_validate({
        "research_question": "Does reversal predict the declared target?",
        "operations": [
            {"alias": "signal", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "reversal_signal"}}},
            {"alias": "ic", "operation_id": "stats.cross_sectional_ic",
             "sources": {"signal": {"mode": "selected", "source_kind": "operation_output",
                                      "operation_alias": "signal", "output_key": "signal"}},
             "feature_choices": ["reversal_signal", "target"]},
        ],
    })
    normalized, removed = _remove_redundant_linked_feature_choices(intent, target_column="target")
    assert normalized.operations[0].parameters["expression"]["feature"] == "reversal_signal"
    assert normalized.operations[1].feature_choices == []
    assert removed == {"ic": ["reversal_signal", "target"]}


def test_planner_returns_structured_unsupported_outcome_instead_of_inventing_operation():
    unsupported = LLMResearchIntent.model_validate({
        "planning_status": "unsupported",
        "unsupported_reason": "No registered operation can estimate the requested quantity.",
        "research_question": "Estimate a quantity not represented by registered operations.",
        "operations": [],
    })
    model = FakeModel([AIMessage(content="No suitable capability.")], {
        "raw": {}, "parsed": unsupported, "parsing_error": None,
    })
    with pytest.raises(IntentPlanningError, match="research request is unsupported") as error:
        ToolAssistedIntentPlanner(model).plan(
            objective="Estimate a quantity outside the registry", context="",
            registry=build_composable_registry(), execution_context=_execution_context(),
        )
    assert error.value.planning_trace["unsupported_reason"].startswith("No registered")
    assert error.value.outcome.status == "UNSUPPORTED"
    assert error.value.outcome.diagnostics


def test_repeated_invalid_source_representation_fails_without_execution():
    registry = build_composable_registry()
    calls = []
    original = registry.get("signal.evaluate")
    registry._definitions["signal.evaluate"] = original.__class__(
        **{**original.__dict__, "handler": lambda *args: calls.append(args)}
    )
    raw = AIMessage(content=(
        '{"research_question":"Does a feature predict a target outcome?",'
        '"operations":[{"alias":"signal","operation_id":"signal.evaluate",'
        '"parameters":{"expression":{"kind":"feature","feature":"x"}},'
        '"sources":{"dataset":{"mode":"infer","source_kind":"dataset"}}}]}'
    ))
    model = FakeModel([AIMessage(content="Ready.")], [
        {"raw": raw, "parsed": None, "parsing_error": ValueError("invalid source declaration")},
        {"raw": raw, "parsed": None, "parsing_error": ValueError("invalid source declaration")},
    ])
    with pytest.raises(IntentPlanningError, match="valid ResearchPlanIntent") as error:
        ToolAssistedIntentPlanner(model, max_structured_repairs=1).plan(
            objective="Does a feature predict a target?", context="",
            registry=registry, execution_context=_execution_context(),
        )
    assert error.value.planning_trace["structured_repairs"] == 1
    assert calls == []
