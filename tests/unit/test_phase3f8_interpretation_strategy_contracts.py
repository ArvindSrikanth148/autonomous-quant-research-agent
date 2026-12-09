from __future__ import annotations

import pytest

from quant_agent.research.adaptive_research_graph import (
    LLM2AScientificInterpretation,
    LLM2BResearchStrategyDecision,
    _schema_reference_enums,
)
from quant_agent.research.model_provider import _strict_groq_schema


def test_llm2a_provider_contract_is_scientific_only_and_reference_based() -> None:
    schema = LLM2AScientificInterpretation.model_json_schema()
    _schema_reference_enums(schema, {"evidence_refs"}, ["E1", "E2"])
    _schema_reference_enums(schema, {"metric_refs"}, ["E1.mean_ic", "E2.t_statistic"])
    wire = _strict_groq_schema(schema)

    assert "decision" not in wire["properties"]
    assert "next_question" not in wire["properties"]
    assert set(wire["required"]) == {
        "hypothesis_assessments", "findings", "uncertainties", "limitations"
    }
    finding = wire["$defs"]["LLM2AFinding"]["properties"]
    assert "metric_refs" in finding and "metrics" not in finding
    assert finding["metric_refs"]["items"]["enum"] == ["E1.mean_ic", "E2.t_statistic"]
    assert finding["evidence_refs"]["items"]["enum"] == ["E1", "E2"]
    assert wire["additionalProperties"] is False


def test_llm2b_provider_contract_is_strategy_only_and_enum_constrained() -> None:
    schema = LLM2BResearchStrategyDecision.model_json_schema()
    _schema_reference_enums(schema, {"motivating_uncertainty_refs"}, ["U1"])
    _schema_reference_enums(schema, {"motivating_evidence_refs"}, ["E1"])
    _schema_reference_enums(schema, {"relevant_limitation_refs"}, ["L1"])
    _schema_reference_enums(schema, {"relevant_capability_refs"}, ["C1", "C2"])
    _schema_reference_enums(schema, {"required_available_resource_refs"}, ["R1", "R2"])
    wire = _strict_groq_schema(schema)

    assert wire["properties"]["decision"]["enum"] == ["continue", "stop"]
    assert wire["properties"]["motivating_uncertainty_refs"]["items"]["enum"] == ["U1"]
    assert wire["properties"]["relevant_limitation_refs"]["items"]["enum"] == ["L1"]
    assert wire["properties"]["required_available_resource_refs"]["items"]["enum"] == ["R1", "R2"]
    assert "signal_expression" not in wire["properties"]
    assert "template_parameters" not in wire["properties"]
    assert wire["additionalProperties"] is False


def test_llm2b_requires_feasible_continue_but_allows_unforced_stop() -> None:
    with pytest.raises(ValueError, match="available capability and resource"):
        LLM2BResearchStrategyDecision.model_validate({
            "decision": "continue",
            "next_question": "Can this relationship vary across groups?",
            "motivating_uncertainty_refs": ["U1"],
            "motivating_evidence_refs": ["E1"],
            "relevant_capability_refs": [],
            "required_available_resource_refs": [],
            "expected_information": "A conditional comparison summary.",
            "decision_rationale": "This answer would resolve an open scientific question.",
        })

    stop = LLM2BResearchStrategyDecision.model_validate({
        "decision": "stop",
        "next_question": None,
        "motivating_uncertainty_refs": [],
        "motivating_evidence_refs": [],
        "relevant_limitation_refs": ["L1"],
        "relevant_capability_refs": [],
        "required_available_resource_refs": [],
        "expected_information": "No supported additional question is selected.",
        "decision_rationale": "Further available investigations would repeat the evidence without resolving a useful uncertainty.",
    })
    assert stop.decision == "stop"
