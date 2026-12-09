from __future__ import annotations

from quant_agent.research.adaptive_research_graph import (
    LLMResearchInterpretation, ResearchInterpretation, _INTERPRETATION_SYSTEM,
    _citation_reference_schema, _resolve_interpretation_refs,
    _validate_interpretation_intelligence, _qualify_grounded_metric_paraphrases,
    _inherit_interpretation_level_citations, _normalize_llm_interpretation,
    _flatten_numeric_metrics,
)
from quant_agent.schemas.research_records import EvidenceAssessment
from quant_agent.schemas.planning_outcomes import planning_outcome
import pytest
from pydantic import ValidationError
from types import SimpleNamespace
from quant_agent.research.adaptive_research_graph import _knowledge_update_from_interpretation
from quant_agent.schemas.research_knowledge import ResearchKnowledgeState, ResearchQuestion


def _interpretation(**overrides):
    payload = {
        "decision": "continue", "rationale": "More inferential evidence is needed.",
        "evidence_ids": ["e1"], "next_research_question": "Does the association survive a randomization test?",
        "next_context": "The descriptive result is promising but not inferential.",
        "evidence_assessments": [EvidenceAssessment(
            evidence_id="e1", assessment="inconclusive", rationale="This record is descriptive only."
        )],
    }
    payload.update(overrides)
    return ResearchInterpretation.model_validate(payload)


def test_interpreter_schema_restricts_grounded_findings_and_candidate_count():
    value = _interpretation(established_findings=[{
        "claim": "Persisted metric mean_ic = 0.2.", "evidence_ids": ["e1"],
        "metrics": {"mean_ic": 0.2}, "limitations": ["Synthetic sample."],
        "nature": "direct_observation",
    }], follow_up_candidates=[{
        "candidate_id": "c1", "research_question": "Does the relationship hold in a later period?",
        "uncertainty_addressed": "Temporal persistence", "scientific_rationale": "No time split was tested.",
        "expected_information_value": "high", "evidence_ids": ["e1"],
    }])
    assert value.established_findings[0].nature == "direct_observation"
    assert "Do not infer causality, robustness" in _INTERPRETATION_SYSTEM
    assert "FollowUpCandidate" in _citation_reference_schema(ResearchInterpretation)["$defs"]


def _compact_interpretation(**overrides):
    payload = {
        "decision": "continue", "rationale": "The result is descriptive and needs a separate test.",
        "evidence_refs": ["E1"],
        "evidence_assessments": [{"evidence_ref": "E1", "assessment": "inconclusive",
                                  "rationale": "The metric is not a significance test."}],
        "established_findings": [{"claim": "Persisted metric mean_ic = 0.2.",
                                  "evidence_refs": ["E1"], "metrics": {"mean_ic": 0.2},
                                  "limitations": ["Synthetic sample."],
                                  "nature": "direct_observation"}],
        "remaining_uncertainties": [{"question": "Does the relationship persist by period?",
                                     "why_unresolved": "No temporal stability analysis was run.",
                                     "evidence_refs": ["E1"], "experiment_type": "subperiod stability"}],
        "hypothesis_reviews": [{"hypothesis_id": "h1", "assessment": "inconclusive",
                                "rationale": "Descriptive association needs further testing.",
                                "evidence_refs": ["E1"]}],
        "follow_up_candidates": [{"research_question": "Does the association persist across subperiods?",
                                  "uncertainty_addressed": "Does the relationship persist by period?",
                                  "scientific_rationale": "The current metric aggregates the sample.",
                                  "hypothesis_id": "h1", "data_scope": "available_dataset",
                                  "required_data": ["research_dataset"], "evidence_refs": ["E1"]}],
        "next_research_question": "Does the association persist across subperiods?",
        "next_context": "Use the same dataset and compare chronological subperiod estimates.",
        "continuation_rationale": "A temporal analysis addresses the unresolved uncertainty.",
        "insufficient_evidence": "",
    }
    payload.update(overrides)
    return payload


def test_compact_interpretation_requires_actionable_continuation_and_hypothesis_coverage():
    parsed = LLMResearchInterpretation.model_validate(_compact_interpretation())
    canonical = _normalize_llm_interpretation(
        parsed.model_dump(mode="json"), reference_map={"E1": "e1"},
        active_hypothesis_ids={"h1"},
    )
    assert canonical.evidence_ids == ["e1"]
    assert canonical.follow_up_candidates[0].evidence_ids == ["e1"]
    assert canonical.hypothesis_assessments[0].hypothesis_id == "h1"

    with pytest.raises(ValidationError, match="typed follow-up"):
        LLMResearchInterpretation.model_validate(
            _compact_interpretation(follow_up_candidates=[])
        )
    with pytest.raises(ValueError, match="exactly one assessment"):
        _normalize_llm_interpretation(
            _compact_interpretation(hypothesis_reviews=[{
                "hypothesis_id": "h2", "unassessed_reason": "No evidence supports an assessment."
            }]), reference_map={"E1": "e1"},
            active_hypothesis_ids={"h1", "h2"},
        )


def test_compact_follow_up_must_address_a_cited_uncertainty_and_resolve_valid_refs():
    invalid_link = _compact_interpretation(follow_up_candidates=[{
        "research_question": "Does the association persist across subperiods?",
        "uncertainty_addressed": "A different undeclared question",
        "scientific_rationale": "The current metric aggregates the sample.",
        "hypothesis_id": "h1", "data_scope": "available_dataset",
        "required_data": ["research_dataset"], "evidence_refs": ["E1"],
    }])
    with pytest.raises(ValueError, match="declared unresolved question"):
        _normalize_llm_interpretation(
            invalid_link, reference_map={"E1": "e1"}, active_hypothesis_ids={"h1"},
        )
    with pytest.raises(ValueError, match="unknown invocation-local evidence"):
        _normalize_llm_interpretation(
            _compact_interpretation(evidence_refs=["E9"]),
            reference_map={"E1": "e1"}, active_hypothesis_ids={"h1"},
        )

    summary_link = _compact_interpretation(follow_up_candidates=[{
        "research_question": "Does the association persist across subperiods?",
        "uncertainty_addressed": "temporal persistence",
        "scientific_rationale": "The current metric aggregates the sample.",
        "hypothesis_id": "h1", "data_scope": "available_dataset",
        "required_data": ["research_dataset"], "evidence_refs": ["E1"],
    }])
    normalized = _normalize_llm_interpretation(
        summary_link, reference_map={"E1": "e1"}, active_hypothesis_ids={"h1"},
        available_data={"research_dataset"},
    )
    assert normalized.follow_up_candidates[0].uncertainty_addressed == (
        "Does the relationship persist by period?"
    )


def test_compact_hypothesis_can_be_explicitly_left_unassessed():
    payload = _compact_interpretation(hypothesis_reviews=[{
        "hypothesis_id": "h1", "unassessed_reason": "The current result does not answer the hypothesis."
    }])
    normalized = _normalize_llm_interpretation(
        payload, reference_map={"E1": "e1"}, active_hypothesis_ids={"h1"},
    )
    assert normalized.hypothesis_assessments == []
    assert normalized.unassessed_hypotheses[0].reason == (
        "The current result does not answer the hypothesis."
    )


def test_compact_follow_up_cannot_continue_with_explicitly_unavailable_real_world_data():
    with pytest.raises(ValueError, match="Do not preserve this candidate or continue"):
        _normalize_llm_interpretation(
            _compact_interpretation(follow_up_candidates=[{
                "research_question": "Measure reversal in a real-world dataset.",
                "uncertainty_addressed": "Does the relationship persist by period?",
                "scientific_rationale": "Synthetic evidence does not establish real-market validity.",
                "hypothesis_id": "h1", "data_scope": "available_dataset",
                "required_data": ["research_dataset"], "evidence_refs": ["E1"],
            }]),
            reference_map={"E1": "e1"}, active_hypothesis_ids={"h1"},
            available_data={"research_dataset"}, dataset_is_synthetic=True,
        )


def test_evidence_linked_occurrence_of_existing_question_gets_append_only_identity():
    question = "Does the signal remain associated across subperiods?"
    session = SimpleNamespace(
        research_knowledge=ResearchKnowledgeState(unresolved_questions=[ResearchQuestion(
            question_id="question-seeded", question=question, status="unresolved",
            evidence_ids=[], what_would_address="subperiod comparison",
        )]),
        hypotheses=[], evidence=[],
        experiments=[SimpleNamespace(experiment_id="experiment-1", hypothesis_ids=[], parent_experiment_ids=[])],
    )
    interpretation = ResearchInterpretation(
        decision="stop", rationale="Current evidence is insufficient to continue without new data.",
        evidence_ids=["e1"], evidence_assessments=[EvidenceAssessment(
            evidence_id="e1", assessment="inconclusive", rationale="The persisted result is descriptive only."
        )], unresolved_questions=[question], next_research_question=question,
        next_context="No second data source is available for this comparison.",
        remaining_uncertainties=[{
            "question": question, "why_unresolved": "The current sample has not been partitioned.",
            "evidence_ids": ["e1"], "experiment_type": "subperiod comparison",
        }],
    )
    update = _knowledge_update_from_interpretation(
        interpretation, session, experiment_id="experiment-1", iteration=1,
    )
    assert update.unresolved_questions[0].question_id != "question-seeded"
    assert update.unresolved_questions[0].evidence_ids == ["e1"]


def test_interpreter_structured_citations_resolve_and_unknown_metrics_are_rejected():
    raw = {
        "decision": "continue", "rationale": "We need a separate inference test.",
        "evidence_refs": ["E1"], "next_research_question": "Does the effect survive a permutation test?",
        "next_context": "Test the null with the current signal evidence.",
        "evidence_assessments": [{"evidence_ref": "E1", "assessment": "inconclusive", "rationale": "Descriptive."}],
        "established_findings": [{"claim": "Persisted metric mean_ic = 0.2.", "evidence_refs": ["E1"], "metrics": {"mean_ic": 0.2}, "nature": "direct_observation"}],
        "remaining_uncertainties": [{"question": "Does it persist?", "why_unresolved": "No temporal test ran.", "evidence_refs": ["E1"], "experiment_type": "Temporal split"}],
        "hypothesis_assessments": [], "assumptions": [], "follow_up_candidates": [],
        "blocked_follow_ups": [], "continuation_rationale": "The follow-up distinguishes association from persistence.",
    }
    resolved = _resolve_interpretation_refs(raw, {"E1": "e1"})
    value = ResearchInterpretation.model_validate(resolved)
    evidence = [{"evidence_id": "e1", "metrics": {"mean_ic": 0.2}}]
    assert _validate_interpretation_intelligence(
        value, current_evidence=evidence, known_hypothesis_ids={"h1"}
    ) == []
    invalid = value.model_copy(update={
        "established_findings": [value.established_findings[0].model_copy(update={"metrics": {"p_value": 0.001}})]
    })
    errors = _validate_interpretation_intelligence(
        invalid, current_evidence=evidence, known_hypothesis_ids={"h1"}
    )
    assert any("p_value" in item for item in errors)


def test_grounded_metric_paraphrase_is_qualified_but_fabricated_metric_is_not():
    raw = {
        "established_findings": [{
            "claim": "Persisted metric mean_ic = 0.2", "evidence_refs": ["E1"],
            "nature": "direct_observation",
        }]
    }
    evidence = [{"evidence_id": "e1", "metrics": {"mean_ic": 0.2}}]
    corrected = _qualify_grounded_metric_paraphrases(
        raw, reference_map={"E1": "e1"}, current_evidence=evidence
    )
    assert corrected["established_findings"][0]["claim"] == raw["established_findings"][0]["claim"]
    assert corrected["established_findings"][0]["nature"] == "qualified_interpretation"

    fabricated = {
        "established_findings": [{
            "claim": "Persisted metric mean_ic is 0.9.", "evidence_refs": ["E1"],
            "metrics": {"mean_ic": 0.9}, "nature": "direct_observation",
        }]
    }
    unchanged = _qualify_grounded_metric_paraphrases(
        fabricated, reference_map={"E1": "e1"}, current_evidence=evidence
    )
    assert unchanged["established_findings"][0]["nature"] == "direct_observation"


def test_interpretation_metric_validation_reads_persisted_step_result_metrics():
    value = ResearchInterpretation.model_validate({
        "decision": "stop", "rationale": "The available synthetic result is bounded.",
        "evidence_ids": ["e1"], "next_research_question": "Can external data be supplied?",
        "next_context": "The real-world dataset is unavailable.",
        "evidence_assessments": [{"evidence_id": "e1", "assessment": "inconclusive",
                                  "rationale": "This is a synthetic result."}],
        "established_findings": [{"claim": "Persisted metric mean_ic = 0.2.",
                                  "evidence_ids": ["e1"], "metrics": {"mean_ic": 0.2},
                                  "nature": "direct_observation"}],
    })
    persisted = [{"evidence_id": "e1", "metrics": {
        "step_results": {"association": {"mean_ic": 0.2}}
    }}]
    assert _validate_interpretation_intelligence(
        value, current_evidence=persisted, known_hypothesis_ids=set()
    ) == []


def test_interpreter_metric_ports_are_flattened_to_numeric_leaves():
    assert _flatten_numeric_metrics({
        "step_results": {
            "association": {"mean_ic": 0.2, "n_observations": 12},
            "status": True,
            "note": "descriptive",
        }
    }) == {
        "step_results.association.mean_ic": 0.2,
        "step_results.association.n_observations": 12,
    }


def test_hypothesis_assessment_inherits_only_validated_interpretation_citations():
    parsed = {
        "evidence_refs": ["E1"],
        "hypothesis_assessments": [{
            "hypothesis_id": "h1", "assessment": "inconclusive", "rationale": "More testing is needed."
        }],
    }
    completed = _inherit_interpretation_level_citations(parsed)
    assert completed["hypothesis_assessments"][0]["evidence_refs"] == ["E1"]
    assert parsed["hypothesis_assessments"][0].get("evidence_refs") is None


def test_planning_outcome_union_requires_diagnostics_for_non_ready_statuses():
    with pytest.raises(Exception):
        planning_outcome({"status": "UNSUPPORTED", "diagnostics": [], "rejected_proposal": {"operations": []}})
    value = planning_outcome({
        "status": "INSUFFICIENT_DATA", "diagnostics": [{
            "code": "MISSING_COLUMN", "message": "Required price column is absent.",
            "corrective_action": "Supply a dataset with the required price field.",
        }],
    })
    assert value.status == "INSUFFICIENT_DATA"
