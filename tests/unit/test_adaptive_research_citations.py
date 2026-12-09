from __future__ import annotations

import pytest

from quant_agent.research.adaptive_research_graph import (
    ResearchFinalSynthesis,
    ResearchInterpretation,
    _citation_reference_schema,
    _evidence_reference_map,
    _model_evidence_packet,
    _resolve_evidence_refs,
    _resolve_interpretation_refs,
    _resolve_synthesis_refs,
)


def test_persisted_ids_are_removed_from_model_packet_and_replaced_by_local_refs() -> None:
    references = _evidence_reference_map({"evidence-b", "evidence-a"})
    packet = _model_evidence_packet(
        {
            "evidence_ids": ["evidence-a"],
            "evidence": [{
                "evidence_id": "evidence-a",
                "originating_experiment_id": "experiment-id",
                "result": {"mean_ic": 0.2},
            }],
            "experiment_id": "experiment-id",
            "dataset_id": "dataset-id",
        },
        references,
    )

    assert packet == {
        "evidence_refs": ["E1"],
        "evidence": [{"evidence_ref": "E1", "result": {"mean_ic": 0.2}}],
    }
    assert "experiment-id" not in repr(packet)
    assert "dataset-id" not in repr(packet)


def test_citation_schema_enumerates_only_allowed_refs_for_every_nested_field() -> None:
    schema = _citation_reference_schema(ResearchInterpretation, {"E1"})
    assert schema["properties"]["evidence_refs"]["items"]["enum"] == ["E1"]
    assert schema["$defs"]["EvidenceAssessment"]["properties"]["evidence_ref"]["enum"] == ["E1"]
    assert schema["$defs"]["HypothesisRevisionProposal"]["properties"]["evidence_refs"]["items"]["enum"] == ["E1"]

    final_schema = _citation_reference_schema(ResearchFinalSynthesis, {"E1", "E2"})
    for key in ("evidence_refs", "supporting_evidence_refs", "contradicting_evidence_refs"):
        assert final_schema["properties"][key]["items"]["enum"] == ["E1", "E2"]


def test_unknown_non_evidence_and_duplicate_refs_are_rejected() -> None:
    references = {"E1": "persisted-evidence-1"}
    with pytest.raises(ValueError, match="unknown invocation-local"):
        _resolve_evidence_refs(["dataset-id"], references)
    with pytest.raises(ValueError, match="unknown invocation-local"):
        _resolve_evidence_refs(["experiment-id"], references)
    with pytest.raises(ValueError, match="unique"):
        _resolve_evidence_refs(["E1", "E1"], references)


def test_interpretation_and_final_refs_map_to_exact_persisted_evidence_ids() -> None:
    references = {"E1": "persisted-evidence-1"}
    interpretation = {
        "decision": "continue",
        "rationale": "An inferential follow-up is still needed.",
        "evidence_refs": ["E1"],
        "next_research_question": "Does the association survive permutation testing?",
        "next_context": "Use the same persisted signal with a permutation null.",
        "evidence_assessments": [{
            "evidence_ref": "E1",
            "assessment": "inconclusive",
            "rationale": "The current result is descriptive only.",
        }],
    }
    resolved_interpretation = _resolve_interpretation_refs(interpretation, references)
    assert resolved_interpretation["evidence_ids"] == ["persisted-evidence-1"]
    assert resolved_interpretation["evidence_assessments"][0]["evidence_id"] == "persisted-evidence-1"

    synthesis = {
        "verdict": "inconclusive",
        "summary": "The evidence does not establish a robust predictive relation.",
        "economic_viability": "not_evaluated",
        "evidence_refs": ["E1"],
        "supporting_evidence_refs": [],
        "contradicting_evidence_refs": [],
        "limitations": ["Synthetic data do not establish market behavior."],
        "uncertainty": [],
    }
    resolved_synthesis = ResearchFinalSynthesis.model_validate(
        _resolve_synthesis_refs(synthesis, references)
    )
    assert resolved_synthesis.evidence_ids == ["persisted-evidence-1"]


def test_structured_reference_names_are_required_in_model_facing_dicts() -> None:
    with pytest.raises(ValueError, match="must return evidence_refs"):
        _resolve_interpretation_refs({"evidence_ids": ["persisted-id"]}, {"E1": "persisted-id"})
    with pytest.raises(ValueError, match="must return evidence_refs"):
        _resolve_synthesis_refs({"evidence_ids": ["persisted-id"]}, {"E1": "persisted-id"})
