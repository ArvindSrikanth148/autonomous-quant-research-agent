"""Versioned, evidence-linked research knowledge carried by a session snapshot."""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RecordId = str


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)


def _validate_json(value: Any, label: str) -> Any:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain finite JSON values") from exc
    return value


def metric_value_at_path(metrics: Any, path: str) -> Any:
    """Resolve a dotted metric path against persisted nested result mappings."""
    current = metrics
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return None
    return current


Assessment = Literal[
    "untested", "provisionally_supported", "mixed", "provisionally_contradicted", "inconclusive"
]


class HypothesisAssessmentRevision(StrictRecord):
    assessment: Assessment
    evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    rationale: str = Field(min_length=1, max_length=2000)


class ResearchHypothesisKnowledge(StrictRecord):
    hypothesis_id: RecordId
    statement: str = Field(min_length=1, max_length=3000)
    assessment: Assessment = "untested"
    assessment_evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    assessment_rationale: str | None = Field(default=None, max_length=2000)
    assessment_history: list[HypothesisAssessmentRevision] = Field(default_factory=list, max_length=1000)
    supporting_evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    contradicting_evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    unresolved_questions: list[str] = Field(default_factory=list, max_length=500)


class ResearchFinding(StrictRecord):
    finding_id: str = Field(min_length=1, max_length=128)
    claim: str = Field(min_length=1, max_length=4000)
    evidence_ids: list[RecordId] = Field(min_length=1, max_length=1000)
    metrics: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list, max_length=500)
    nature: Literal["direct_observation", "qualified_interpretation"]

    @model_validator(mode="after")
    def metrics_are_finite_json(self) -> ResearchFinding:
        _validate_json(self.metrics, "finding metrics")
        if self.nature == "direct_observation":
            allowed = {
                f"Persisted metric {name} = {json.dumps(value, sort_keys=True, allow_nan=False)}."
                for name, value in self.metrics.items()
            }
            if not self.metrics or self.claim not in allowed:
                raise ValueError(
                    "direct observations must exactly state one cited persisted metric as "
                    "'Persisted metric <name> = <JSON value>.'; other claims are qualified interpretations"
                )
        return self


class ResearchQuestion(StrictRecord):
    question_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=2000)
    status: Literal["unresolved", "blocked", "addressed"] = "unresolved"
    evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    what_would_address: str = Field(min_length=1, max_length=2000)
    missing_prerequisites: list[str] = Field(default_factory=list, max_length=200)


class ResearchAssumption(StrictRecord):
    assumption_id: str = Field(min_length=1, max_length=128)
    statement: str = Field(min_length=1, max_length=2000)
    status: Literal["untested", "tested_supported", "tested_contradicted", "inconclusive"]
    evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)


class BlockedExperimentProposal(StrictRecord):
    proposal_id: str = Field(min_length=1, max_length=128)
    research_question: str = Field(min_length=1, max_length=2000)
    reason: str = Field(min_length=1, max_length=2000)
    missing_prerequisites: list[str] = Field(default_factory=list, max_length=200)
    constraints: list[str] = Field(default_factory=list, max_length=200)
    retry_conditions: list[str] = Field(default_factory=list, max_length=200)
    planning_trace: dict[str, Any] = Field(default_factory=dict)


class CandidateFollowUpExperiment(StrictRecord):
    candidate_id: str = Field(min_length=1, max_length=128)
    research_question: str = Field(min_length=1, max_length=2000)
    hypothesis_id: RecordId | None = None
    uncertainty_addressed: str = Field(min_length=1, max_length=1000)
    scientific_rationale: str = Field(min_length=1, max_length=2000)
    expected_information_value: Literal["high", "medium", "low", "uncertain"]
    required_data: list[str] = Field(default_factory=list, max_length=100)
    required_capabilities: list[str] = Field(default_factory=list, max_length=100)
    known_limitations: list[str] = Field(default_factory=list, max_length=100)
    evidence_ids: list[RecordId] = Field(default_factory=list, max_length=100)
    feasibility_status: Literal["FEASIBLE", "POTENTIALLY_FEASIBLE", "INFEASIBLE", "UNSUPPORTED"] = "POTENTIALLY_FEASIBLE"
    feasibility_notes: list[str] = Field(default_factory=list, max_length=100)


class ExperimentDependency(StrictRecord):
    experiment_id: RecordId
    hypothesis_ids: list[RecordId] = Field(default_factory=list, max_length=100)
    depends_on_experiment_ids: list[RecordId] = Field(default_factory=list, max_length=100)


class ResearchKnowledgeState(StrictRecord):
    schema_version: Literal["1.0"] = "1.0"
    revision: int = Field(default=0, ge=0)
    completed_experiment_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    dataset_limitations: list[str] = Field(default_factory=list, max_length=500)
    hypotheses: list[ResearchHypothesisKnowledge] = Field(default_factory=list, max_length=500)
    findings: list[ResearchFinding] = Field(default_factory=list, max_length=5000)
    unresolved_questions: list[ResearchQuestion] = Field(default_factory=list, max_length=2000)
    assumptions: list[ResearchAssumption] = Field(default_factory=list, max_length=2000)
    blocked_proposals: list[BlockedExperimentProposal] = Field(default_factory=list, max_length=2000)
    candidate_follow_ups: list[CandidateFollowUpExperiment] = Field(default_factory=list, max_length=1000)
    experiment_dependencies: list[ExperimentDependency] = Field(default_factory=list, max_length=1000)


class ResearchKnowledgeUpdate(StrictRecord):
    """Append/replace-by-stable-ID proposals; deletions are intentionally unsupported."""
    hypotheses: list[ResearchHypothesisKnowledge] = Field(default_factory=list, max_length=500)
    findings: list[ResearchFinding] = Field(default_factory=list, max_length=500)
    unresolved_questions: list[ResearchQuestion] = Field(default_factory=list, max_length=500)
    assumptions: list[ResearchAssumption] = Field(default_factory=list, max_length=500)
    blocked_proposals: list[BlockedExperimentProposal] = Field(default_factory=list, max_length=500)
    candidate_follow_ups: list[CandidateFollowUpExperiment] = Field(default_factory=list, max_length=100)
    experiment_dependencies: list[ExperimentDependency] = Field(default_factory=list, max_length=500)
    dataset_limitations: list[str] = Field(default_factory=list, max_length=200)


__all__ = [
    "Assessment", "BlockedExperimentProposal", "CandidateFollowUpExperiment", "ExperimentDependency",
    "HypothesisAssessmentRevision", "ResearchAssumption", "ResearchFinding",
    "ResearchHypothesisKnowledge", "ResearchKnowledgeState", "ResearchKnowledgeUpdate",
    "ResearchQuestion",
]
