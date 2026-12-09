"""Validated, JSON-safe research session, experiment, and evidence records.

These records describe research; they do not execute plans or persist state.
Unknown provenance is represented explicitly and never promoted to verified.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from quant_agent.schemas.execution import ExperimentPlan
from quant_agent.schemas.research_knowledge import ResearchKnowledgeState, metric_value_at_path
from quant_agent.schemas.scientific_artifacts import ScientificArtifactMetadata

RecordId = str
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def _validate_json(value: Any, label: str) -> Any:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain only finite JSON values") from exc
    return value


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)


class DatasetColumnDescription(StrictRecord):
    name: str = Field(min_length=1, max_length=128)
    logical_type: str | None = Field(default=None, max_length=80)
    role: Literal["feature", "target", "identifier", "timestamp", "metadata", "unknown"] = "unknown"
    nullable: StrictBool | None = None
    description: str | None = Field(default=None, max_length=1000)


class DatasetReference(StrictRecord):
    dataset_id: str = Field(min_length=2, max_length=120)
    artifact_uri: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] | None = None
    schema_description: list[DatasetColumnDescription] | None = None
    quality_assessment_status: Literal["assessed", "not_assessed", "unknown"]
    quality_findings: list[str] = Field(max_length=500)
    provenance_status: Literal["verified", "unverified", "unknown"]
    provenance_note: str | None = Field(default=None, max_length=2000)

    @field_validator("metadata")
    @classmethod
    def metadata_is_json(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        return None if value is None else _validate_json(value, "dataset metadata")


class HypothesisRecord(StrictRecord):
    hypothesis_id: RecordId = Field(default_factory=lambda: uuid4().hex, pattern=ID_PATTERN.pattern)
    statement: str = Field(min_length=10, max_length=3000)
    status: Literal["proposed", "testing", "supported", "contradicted", "inconclusive", "withdrawn"]
    economic_mechanism: str | None = Field(default=None, max_length=2000)
    prediction: str | None = Field(default=None, max_length=2000)
    assumptions: list[str] = Field(default_factory=list, max_length=100)
    falsification_criteria: list[str] = Field(default_factory=list, max_length=100)
    horizon: str | None = Field(default=None, max_length=200)
    universe: str | None = Field(default=None, max_length=500)
    revision_number: int = Field(default=1, ge=1)
    parent_hypothesis_id: RecordId | None = Field(default=None, pattern=ID_PATTERN.pattern)
    revision_rationale: str | None = Field(default=None, max_length=4000)
    revision_evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    supporting_evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    contradicting_evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)

    @model_validator(mode="after")
    def evidence_ids_unique_and_disjoint(self) -> HypothesisRecord:
        all_ids = self.supporting_evidence_ids + self.contradicting_evidence_ids
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("hypothesis evidence references must be unique and non-conflicting")
        if self.revision_number == 1 and self.parent_hypothesis_id is not None:
            raise ValueError("initial hypotheses cannot have a parent hypothesis")
        if self.revision_number > 1 and (
            self.parent_hypothesis_id is None
            or not self.revision_rationale
            or not self.revision_evidence_ids
        ):
            raise ValueError("revised hypotheses require a parent, rationale, and evidence")
        if len(self.revision_evidence_ids) != len(set(self.revision_evidence_ids)):
            raise ValueError("revision_evidence_ids must be unique")
        return self


class ArtifactReference(StrictRecord):
    artifact_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    uri: str | None = Field(default=None, max_length=2000)
    media_type: str | None = Field(default=None, max_length=120)
    content_digest: str | None = Field(default=None, max_length=256)
    retained: StrictBool | None = Field(
        default=None,
        description="True/false if known; null means retention has not been established.",
    )
    scientific_metadata: ScientificArtifactMetadata | None = None


class ReproducibilityRecord(StrictRecord):
    status: Literal["reproducible", "partial", "not_reproducible", "unknown"]
    configuration_digest: str | None = Field(default=None, max_length=256)
    code_version: str | None = Field(default=None, max_length=256)
    random_seeds: dict[str, int] | None = None
    retained_input_artifact_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    inputs_retained: bool | None = None
    note: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def reproducible_has_inputs_and_config(self) -> ReproducibilityRecord:
        if self.status == "reproducible" and (
            not self.configuration_digest
            or self.inputs_retained is not True
            or not self.retained_input_artifact_ids
            or not self.code_version
        ):
            raise ValueError(
                "reproducible status requires configuration_digest, retained input artifact IDs, "
                "code_version, and inputs_retained=true"
            )
        if len(self.retained_input_artifact_ids) != len(set(self.retained_input_artifact_ids)):
            raise ValueError("retained_input_artifact_ids must be unique")
        return self


class ExperimentRecord(StrictRecord):
    experiment_id: RecordId = Field(default_factory=lambda: uuid4().hex, pattern=ID_PATTERN.pattern)
    research_session_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    objective: str = Field(min_length=10, max_length=2000)
    hypothesis_ids: list[RecordId] = Field(min_length=1, max_length=100)
    parent_experiment_ids: list[RecordId] = Field(default_factory=list, max_length=100)
    related_experiment_ids: list[RecordId] = Field(default_factory=list, max_length=100)
    consumed_artifact_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    plan: ExperimentPlan
    trusted_operation_ids: list[str] = Field(default_factory=list, max_length=100)
    input_dataset_ids: list[str] = Field(default_factory=list, max_length=100)
    input_schemas: dict[str, list[DatasetColumnDescription]] | None = None
    input_artifacts: list[ArtifactReference] = Field(default_factory=list, max_length=1000)
    assumptions: list[str] = Field(default_factory=list, max_length=500)
    parameters: dict[str, Any] | None = None
    execution_status: Literal[
        "planned", "running", "succeeded", "partial", "failed", "uncertain", "skipped", "cancelled"
    ]
    started_at: datetime | None = None
    completed_at: datetime | None = None
    outputs: dict[str, Any] = Field(default_factory=dict)
    output_artifacts: list[ArtifactReference] = Field(default_factory=list, max_length=1000)
    metrics: dict[str, Any] = Field(default_factory=dict)
    failure_details: str | None = Field(default=None, max_length=5000)
    evaluation_results: dict[str, Any] | None = None
    planning_trace: dict[str, Any] = Field(default_factory=dict)
    runtime_lineage: dict[str, Any] = Field(default_factory=dict)
    runtime_compatibility: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    reproducibility: ReproducibilityRecord

    @field_validator("parameters", "outputs", "metrics", "evaluation_results", "planning_trace", "runtime_lineage", "runtime_compatibility")
    @classmethod
    def json_fields(cls, value: Any, info: Any) -> Any:
        return None if value is None else _validate_json(value, info.field_name)

    @field_validator("started_at", "completed_at")
    @classmethod
    def timestamps_are_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("experiment timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def execution_fields_are_consistent(self) -> ExperimentRecord:
        if self.experiment_id in set(self.parent_experiment_ids + self.related_experiment_ids):
            raise ValueError("an experiment cannot be its own parent or related experiment")
        if len(self.hypothesis_ids) != len(set(self.hypothesis_ids)):
            raise ValueError("hypothesis_ids must be unique")
        if len(self.consumed_artifact_ids) != len(set(self.consumed_artifact_ids)):
            raise ValueError("consumed_artifact_ids must be unique")
        if not set(self.consumed_artifact_ids).issubset({item.artifact_id for item in self.input_artifacts}):
            raise ValueError("consumed artifacts must be recorded as experiment inputs")
        if self.execution_status in {"failed", "uncertain"} and not self.failure_details:
            raise ValueError("failed or uncertain experiments require failure_details")
        if self.completed_at and self.started_at and self.completed_at < self.started_at:
            raise ValueError("completed_at cannot precede started_at")
        if self.plan.dataset_id not in self.input_dataset_ids:
            raise ValueError("input_dataset_ids must include the plan dataset_id")
        if not self.trusted_operation_ids:
            raise ValueError("trusted_operation_ids must record the plan operation IDs")
        plan_operations = {step.operation for step in self.plan.steps}
        if not plan_operations.issubset(set(self.trusted_operation_ids)):
            raise ValueError("trusted_operation_ids must include every operation used by the plan")
        if any("." not in operation_id for operation_id in self.trusted_operation_ids):
            raise ValueError("trusted_operation_ids must be namespaced operation IDs")
        if self.reproducibility.status == "reproducible":
            retained_artifacts = {
                artifact.artifact_id
                for artifact in self.input_artifacts
                if artifact.retained is True
            }
            if not set(self.reproducibility.retained_input_artifact_ids).issubset(
                retained_artifacts
            ):
                raise ValueError(
                    "reproducible status requires every retained input artifact reference"
                )
        try:
            json.dumps(self.plan.model_dump(mode="json"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("plan must be JSON-serializable for research records") from exc
        return self


class EvidenceRecord(StrictRecord):
    evidence_id: RecordId = Field(default_factory=lambda: uuid4().hex, pattern=ID_PATTERN.pattern)
    originating_experiment_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    hypothesis_ids: list[RecordId] = Field(min_length=1, max_length=100)
    evidence_type: Literal[
        "observation",
        "statistical_test",
        "model_result",
        "robustness_check",
        "falsification_result",
        "interpretation",
    ]
    result: Any
    metrics: dict[str, Any] = Field(default_factory=dict)
    input_references: list[ArtifactReference] = Field(default_factory=list, max_length=1000)
    output_references: list[ArtifactReference] = Field(default_factory=list, max_length=1000)
    provenance: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list, max_length=500)
    limitations: list[str] = Field(default_factory=list, max_length=500)
    uncertainty: list[str] = Field(default_factory=list, max_length=500)
    stance: Literal["supports", "contradicts", "inconclusive"]
    interpretation: str | None = Field(default=None, max_length=4000)

    @field_validator("result", "metrics", "provenance")
    @classmethod
    def evidence_values_are_json(cls, value: Any, info: Any) -> Any:
        return _validate_json(value, info.field_name)


class AnalyticalConclusion(StrictRecord):
    conclusion_id: RecordId = Field(default_factory=lambda: uuid4().hex, pattern=ID_PATTERN.pattern)
    statement: str = Field(min_length=10, max_length=4000)
    evidence_ids: list[RecordId] = Field(min_length=1, max_length=1000)
    confidence: Literal["low", "moderate", "high", "uncertain"]
    limitations: list[str] = Field(default_factory=list, max_length=500)


class FinalResearchReport(StrictRecord):
    """Persisted, evidence-linked synthesis of a completed research session."""

    original_hypothesis_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    hypothesis_revision_ids: list[RecordId] = Field(default_factory=list, max_length=100)
    experiment_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    evidence_ids: list[RecordId] = Field(default_factory=list, max_length=5000)
    supporting_evidence_ids: list[RecordId] = Field(default_factory=list, max_length=5000)
    contradicting_evidence_ids: list[RecordId] = Field(default_factory=list, max_length=5000)
    verdict: Literal["provisionally_supported", "rejected", "inconclusive"]
    summary: str = Field(min_length=10, max_length=8000)
    economic_viability: Literal["supported", "unsupported", "inconclusive", "not_evaluated"]
    limitations: list[str] = Field(min_length=1, max_length=1000)
    uncertainty: list[str] = Field(default_factory=list, max_length=1000)
    stopping_reason: str = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def evidence_lists_are_consistent(self) -> FinalResearchReport:
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("final report evidence_ids must be unique")
        stances = set(self.supporting_evidence_ids + self.contradicting_evidence_ids)
        if not stances.issubset(self.evidence_ids):
            raise ValueError("final report stance evidence must be included in evidence_ids")
        if set(self.supporting_evidence_ids) & set(self.contradicting_evidence_ids):
            raise ValueError("final report evidence cannot support and contradict simultaneously")
        return self


class StoppingRule(StrictRecord):
    """Small executable session stop rules; free-text conditions remain descriptive."""

    kind: Literal["max_experiments", "max_failures"]
    threshold: int = Field(ge=1)


class EvidenceAssessment(StrictRecord):
    """An interpretation of a persisted evidence item, not a mutation of the result."""

    evidence_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    assessment: Literal["supports", "contradicts", "inconclusive"]
    rationale: str = Field(min_length=10, max_length=2000)


class ScientificInterpretationRecord(StrictRecord):
    """Accepted evidence interpretation persisted independently of strategy decisions."""

    interpretation_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    experiment_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    graph_iteration: int = Field(ge=0)
    evidence_ids: list[RecordId] = Field(min_length=1, max_length=1000)
    hypothesis_assessments: list[dict[str, Any]] = Field(default_factory=list, max_length=500)
    findings: list[dict[str, Any]] = Field(default_factory=list, max_length=1000)
    uncertainties: list[dict[str, Any]] = Field(default_factory=list, max_length=1000)
    limitations: list[str] = Field(default_factory=list, max_length=1000)
    provenance: dict[str, Any] = Field(default_factory=dict)
    accepted_at: datetime

    @field_validator("accepted_at")
    @classmethod
    def interpretation_timestamp_is_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("interpretation timestamp must be timezone-aware")
        return value

    @field_validator("provenance")
    @classmethod
    def interpretation_provenance_is_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_json(value, "interpretation provenance")


class ResearchDecisionRecord(StrictRecord):
    """Model-proposed interpretation and the application's explicit acceptance status."""

    decision_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    research_session_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    graph_thread_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    graph_iteration: int = Field(ge=0)
    origin: Literal["interpretation", "user_request", "system"] = "interpretation"
    decision: Literal["continue", "revise", "stop"]
    status: Literal["proposed", "accepted", "rejected"]
    rationale: str = Field(min_length=10, max_length=4000)
    evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    evidence_assessments: list["EvidenceAssessment"] = Field(default_factory=list, max_length=1000)
    active_hypothesis_ids: list[RecordId] = Field(default_factory=list, max_length=100)
    context_snapshot: dict[str, Any] | None = None
    interpretation_payload: dict[str, Any] | None = None
    unresolved_questions: list[str] = Field(default_factory=list, max_length=500)
    next_research_question: str = Field(min_length=10, max_length=2000)
    next_context: str = Field(min_length=1, max_length=8000)
    chosen_action_id: RecordId | None = Field(default=None, pattern=ID_PATTERN.pattern)
    proposed_at: datetime
    accepted_at: datetime | None = None
    rejection_reason: str | None = Field(default=None, max_length=2000)

    @field_validator("proposed_at", "accepted_at")
    @classmethod
    def decision_timestamps_are_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("decision timestamps must be timezone-aware")
        return value

    @field_validator("context_snapshot", "interpretation_payload")
    @classmethod
    def decision_payloads_are_json(cls, value: dict[str, Any] | None, info: Any) -> Any:
        return None if value is None else _validate_json(value, info.field_name)

    @model_validator(mode="after")
    def status_fields_match(self) -> ResearchDecisionRecord:
        if self.origin == "interpretation" and not self.evidence_ids:
            raise ValueError("interpretation decisions must cite persisted evidence")
        if self.origin != "interpretation" and self.status != "accepted":
            raise ValueError("user/system decisions must be recorded as accepted")
        if self.status == "accepted" and (
            self.accepted_at is None or self.chosen_action_id is None
        ):
            raise ValueError("accepted decisions require accepted_at and chosen_action_id")
        if self.status == "rejected" and not self.rejection_reason:
            raise ValueError("rejected decisions require rejection_reason")
        if self.status == "proposed" and self.accepted_at is not None:
            raise ValueError("proposed decisions cannot have accepted_at")
        return self


class ResearchActionRecord(StrictRecord):
    """Deterministic routed action record; `uncertain` never asserts handler outcome."""

    action_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    research_session_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    decision_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    graph_thread_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    graph_iteration: int = Field(ge=0)
    action_type: Literal["execute_plan", "stop"]
    status: Literal[
        "proposed",
        "accepted",
        "submitted",
        "rejected",
        "completed",
        "partial",
        "failed",
        "interrupted",
        "uncertain",
    ]
    plan_fingerprint: str | None = Field(default=None, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=512)
    experiment_id: RecordId | None = Field(default=None, pattern=ID_PATTERN.pattern)
    created_at: datetime
    updated_at: datetime
    error: str | None = Field(default=None, max_length=5000)
    recovery_note: str | None = Field(default=None, max_length=2000)
    planning_trace: dict[str, Any] = Field(default_factory=dict)

    @field_validator("created_at", "updated_at")
    @classmethod
    def action_timestamps_are_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("action timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def action_identity_is_consistent(self) -> ResearchActionRecord:
        if self.updated_at < self.created_at:
            raise ValueError("action updated_at cannot precede created_at")
        if self.action_type == "execute_plan" and not self.idempotency_key:
            raise ValueError("execute_plan actions require an idempotency_key")
        if self.status in {
            "submitted",
            "completed",
            "partial",
            "failed",
            "interrupted",
            "uncertain",
        }:
            if self.action_type == "execute_plan" and not self.experiment_id:
                raise ValueError("submitted execution actions require an experiment_id")
        if self.status == "rejected" and not self.error:
            raise ValueError("rejected actions require an error reason")
        return self

    @field_validator("planning_trace")
    @classmethod
    def planning_trace_is_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_json(value, "planning_trace")


class UncertainExecutionResolution(StrictRecord):
    """Append-only operator adjudication; it never rewrites the uncertain experiment."""

    resolution_id: RecordId = Field(default_factory=lambda: uuid4().hex, pattern=ID_PATTERN.pattern)
    experiment_id: RecordId = Field(pattern=ID_PATTERN.pattern)
    outcome: Literal["confirmed_completed", "confirmed_failed", "confirmed_not_dispatched"]
    rationale: str = Field(min_length=10, max_length=4000)
    evidence_ids: list[RecordId] = Field(default_factory=list, max_length=1000)
    resolved_at: datetime

    @field_validator("resolved_at")
    @classmethod
    def resolution_timestamp_is_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("resolution timestamps must be timezone-aware")
        return value


class ResearchSessionRecord(StrictRecord):
    """Session-level snapshot that can be validated and incrementally replaced in Part 2."""

    schema_version: Literal["1.0"] = "1.0"
    state_version: int = Field(default=0, ge=0)
    lifecycle_status: Literal["active", "completed", "stopped", "failed"] = "active"
    stopping_reason: str | None = Field(default=None, max_length=2000)
    stopping_rules: list[StoppingRule] = Field(default_factory=list, max_length=20)
    research_session_id: RecordId = Field(
        default_factory=lambda: uuid4().hex, pattern=ID_PATTERN.pattern
    )
    objective: str = Field(min_length=10, max_length=2000)
    dataset_references: list[DatasetReference] = Field(min_length=1, max_length=100)
    hypotheses: list[HypothesisRecord] = Field(default_factory=list, max_length=500)
    experiments: list[ExperimentRecord] = Field(default_factory=list, max_length=1000)
    evidence: list[EvidenceRecord] = Field(default_factory=list, max_length=5000)
    assumptions: list[str] = Field(max_length=1000)
    uncertainties: list[str] = Field(max_length=1000)
    limitations: list[str] = Field(max_length=1000)
    unresolved_questions: list[str] = Field(max_length=1000)
    conclusions: list[AnalyticalConclusion] = Field(default_factory=list, max_length=1000)
    research_knowledge: ResearchKnowledgeState = Field(default_factory=ResearchKnowledgeState)
    final_report: FinalResearchReport | None = None
    decisions: list[ResearchDecisionRecord] = Field(default_factory=list, max_length=5000)
    scientific_interpretations: list[ScientificInterpretationRecord] = Field(default_factory=list, max_length=5000)
    actions: list[ResearchActionRecord] = Field(default_factory=list, max_length=5000)
    execution_resolutions: list[UncertainExecutionResolution] = Field(
        default_factory=list, max_length=1000
    )
    remaining_execution_budget: int = Field(ge=0)
    stopping_conditions: list[str] = Field(min_length=1, max_length=100)
    created_at: datetime
    updated_at: datetime

    @field_validator("created_at", "updated_at")
    @classmethod
    def session_timestamps_are_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("session timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def references_are_valid_and_ids_unique(self) -> ResearchSessionRecord:
        if self.lifecycle_status in {"completed", "stopped", "failed"} and not self.stopping_reason:
            raise ValueError("terminal lifecycle status requires a stopping_reason")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot precede created_at")
        dataset_ids = [item.dataset_id for item in self.dataset_references]
        if len(dataset_ids) != len(set(dataset_ids)):
            raise ValueError("dataset references must have unique dataset_id values")
        hypotheses = {item.hypothesis_id for item in self.hypotheses}
        experiments = {item.experiment_id for item in self.experiments}
        evidence = {item.evidence_id for item in self.evidence}
        for collection, label in (
            (self.hypotheses, "hypothesis_id"),
            (self.experiments, "experiment_id"),
            (self.evidence, "evidence_id"),
            (self.execution_resolutions, "resolution_id"),
            (self.conclusions, "conclusion_id"),
            (self.decisions, "decision_id"),
            (self.actions, "action_id"),
            (self.scientific_interpretations, "interpretation_id"),
        ):
            ids = [getattr(item, label) for item in collection]
            if len(ids) != len(set(ids)):
                raise ValueError(f"{label} values must be unique within a research session")
        for experiment in self.experiments:
            if experiment.research_session_id != self.research_session_id:
                raise ValueError("experiment research_session_id must match its session")
            if not set(experiment.hypothesis_ids).issubset(hypotheses):
                raise ValueError("experiment references an unknown hypothesis")
            if not set(experiment.input_dataset_ids).issubset(set(dataset_ids)):
                raise ValueError("experiment references an unknown dataset")
            if not set(
                experiment.parent_experiment_ids + experiment.related_experiment_ids
            ).issubset(experiments):
                raise ValueError("experiment references an unknown related experiment")
            if not set(experiment.evidence_ids).issubset(evidence):
                raise ValueError("experiment references unknown evidence")
            if any(
                next(
                    item for item in self.evidence if item.evidence_id == evidence_id
                ).originating_experiment_id
                != experiment.experiment_id
                for evidence_id in experiment.evidence_ids
            ):
                raise ValueError("experiment evidence_ids must refer to evidence it originated")
        evidence_by_id = {item.evidence_id: item for item in self.evidence}
        knowledge_evidence_ids = {item.evidence_id for item in self.evidence}
        knowledge_hypothesis_ids = set(hypotheses)
        for item in self.research_knowledge.hypotheses:
            if item.hypothesis_id not in knowledge_hypothesis_ids:
                raise ValueError("research knowledge references an unknown hypothesis")
        for item in self.research_knowledge.findings:
            if not set(item.evidence_ids).issubset(knowledge_evidence_ids):
                raise ValueError("research knowledge finding references unknown evidence")
        for item in self.research_knowledge.hypotheses:
            linked = item.supporting_evidence_ids + item.contradicting_evidence_ids
            if not set(linked).issubset(knowledge_evidence_ids):
                raise ValueError("research knowledge hypothesis references unknown evidence")
            if any(not set(revision.evidence_ids).issubset(knowledge_evidence_ids) for revision in item.assessment_history):
                raise ValueError("research knowledge assessment history references unknown evidence")
            for evidence_id in item.supporting_evidence_ids:
                record = evidence_by_id[evidence_id]
                if record.stance != "supports" or item.hypothesis_id not in record.hypothesis_ids:
                    raise ValueError("research knowledge supporting evidence has inconsistent stance/link")
            for evidence_id in item.contradicting_evidence_ids:
                record = evidence_by_id[evidence_id]
                if record.stance != "contradicts" or item.hypothesis_id not in record.hypothesis_ids:
                    raise ValueError("research knowledge contradicting evidence has inconsistent stance/link")
        for item in self.research_knowledge.unresolved_questions + self.research_knowledge.assumptions:
            if not set(item.evidence_ids).issubset(knowledge_evidence_ids):
                raise ValueError("research knowledge item references unknown evidence")
        for item in self.research_knowledge.experiment_dependencies:
            if item.experiment_id not in experiments or not set(item.depends_on_experiment_ids).issubset(experiments):
                raise ValueError("research knowledge dependencies reference unknown experiments")
        for item in self.research_knowledge.candidate_follow_ups:
            if item.hypothesis_id is not None and item.hypothesis_id not in hypotheses:
                raise ValueError("research knowledge candidate references unknown hypothesis")
            if not set(item.evidence_ids).issubset(knowledge_evidence_ids):
                raise ValueError("research knowledge candidate references unknown evidence")
        for finding in self.research_knowledge.findings:
            for metric_name, metric_value in finding.metrics.items():
                if not any(
                    metric_value_at_path(evidence_by_id[item].metrics, metric_name) == metric_value
                    for item in finding.evidence_ids
                ):
                    raise ValueError("research knowledge finding metric is not present in cited evidence")
        for item in self.evidence:
            if item.originating_experiment_id not in experiments:
                raise ValueError("evidence references an unknown originating experiment")
            if not set(item.hypothesis_ids).issubset(hypotheses):
                raise ValueError("evidence references an unknown hypothesis")
        for item in self.scientific_interpretations:
            if item.experiment_id not in experiments:
                raise ValueError("scientific interpretation references an unknown experiment")
            if not set(item.evidence_ids).issubset(evidence):
                raise ValueError("scientific interpretation references unknown evidence")
            experiment = next(record for record in self.experiments if record.experiment_id == item.experiment_id)
            if not set(item.evidence_ids).issubset(experiment.evidence_ids):
                raise ValueError("scientific interpretation evidence must belong to its experiment")
            if any(record_id not in hypotheses for record_id in [
                entry.get("hypothesis_id") for entry in item.hypothesis_assessments
            ]):
                raise ValueError("scientific interpretation references an unknown hypothesis")
            for finding in item.findings:
                if not set(finding.get("evidence_ids", [])).issubset(item.evidence_ids):
                    raise ValueError("interpretation finding references evidence outside its interpretation")
        for hypothesis in self.hypotheses:
            if hypothesis.parent_hypothesis_id is not None:
                parent = next(
                    (item for item in self.hypotheses
                     if item.hypothesis_id == hypothesis.parent_hypothesis_id),
                    None,
                )
                if parent is None or hypothesis.revision_number != parent.revision_number + 1:
                    raise ValueError("hypothesis revision must reference its immediate predecessor")
                if not set(hypothesis.revision_evidence_ids).issubset(evidence):
                    raise ValueError("hypothesis revision references unknown evidence")
                if any(
                    hypothesis.parent_hypothesis_id not in evidence_by_id[evidence_id].hypothesis_ids
                    for evidence_id in hypothesis.revision_evidence_ids
                ):
                    raise ValueError("hypothesis revision evidence must concern its predecessor")
            linked = hypothesis.supporting_evidence_ids + hypothesis.contradicting_evidence_ids
            if not set(linked).issubset(evidence):
                raise ValueError("hypothesis references unknown evidence")
            for evidence_id in hypothesis.supporting_evidence_ids:
                item = evidence_by_id[evidence_id]
                if item.stance != "supports" or hypothesis.hypothesis_id not in item.hypothesis_ids:
                    raise ValueError(
                        "supporting evidence stance or hypothesis link is inconsistent"
                    )
            for evidence_id in hypothesis.contradicting_evidence_ids:
                item = evidence_by_id[evidence_id]
                if (
                    item.stance != "contradicts"
                    or hypothesis.hypothesis_id not in item.hypothesis_ids
                ):
                    raise ValueError(
                        "contradicting evidence stance or hypothesis link is inconsistent"
                    )
        for item in self.evidence:
            if item.stance == "supports" and any(
                item.evidence_id
                not in next(
                    h for h in self.hypotheses if h.hypothesis_id == hypothesis_id
                ).supporting_evidence_ids
                for hypothesis_id in item.hypothesis_ids
            ):
                raise ValueError(
                    "supporting evidence must appear in each hypothesis supporting reference list"
                )
            if item.stance == "contradicts" and any(
                item.evidence_id
                not in next(
                    h for h in self.hypotheses if h.hypothesis_id == hypothesis_id
                ).contradicting_evidence_ids
                for hypothesis_id in item.hypothesis_ids
            ):
                raise ValueError(
                    "contradicting evidence must appear in each hypothesis "
                    "contradicting reference list"
                )
        resolved_experiments: set[str] = set()
        for resolution in self.execution_resolutions:
            if resolution.experiment_id not in experiments:
                raise ValueError("execution resolution references an unknown experiment")
            if resolution.experiment_id in resolved_experiments:
                raise ValueError("each uncertain experiment can have only one resolution")
            resolved_experiments.add(resolution.experiment_id)
            target = next(
                item for item in self.experiments if item.experiment_id == resolution.experiment_id
            )
            if target.execution_status != "uncertain":
                raise ValueError("execution resolutions may only refer to uncertain experiments")
            if not set(resolution.evidence_ids).issubset(evidence):
                raise ValueError("execution resolution references unknown evidence")
            if any(
                next(
                    item for item in self.evidence if item.evidence_id == evidence_id
                ).originating_experiment_id
                != resolution.experiment_id
                for evidence_id in resolution.evidence_ids
            ):
                raise ValueError("resolution evidence must originate from its uncertain experiment")
        for conclusion in self.conclusions:
            if not set(conclusion.evidence_ids).issubset(evidence):
                raise ValueError("conclusion references unknown evidence")
        if self.final_report is not None:
            report = self.final_report
            if report.original_hypothesis_id not in hypotheses:
                raise ValueError("final report references an unknown original hypothesis")
            if not set(report.hypothesis_revision_ids + [report.original_hypothesis_id]).issubset(
                hypotheses
            ):
                raise ValueError("final report references unknown hypothesis revisions")
            if not set(report.experiment_ids).issubset(experiments):
                raise ValueError("final report references unknown experiments")
            if not set(report.evidence_ids).issubset(evidence):
                raise ValueError("final report references unknown evidence")
            if not set(
                report.supporting_evidence_ids + report.contradicting_evidence_ids
            ).issubset(evidence):
                raise ValueError("final report stance assessments reference unknown evidence")
        decision_by_id = {item.decision_id: item for item in self.decisions}
        action_by_id = {item.action_id: item for item in self.actions}
        for decision in self.decisions:
            if decision.research_session_id != self.research_session_id:
                raise ValueError("decision research_session_id must match its session")
            if not set(decision.evidence_ids).issubset(evidence):
                raise ValueError("decision references unknown evidence")
            assessment_ids = [item.evidence_id for item in decision.evidence_assessments]
            if len(assessment_ids) != len(set(assessment_ids)):
                raise ValueError("decision evidence assessments must be unique")
            if not set(assessment_ids).issubset(decision.evidence_ids):
                raise ValueError("decision assessments must cite decision evidence")
            if decision.chosen_action_id is not None:
                action = action_by_id.get(decision.chosen_action_id)
                if action is None or action.decision_id != decision.decision_id:
                    raise ValueError("decision chosen_action_id must link to its action")
        for action in self.actions:
            if action.research_session_id != self.research_session_id:
                raise ValueError("action research_session_id must match its session")
            action_decision = decision_by_id.get(action.decision_id)
            if action_decision is None:
                raise ValueError("action references an unknown decision")
            if action_decision.chosen_action_id != action.action_id:
                raise ValueError("action must be the decision's chosen_action_id")
            if (
                action.graph_thread_id != action_decision.graph_thread_id
                or action.graph_iteration != action_decision.graph_iteration
            ):
                raise ValueError("action thread and iteration must match its decision")
            expected_action = "stop" if action_decision.decision == "stop" else "execute_plan"
            if action.action_type != expected_action:
                raise ValueError("action type must match its accepted decision")
            if action.experiment_id is not None and action.experiment_id not in experiments:
                raise ValueError("action references an unknown experiment")
        experiment_links = [
            action.experiment_id
            for action in self.actions
            if action.action_type == "execute_plan" and action.experiment_id is not None
        ]
        if len(experiment_links) != len(set(experiment_links)):
            raise ValueError("an experiment cannot be linked to multiple execution actions")
        for action in self.actions:
            if action.action_type != "execute_plan" or action.experiment_id is None:
                continue
            experiment = next(
                item for item in self.experiments if item.experiment_id == action.experiment_id
            )
            expected_status = {
                "submitted": "running",
                "completed": "succeeded",
                "partial": "partial",
                "failed": "failed",
                "uncertain": "uncertain",
                "interrupted": "uncertain",
            }.get(action.status)
            if expected_status is not None and experiment.execution_status != expected_status:
                raise ValueError(
                    "execution action status must agree with its persisted experiment status"
                )
        return self


__all__ = [
    "AnalyticalConclusion",
    "ArtifactReference",
    "DatasetColumnDescription",
    "DatasetReference",
    "EvidenceRecord",
    "EvidenceAssessment",
    "ExperimentRecord",
    "FinalResearchReport",
    "HypothesisRecord",
    "ResearchActionRecord",
    "ResearchDecisionRecord",
    "ResearchSessionRecord",
    "UncertainExecutionResolution",
    "ReproducibilityRecord",
    "StoppingRule",
]
