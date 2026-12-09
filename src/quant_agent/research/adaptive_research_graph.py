"""Bounded LangGraph loop for lifecycle-backed adaptive quantitative research."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NotRequired
from uuid import NAMESPACE_URL, uuid4, uuid5

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from typing_extensions import TypedDict

from quant_agent.research.experiment_executor import ExecutionContext
from quant_agent.research.research_lifecycle import (
    ResearchExecutionError,
    ResearchLifecycleError,
)
from quant_agent.research.research_methodology import (
    QUANTITATIVE_RESEARCH_METHOD,
    ResearchState,
    interpreter_state_guidance,
)
from quant_agent.research.research_request_service import (
    PreparedResearchPlan,
    ResearchRequestService,
)
from quant_agent.research.research_tracing import (
    build_research_trace_config,
    child_trace_config,
    invoke_runnable,
)
from quant_agent.schemas.execution import ExperimentPlan
from quant_agent.schemas.research_records import (
    EvidenceAssessment,
    FinalResearchReport,
    HypothesisRecord,
    ResearchActionRecord,
    ResearchDecisionRecord,
    ResearchSessionRecord,
    ScientificInterpretationRecord,
    AnalyticalConclusion,
    metric_value_at_path,
)
from quant_agent.schemas.research_knowledge import (
    BlockedExperimentProposal,
    CandidateFollowUpExperiment,
    ExperimentDependency,
    ResearchAssumption,
    ResearchFinding,
    ResearchHypothesisKnowledge,
    ResearchKnowledgeUpdate,
    ResearchQuestion,
)

MAX_GRAPH_ITERATIONS = 5


class ResearchInterpretation(BaseModel):
    """Evidence-grounded interpretation and typed proposal for the next graph action."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: Literal["continue", "revise", "stop"]
    rationale: str = Field(min_length=10, max_length=4000)
    evidence_ids: list[str] = Field(min_length=1, max_length=1000)
    unresolved_questions: list[str] = Field(default_factory=list, max_length=500)
    next_research_question: str = Field(min_length=10, max_length=2000)
    next_context: str = Field(min_length=1, max_length=8000)
    evidence_assessments: list[EvidenceAssessment] = Field(min_length=1, max_length=1000)
    hypothesis_revision: "HypothesisRevisionProposal | None" = None
    established_findings: list["InterpretationFinding"] = Field(
        default_factory=list, max_length=100
    )
    remaining_uncertainties: list["InterpretationUncertainty"] = Field(
        default_factory=list, max_length=100
    )
    hypothesis_assessments: list["HypothesisAssessmentProposal"] = Field(
        default_factory=list, max_length=100
    )
    unassessed_hypotheses: list["InterpretationUnassessedHypothesis"] = Field(
        default_factory=list, max_length=100
    )
    assumptions: list["InterpretationAssumption"] = Field(default_factory=list, max_length=100)
    follow_up_candidates: list["FollowUpCandidate"] = Field(default_factory=list, max_length=3)
    blocked_follow_ups: list["BlockedFollowUp"] = Field(default_factory=list, max_length=100)
    continuation_rationale: str = Field(default="", max_length=2000)


class InterpretationFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim: str = Field(min_length=1, max_length=4000)
    evidence_ids: list[str] = Field(min_length=1, max_length=100)
    metrics: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list, max_length=100)
    nature: Literal["direct_observation", "qualified_interpretation"]

    @model_validator(mode="after")
    def direct_observation_is_metric_literal(self) -> InterpretationFinding:
        if self.nature == "direct_observation":
            allowed = {
                f"Persisted metric {name} = {json.dumps(value, sort_keys=True, allow_nan=False)}."
                for name, value in self.metrics.items()
            }
            if not self.metrics or self.claim not in allowed:
                raise ValueError(
                    "direct_observation claims must exactly state a cited metric; phrase broader claims as qualified_interpretation"
                )
        return self


class InterpretationUnassessedHypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    hypothesis_id: str = Field(min_length=1, max_length=128)
    reason: str = Field(min_length=1, max_length=1000)


class InterpretationUncertainty(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)
    why_unresolved: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(default_factory=list, max_length=100)
    experiment_type: str = Field(min_length=1, max_length=1000)


class InterpretationAssumption(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    assumption_id: str = Field(min_length=1, max_length=128)
    statement: str = Field(min_length=1, max_length=2000)
    status: Literal["untested", "tested_supported", "tested_contradicted", "inconclusive"]
    evidence_ids: list[str] = Field(default_factory=list, max_length=100)


class FollowUpCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    candidate_id: str = Field(min_length=1, max_length=128)
    research_question: str = Field(min_length=10, max_length=2000)
    hypothesis_id: str | None = None
    uncertainty_addressed: str = Field(min_length=1, max_length=1000)
    scientific_rationale: str = Field(min_length=1, max_length=2000)
    expected_information_value: Literal["high", "medium", "low", "uncertain"]
    required_data: list[str] = Field(default_factory=list, max_length=100)
    required_capabilities: list[str] = Field(default_factory=list, max_length=100)
    known_limitations: list[str] = Field(default_factory=list, max_length=100)
    evidence_ids: list[str] = Field(default_factory=list, max_length=100)


class BlockedFollowUp(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    research_question: str = Field(min_length=1, max_length=2000)
    reason: str = Field(min_length=1, max_length=2000)
    missing_prerequisites: list[str] = Field(default_factory=list, max_length=100)
    retry_conditions: list[str] = Field(default_factory=list, max_length=100)


class HypothesisAssessmentProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    hypothesis_id: str = Field(min_length=1, max_length=128)
    assessment: Literal[
        "untested", "provisionally_supported", "mixed", "provisionally_contradicted", "inconclusive"
    ]
    rationale: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(default_factory=list, max_length=100)


class HypothesisRevisionProposal(BaseModel):
    """Evidence-linked proposed replacement; its predecessor remains in the session."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    statement: str = Field(min_length=10, max_length=3000)
    economic_mechanism: str = Field(min_length=10, max_length=2000)
    prediction: str = Field(min_length=10, max_length=2000)
    assumptions: list[str] = Field(default_factory=list, max_length=100)
    falsification_criteria: list[str] = Field(min_length=1, max_length=100)
    horizon: str = Field(min_length=1, max_length=200)
    universe: str = Field(min_length=1, max_length=500)
    rationale: str = Field(min_length=20, max_length=4000)
    evidence_ids: list[str] = Field(min_length=1, max_length=1000)


class ResearchFinalSynthesis(BaseModel):
    """LLM assessment fields; all identifiers are checked against persisted history."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    verdict: Literal["provisionally_supported", "rejected", "inconclusive"]
    summary: str = Field(min_length=10, max_length=8000)
    economic_viability: Literal["supported", "unsupported", "inconclusive", "not_evaluated"]
    evidence_ids: list[str] = Field(default_factory=list, max_length=5000)
    supporting_evidence_ids: list[str] = Field(default_factory=list, max_length=5000)
    contradicting_evidence_ids: list[str] = Field(default_factory=list, max_length=5000)
    limitations: list[str] = Field(min_length=1, max_length=1000)
    uncertainty: list[str] = Field(default_factory=list, max_length=1000)


ResearchInterpretation.model_rebuild()


class AdaptiveResearchInput(TypedDict):
    """Serializable initial request; the data frame is supplied as runtime context."""

    session_id: str
    objective: str
    context: str
    hypothesis_ids: list[str]
    assumptions: NotRequired[list[str]]
    max_iterations: int


class AdaptiveResearchState(AdaptiveResearchInput, total=False):
    """Checkpoint-safe graph state. Large frames and runtime services are deliberately absent."""

    initialized: bool
    request_fingerprint: str
    iteration: int
    status: Literal["running", "completed", "stopped", "failed", "uncertain"]
    current_objective: str
    original_context: str
    current_context: str
    current_plan_json: str
    dataset_fingerprint: str
    registry_fingerprint: str
    idempotency_key: str
    active_action_id: str
    graph_thread_id: str
    last_experiment_id: str
    last_execution_status: str
    last_session_version: int
    remaining_execution_budget: int
    session_lifecycle_status: str
    interpretation_json: str
    scientific_interpretation_json: str
    scientific_interpretation_packet_json: str
    strategy_attempts_json: str
    active_hypothesis_ids: list[str]
    interpretation_packet_json: str
    interpretation_attempts_json: str
    planning_trace_json: str
    final_synthesis_trace_json: str
    stop_reason: str
    error: str


class AdaptiveResearchRuntime(TypedDict):
    """Non-checkpointed run dependencies; callers must supply them again on resume."""

    execution_context: ExecutionContext


class InterpretationError(RuntimeError):
    """The structured interpreter returned invalid or ungrounded output."""


class _LLMInterpretationAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    evidence_ref: str
    assessment: Literal["supports", "contradicts", "inconclusive"]
    rationale: str = Field(min_length=10, max_length=1000)


class _LLMInterpretationFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim: str = Field(min_length=1, max_length=1000)
    evidence_refs: list[str] = Field(min_length=1, max_length=10)
    metrics: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list, max_length=10)
    nature: Literal["direct_observation", "qualified_interpretation"]


class _LLMInterpretationUncertainty(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)
    why_unresolved: str = Field(min_length=1, max_length=500)
    evidence_refs: list[str] = Field(default_factory=list, max_length=10)
    experiment_type: str = Field(min_length=1, max_length=100)


class _LLMHypothesisReview(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    hypothesis_id: str = Field(min_length=1, max_length=128)
    assessment: (
        Literal[
            "untested",
            "provisionally_supported",
            "mixed",
            "provisionally_contradicted",
            "inconclusive",
        ]
        | None
    ) = None
    rationale: str | None = Field(default=None, max_length=500)
    evidence_refs: list[str] = Field(default_factory=list, max_length=10)
    unassessed_reason: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def has_assessment_or_reason(self) -> _LLMHypothesisReview:
        if self.unassessed_reason:
            if self.assessment not in {None, "untested"} or self.evidence_refs:
                raise ValueError(
                    "an unassessed hypothesis may only use assessment='untested' and no evidence refs"
                )
            return self
        if self.assessment is None:
            raise ValueError("hypothesis review must contain an assessment or unassessed_reason")
        if not self.rationale:
            raise ValueError("an assessed hypothesis requires a rationale")
        return self


class _LLMFollowUpCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    research_question: str = Field(min_length=10, max_length=500)
    uncertainty_addressed: str = Field(
        min_length=1,
        max_length=500,
        description="Copy the exact question from remaining_uncertainties that this candidate addresses.",
    )
    scientific_rationale: str = Field(min_length=1, max_length=500)
    hypothesis_id: str | None = None
    data_scope: Literal["available_dataset", "requires_additional_data"]
    required_data: list[str] = Field(
        min_length=1,
        max_length=10,
        description="List dataset resource names or columns required by the experiment.",
    )
    evidence_refs: list[str] = Field(min_length=1, max_length=10)


class _LLMBlockedFollowUp(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    research_question: str = Field(min_length=10, max_length=500)
    reason: str = Field(min_length=1, max_length=500)
    missing_prerequisites: list[str] = Field(min_length=1, max_length=10)
    evidence_refs: list[str] = Field(default_factory=list, max_length=10)


class LLMResearchInterpretation(BaseModel):
    """Compact model-facing interpretation; canonical records are built after validation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Literal["continue", "revise", "stop"]
    rationale: str = Field(min_length=10, max_length=1000)
    evidence_refs: list[str] = Field(min_length=1, max_length=20)
    evidence_assessments: list[_LLMInterpretationAssessment] = Field(min_length=1, max_length=20)
    established_findings: list[_LLMInterpretationFinding] = Field(max_length=10)
    remaining_uncertainties: list[_LLMInterpretationUncertainty] = Field(max_length=10)
    hypothesis_reviews: list[_LLMHypothesisReview] = Field(
        min_length=1,
        max_length=20,
        description="One entry per active hypothesis: assessment with rationale and evidence, or explicit unassessed_reason.",
    )
    follow_up_candidates: list[_LLMFollowUpCandidate] = Field(max_length=3)
    blocked_follow_ups: list[_LLMBlockedFollowUp] = Field(default_factory=list, max_length=10)
    next_research_question: str = Field(min_length=10, max_length=500)
    next_context: str = Field(min_length=1, max_length=1000)
    continuation_rationale: str = Field(min_length=1, max_length=500)
    insufficient_evidence: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def continuation_is_actionable(self) -> LLMResearchInterpretation:
        if self.decision == "continue":
            if not self.remaining_uncertainties or not self.follow_up_candidates:
                raise ValueError(
                    "continue requires an unresolved uncertainty and a typed follow-up candidate"
                )
            if not self.established_findings and not self.insufficient_evidence:
                raise ValueError(
                    "continue requires a finding or an explicit insufficiency statement"
                )
            if any(item.data_scope != "available_dataset" for item in self.follow_up_candidates):
                raise ValueError("continue candidates must use available dataset resources")
        elif self.follow_up_candidates:
            raise ValueError(
                "non-continuation decisions must not include executable follow-up candidates"
            )
        return self


class LLM2AFinding(BaseModel):
    """Compact interpretation claim grounded by evidence and metric references."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim: str = Field(min_length=1, max_length=1000)
    evidence_refs: list[str] = Field(min_length=1, max_length=10)
    metric_refs: list[str] = Field(default_factory=list, max_length=10)
    limitations: list[str] = Field(default_factory=list, max_length=10)
    nature: Literal["direct_observation", "qualified_interpretation"]


class LLM2AHypothesisAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    hypothesis_id: str = Field(min_length=1, max_length=128)
    assessment: Literal[
        "untested", "provisionally_supported", "mixed", "provisionally_contradicted", "inconclusive"
    ]
    rationale: str = Field(min_length=1, max_length=800)
    evidence_refs: list[str] = Field(default_factory=list, max_length=10)


class LLM2AUncertainty(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)
    why_unresolved: str = Field(min_length=1, max_length=500)
    evidence_refs: list[str] = Field(default_factory=list, max_length=10)


class LLM2AScientificInterpretation(BaseModel):
    """Provider-facing scientific assessment; contains no research decision fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    hypothesis_assessments: list[LLM2AHypothesisAssessment] = Field(min_length=1, max_length=20)
    findings: list[LLM2AFinding] = Field(default_factory=list, max_length=10)
    uncertainties: list[LLM2AUncertainty] = Field(default_factory=list, max_length=10)
    limitations: list[str] = Field(min_length=1, max_length=20)


class LLM2BResearchStrategyDecision(BaseModel):
    """Provider-facing next-direction choice, without executable methodology."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    decision: Literal["continue", "stop"]
    next_question: str | None = Field(default=None, min_length=10, max_length=1000)
    motivating_uncertainty_refs: list[str] = Field(default_factory=list, max_length=10)
    motivating_evidence_refs: list[str] = Field(default_factory=list, max_length=10)
    relevant_limitation_refs: list[str] = Field(default_factory=list, max_length=10)
    relevant_capability_refs: list[str] = Field(default_factory=list, max_length=6)
    required_available_resource_refs: list[str] = Field(default_factory=list, max_length=20)
    expected_information: str = Field(min_length=1, max_length=800)
    decision_rationale: str = Field(min_length=10, max_length=1000)

    @model_validator(mode="after")
    def decision_fields_are_consistent(self) -> LLM2BResearchStrategyDecision:
        if self.decision == "continue":
            if not self.next_question or not self.motivating_uncertainty_refs:
                raise ValueError("continue requires a focused question and motivating uncertainty")
            if not self.motivating_evidence_refs:
                raise ValueError("continue requires evidence references")
            if not self.relevant_capability_refs or not self.required_available_resource_refs:
                raise ValueError("continue requires available capability and resource references")
        elif self.next_question is not None or self.required_available_resource_refs:
            raise ValueError("stop must not contain an executable follow-up question or resources")
        return self


_INTERPRETATION_SYSTEM = """ROLE: Evidence-grounded quantitative research analyst.
Use only the supplied persisted metrics and evidence. Mean IC, rank IC, correlation, and execution
success are descriptive; do not call them statistically significant without an explicit persisted
p-value or confidence interval. Do not infer causality, robustness, out-of-sample performance,
absence of leakage, or economic viability unless tested. Cite only supplied E# references.
Continue only when a specific uncertainty can be reduced with available data. If a required source
is absent from dataset_metadata.available_sources or columns, stop and request it. A follow-up is a
scientific question, never a fabricated operation or dataset. Every active
hypothesis needs an evidence-based assessment or an explicit reason it remains unassessed."""

_FINAL_SYNTHESIS_SYSTEM = f"""ROLE: Quantitative research reviewer.
{QUANTITATIVE_RESEARCH_METHOD}
Write a final research report
only from the persisted session packet. Review the full trajectory, original hypothesis and
revisions, experiments in order, quantitative findings, supporting and contradictory evidence,
statistical limits, remaining uncertainty, and the actual stopping reason. Do not treat a fallback
report as model synthesis.
Preserve the original hypothesis and all revisions, describe experiments in chronological order,
and distinguish recorded quantitative results, your interpretations, and the final assessment.
In summary, cover the research question and original hypothesis, executed experiments only,
important numerical findings, positive and negative evidence, unresolved limitations, and justified
future work. The verdict must be defensible from persisted evidence.
The human message provides an invocation-local evidence catalog (E1, E2, etc.). Cite only those
references in the schema's evidence_refs fields. The application resolves them to persisted IDs
and rejects unknown references. Do not cite experiment, dataset, action, decision, or artifact IDs.
Do not infer profitability or real-market validity from synthetic data or successful execution.
Distinguish statistical evidence from economic viability; use not_evaluated when no suitable
cost/economic analysis is recorded. Cite only supplied invocation-local evidence references. Use inconclusive when the
persisted evidence does not justify a stronger verdict. State the actual stopping reason and the
most important limitations and uncertainty. Mean IC, rank IC, correlation, and successful execution
alone do not establish statistical significance. Use significance language only when persisted
results contain an explicit inferential result, and report its value accurately."""


def _request_fingerprint(state: AdaptiveResearchInput) -> str:
    payload = {
        "session_id": state["session_id"],
        "objective": state["objective"],
        "context": state["context"],
        "hypothesis_ids": state["hypothesis_ids"],
        "assumptions": state.get("assumptions", []),
        "max_iterations": state["max_iterations"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _session_snapshot(service: ResearchRequestService, session_id: str) -> ResearchSessionRecord:
    return service.lifecycle.validate_session(session_id)


def _planning_context(
    base_context: str,
    session: ResearchSessionRecord,
    interpretation_json: str | None,
    active_hypothesis_ids: list[str],
) -> str:
    """Include bounded valid JSON while retaining the latest outcome and its evidence."""
    latest = session.experiments[-1] if session.experiments else None
    current_evidence_ids = set(latest.evidence_ids) if latest is not None else set()
    selected_experiments = list(session.experiments[-8:])
    selected_evidence = [
        item for item in session.evidence if item.evidence_id in current_evidence_ids
    ]
    selected_evidence_ids = {item.evidence_id for item in selected_evidence}
    for item in session.evidence[-16:]:
        if item.evidence_id not in selected_evidence_ids:
            selected_evidence.append(item)
            selected_evidence_ids.add(item.evidence_id)

    active_hypotheses = [
        hypothesis.model_dump(mode="json")
        for hypothesis in session.hypotheses
        if hypothesis.hypothesis_id in active_hypothesis_ids
    ]
    prior_decisions = [
        item
        for item in session.decisions[-3:]
        if not (
            not item.evidence_ids
            and not item.evidence_assessments
            and "accepted the caller's request" in item.rationale.casefold()
        )
    ]
    instruction = (
        "Use these persisted results to design a substantively informed next plan. "
        "Do not repeat an unchanged plan merely because the previous execution succeeded."
    )
    wrapper_length = len("\n<persisted_research_context_json>\n</persisted_research_context_json>")
    # The composer adds trusted capability and dataset contracts after this packet. Keep this
    # packet compact enough to leave room for those contracts and the stage-specific instructions.
    max_total_chars = 12000

    while True:
        context = {
            "session_objective": session.objective,
            "hypothesis_lineage": [
                {
                    "hypothesis_id": item.hypothesis_id,
                    "parent_hypothesis_id": item.parent_hypothesis_id,
                    "revision_number": item.revision_number,
                    "statement": item.statement,
                    "status": item.status,
                }
                for item in session.hypotheses
            ],
            "active_hypotheses": active_hypotheses,
            "persisted_experiments": [
                {
                    "experiment_id": experiment.experiment_id,
                    "objective": experiment.objective,
                    "plan": {
                        "research_question": experiment.plan.research_question,
                        "steps": [
                            {
                                "step_id": step.step_id,
                                "operation": step.operation,
                                "inputs": step.inputs,
                                "depends_on": step.depends_on,
                            }
                            for step in experiment.plan.steps
                        ],
                    },
                    "status": experiment.execution_status,
                    "failure_details": experiment.failure_details,
                    "input_dataset_ids": experiment.input_dataset_ids,
                    "evidence_ids": experiment.evidence_ids,
                }
                for experiment in selected_experiments
            ],
            "persisted_evidence": [
                {
                    "evidence_id": item.evidence_id,
                    "evidence_type": item.evidence_type,
                    "stance": item.stance,
                    # Metrics contain the executor's bounded quantitative output summary.
                    # Avoid duplicating that packet with the full result payload when both
                    # are present; retain result as the fallback for legacy evidence records.
                    "result": item.result if not item.metrics else None,
                    "metrics": item.metrics,
                    "interpretation": item.interpretation,
                    "limitations": item.limitations,
                    "uncertainty": item.uncertainty,
                }
                for item in selected_evidence
            ],
            # Decision records retain full snapshots for audit. The planner needs the
            # decision trace and cited evidence, not those duplicated prompt packets.
            "prior_decisions": [
                {
                    "decision": item.decision,
                    "rationale": item.rationale,
                    "evidence_ids": item.evidence_ids,
                    "evidence_assessments": [
                        assessment.model_dump(mode="json")
                        for assessment in item.evidence_assessments
                    ],
                    "next_research_question": item.next_research_question,
                    "unresolved_questions": item.unresolved_questions,
                }
                for item in prior_decisions
            ],
            "instruction": instruction,
        }
        planning_references = _evidence_reference_map(
            {item.evidence_id for item in session.evidence}
        )
        model_context = _model_evidence_packet(
            context, planning_references, preserve_hypothesis_ids=True
        )
        encoded = json.dumps(model_context, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if len(base_context) + wrapper_length + len(encoded) <= max_total_chars:
            return (
                f"{base_context}\n<persisted_research_context_json>\n{encoded}\n"
                "</persisted_research_context_json>"
            )

        # Remove only older, nonessential history. The latest experiment and its linked
        # evidence (including failure details) are never dropped or cut mid-JSON.
        if len(selected_experiments) > 1:
            selected_experiments.pop(0)
            continue
        removable = next(
            (
                index
                for index, item in enumerate(selected_evidence)
                if item.evidence_id not in current_evidence_ids
            ),
            None,
        )
        if removable is not None:
            selected_evidence.pop(removable)
            continue
        raise ValueError(
            "objective context and current persisted outcome exceed the planning context limit"
        )


def _interpretation_prompt_template() -> Any:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                _INTERPRETATION_SYSTEM
                + " Return one hypothesis_reviews entry per active hypothesis ID, with either an assessment, concise rationale, and at least one allowed evidence_ref, or assessment=null with explicit unassessed_reason. Never leave evidence_refs empty for an assessment. A continue response also requires a structured finding or explicit insufficiency, an unresolved uncertainty, and an evidence-linked typed candidate. Set uncertainty_addressed to exactly one question from remaining_uncertainties. Mark each candidate data_scope accurately. Continue candidates must use available_dataset and list only exact resource names or columns from dataset_metadata; if extra data is needed, choose stop, add a blocked_follow_up with the missing prerequisite, and request it in next_context. If the available dataset is synthetic and a proposed question asks for real-world data, mark it blocked and request that source. Do not include a candidate for stop or revise.",
            ),
            (
                "human",
                "Return only the required structured fields. On repair, follow repair_feedback.instruction "
                "even when it requires replacing a previously valid field; preserve other valid content.\n\n"
                "Persisted outcome packet:\n{outcome_packet}",
            ),
        ]
    )


def _evidence_reference_map(evidence_ids: set[str]) -> dict[str, str]:
    """Give persisted evidence IDs short unique names for one model invocation."""
    return {
        f"E{index}": evidence_id for index, evidence_id in enumerate(sorted(evidence_ids), start=1)
    }


def _flatten_numeric_metrics(value: Any, prefix: str = "") -> dict[str, int | float]:
    """Expose persisted numeric leaves as exact, citeable metric ports."""
    flattened: dict[str, int | float] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten_numeric_metrics(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            path = f"{prefix}.{index}" if prefix else str(index)
            flattened.update(_flatten_numeric_metrics(child, path))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        flattened[prefix] = value
    return flattened


def _citation_reference_schema(
    model: type[BaseModel], allowed_refs: set[str] | None = None
) -> dict[str, Any]:
    """Rename model-facing citation fields to typed, invocation-local reference fields."""
    schema = model.model_json_schema()

    def rename_property(container: dict[str, Any], old: str, new: str) -> None:
        properties = container.get("properties", {})
        if old not in properties or new in properties:
            raise ValueError(f"invalid citation schema field mapping {old!r} to {new!r}")
        field_schema = properties.pop(old)
        field_schema["description"] = (
            "Invocation-local evidence reference from the supplied catalog, such as E1. "
            "Do not use experiment, dataset, artifact, or hypothesis identifiers."
        )
        field_schema["pattern"] = r"^E[1-9][0-9]*$"
        field_schema["pattern"] = r"^E[1-9][0-9]*$"
        if isinstance(field_schema.get("items"), dict):
            field_schema["items"]["pattern"] = r"^E[1-9][0-9]*$"
            if allowed_refs is not None:
                field_schema["items"]["enum"] = sorted(allowed_refs)
        elif allowed_refs is not None:
            field_schema["enum"] = sorted(allowed_refs)
        properties[new] = field_schema
        required = container.get("required", [])
        if old in required:
            required[required.index(old)] = new

    definitions = schema.get("$defs", {})
    if model is ResearchInterpretation:
        rename_property(schema, "evidence_ids", "evidence_refs")
        rename_property(definitions["EvidenceAssessment"], "evidence_id", "evidence_ref")
        rename_property(definitions["HypothesisRevisionProposal"], "evidence_ids", "evidence_refs")
        for name in (
            "InterpretationFinding",
            "InterpretationUncertainty",
            "InterpretationAssumption",
            "FollowUpCandidate",
            "HypothesisAssessmentProposal",
        ):
            if name in definitions and "evidence_ids" in definitions[name].get("properties", {}):
                rename_property(definitions[name], "evidence_ids", "evidence_refs")
    elif model is ResearchFinalSynthesis:
        rename_property(schema, "evidence_ids", "evidence_refs")
        rename_property(schema, "supporting_evidence_ids", "supporting_evidence_refs")
        rename_property(schema, "contradicting_evidence_ids", "contradicting_evidence_refs")
    else:
        raise TypeError(f"unsupported citation schema model: {model.__name__}")
    return schema


def _resolve_evidence_refs(refs: list[str], reference_map: dict[str, str]) -> list[str]:
    if len(refs) != len(set(refs)):
        raise ValueError("evidence references must be unique")
    unknown = sorted(set(refs) - set(reference_map))
    if unknown:
        raise ValueError(f"unknown invocation-local evidence references: {unknown}")
    return [reference_map[reference] for reference in refs]


def _requires_external_dataset(question: str) -> bool:
    """Recognize explicit source-scope claims that cannot be answered by synthetic data."""
    text = " ".join(question.casefold().replace("_", " ").split())
    return any(
        marker in text
        for marker in (
            "real-world",
            "real world",
            "actual securities",
            "real market",
            "market dataset",
            "external dataset",
            "another universe",
        )
    )


def _normalize_llm_interpretation(
    value: Any,
    *,
    reference_map: dict[str, str],
    active_hypothesis_ids: set[str],
    available_data: set[str] | None = None,
    dataset_is_synthetic: bool = False,
) -> ResearchInterpretation:
    """Convert the compact model contract into the existing persisted graph record."""
    if isinstance(value, ResearchInterpretation):
        return _resolve_interpretation_refs(value, reference_map)
    compact = LLMResearchInterpretation.model_validate(value)
    reviews = compact.hypothesis_reviews
    assessments = [item for item in reviews if item.assessment is not None]
    unassessed = [item for item in reviews if item.assessment is None]
    covered = [item.hypothesis_id for item in reviews]
    if len(covered) != len(set(covered)) or set(covered) != active_hypothesis_ids:
        raise ValueError(
            "each active hypothesis must have exactly one assessment or explicit unassessed reason"
        )

    def resolve(refs: list[str]) -> list[str]:
        return _resolve_evidence_refs(refs, reference_map)

    if not set(compact.evidence_refs).issubset(reference_map):
        raise ValueError("interpretation cites unknown invocation-local evidence")
    if not all(
        set(item.evidence_refs).issubset(reference_map)
        for item in (
            *compact.established_findings,
            *compact.remaining_uncertainties,
            *compact.follow_up_candidates,
            *compact.blocked_follow_ups,
        )
    ):
        raise ValueError("interpretation sub-record cites unknown invocation-local evidence")
    uncertainty_names = {item.question for item in compact.remaining_uncertainties}

    def link_uncertainty(candidate_text: str) -> str:
        if candidate_text in uncertainty_names:
            return candidate_text

        def terms(value: str) -> set[str]:
            words = set(re.findall(r"[a-z]{4,}", value.casefold().replace("-", " ")))
            normalized = set()
            for word in words:
                if word in {"dependency", "dependent"}:
                    word = "depend"
                elif word in {"persistence", "persistent", "persists"}:
                    word = "persist"
                normalized.add(word.rstrip("s"))
            return normalized

        candidate_terms = terms(candidate_text)
        matches = [
            (len(candidate_terms & terms(question)), question) for question in uncertainty_names
        ]
        if not matches:
            raise ValueError("follow-up has no declared unresolved question to address")
        best = max(score for score, _ in matches)
        winners = [question for score, question in matches if score == best and score > 0]
        if len(winners) != 1:
            raise ValueError("follow-up does not uniquely match a declared unresolved question")
        return winners[0]

    candidate_uncertainties = {
        item.research_question: link_uncertainty(item.uncertainty_addressed)
        for item in compact.follow_up_candidates
    }
    missing = sorted(
        {
            value
            for item in compact.follow_up_candidates
            for value in item.required_data
            if available_data is not None and value not in available_data
        }
    )
    if dataset_is_synthetic and any(
        _requires_external_dataset(item.research_question) for item in compact.follow_up_candidates
    ):
        raise ValueError(
            "invalid follow-up: it asks for real-world/external data, but only synthetic data is available. "
            "Do not preserve this candidate or continue. Replace it with decision='stop', no candidate, "
            "a blocked_follow_up naming the missing real-world dataset, and next_context requesting that data."
        )
    if missing:
        raise ValueError(f"follow-up requires unavailable dataset resources/columns: {missing}")

    findings = [
        InterpretationFinding(
            claim=item.claim,
            evidence_ids=resolve(item.evidence_refs),
            metrics=item.metrics,
            limitations=item.limitations,
            nature=(
                "qualified_interpretation"
                if item.nature == "direct_observation"
                and (
                    not item.metrics
                    or item.claim
                    not in {
                        f"Persisted metric {name} = {json.dumps(metric_value, sort_keys=True, allow_nan=False)}."
                        for name, metric_value in item.metrics.items()
                    }
                )
                else item.nature
            ),
        )
        for item in compact.established_findings
    ]
    uncertainties = [
        InterpretationUncertainty(
            question=item.question,
            why_unresolved=item.why_unresolved,
            evidence_ids=resolve(item.evidence_refs),
            experiment_type=item.experiment_type,
        )
        for item in compact.remaining_uncertainties
    ]
    hypothesis_proposals = [
        HypothesisAssessmentProposal(
            hypothesis_id=item.hypothesis_id,
            assessment=item.assessment,
            rationale=item.rationale,
            evidence_ids=resolve(item.evidence_refs),
        )
        for item in assessments
        if item.unassessed_reason is None
    ]
    unassessed_proposals = [
        InterpretationUnassessedHypothesis(
            hypothesis_id=item.hypothesis_id,
            reason=item.unassessed_reason or item.rationale or "No assessment was supplied.",
        )
        for item in reviews
        if item.unassessed_reason is not None
    ]
    candidates = [
        FollowUpCandidate(
            candidate_id=f"followup-{hashlib.sha256(item.research_question.encode('utf-8')).hexdigest()[:20]}",
            research_question=item.research_question,
            hypothesis_id=item.hypothesis_id,
            uncertainty_addressed=candidate_uncertainties[item.research_question],
            scientific_rationale=item.scientific_rationale,
            expected_information_value="uncertain",
            required_data=item.required_data,
            evidence_ids=resolve(item.evidence_refs),
        )
        for item in compact.follow_up_candidates
    ]
    blocked = [
        BlockedFollowUp(
            research_question=item.research_question,
            reason=item.reason,
            missing_prerequisites=item.missing_prerequisites,
        )
        for item in compact.blocked_follow_ups
    ]
    return ResearchInterpretation(
        decision=compact.decision,
        rationale=compact.rationale,
        evidence_ids=resolve(compact.evidence_refs),
        unresolved_questions=[item.question for item in uncertainties],
        next_research_question=compact.next_research_question,
        next_context=compact.next_context,
        evidence_assessments=[
            EvidenceAssessment(
                evidence_id=reference_map[item.evidence_ref],
                assessment=item.assessment,
                rationale=item.rationale,
            )
            for item in compact.evidence_assessments
        ],
        established_findings=findings,
        remaining_uncertainties=uncertainties,
        hypothesis_assessments=hypothesis_proposals,
        unassessed_hypotheses=unassessed_proposals,
        follow_up_candidates=candidates,
        blocked_follow_ups=blocked,
        continuation_rationale=compact.continuation_rationale,
    )


def _model_evidence_packet(
    value: Any,
    reference_map: dict[str, str],
    *,
    preserve_hypothesis_ids: bool = False,
) -> Any:
    """Replace persisted evidence IDs in prompt data with invocation-local labels."""
    reverse = {evidence_id: reference for reference, evidence_id in reference_map.items()}
    non_evidence_identifiers = {
        "experiment_id",
        "originating_experiment_id",
        "plan_id",
        "decision_id",
        "action_id",
        "artifact_id",
        "dataset_id",
        "dataset_ids",
        "persisted_evidence_ids",
    }
    if not preserve_hypothesis_ids:
        non_evidence_identifiers.update({"hypothesis_id", "hypothesis_ids"})
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in non_evidence_identifiers:
                continue
            if key == "evidence_id" and isinstance(item, str):
                if item not in reverse:
                    raise ValueError("prompt packet contains an unmapped evidence identifier")
                result["evidence_ref"] = reverse[item]
            elif key.endswith("evidence_ids") and isinstance(item, list):
                reference_key = key.removesuffix("_ids") + "_refs"
                result[reference_key] = [reverse.get(entry, "INVALID_REFERENCE") for entry in item]
            elif key in {"allowed_ids", "received_ids"} and isinstance(item, list):
                result[key.removesuffix("_ids") + "_refs"] = [
                    reverse.get(entry, "INVALID_REFERENCE") for entry in item
                ]
            else:
                result[key] = _model_evidence_packet(
                    item, reference_map, preserve_hypothesis_ids=preserve_hypothesis_ids
                )
        return result
    if isinstance(value, list):
        return [
            _model_evidence_packet(
                item, reference_map, preserve_hypothesis_ids=preserve_hypothesis_ids
            )
            for item in value
        ]
    return value


def _evidence_catalog(
    evidence: list[dict[str, Any]], reference_map: dict[str, str]
) -> list[dict[str, Any]]:
    reverse = {evidence_id: reference for reference, evidence_id in reference_map.items()}
    return [
        {
            "evidence_ref": reverse[item["evidence_id"]],
            **{key: value for key, value in item.items() if key != "evidence_id"},
        }
        for item in evidence
        if item.get("evidence_id") in reverse
    ]


def _resolve_interpretation_refs(parsed: Any, reference_map: dict[str, str]) -> Any:
    if isinstance(parsed, ResearchInterpretation):
        return parsed.model_copy(
            update={
                "evidence_ids": _resolve_evidence_refs(parsed.evidence_ids, reference_map)
                if set(parsed.evidence_ids).issubset(reference_map)
                else parsed.evidence_ids,
                "evidence_assessments": [
                    item.model_copy(
                        update={
                            "evidence_id": reference_map[item.evidence_id]
                            if item.evidence_id in reference_map
                            else item.evidence_id
                        }
                    )
                    for item in parsed.evidence_assessments
                ],
                "hypothesis_revision": (
                    parsed.hypothesis_revision.model_copy(
                        update={
                            "evidence_ids": _resolve_evidence_refs(
                                parsed.hypothesis_revision.evidence_ids, reference_map
                            )
                            if set(parsed.hypothesis_revision.evidence_ids).issubset(reference_map)
                            else parsed.hypothesis_revision.evidence_ids
                        }
                    )
                    if parsed.hypothesis_revision
                    else None
                ),
                "established_findings": [
                    item.model_copy(
                        update={
                            "evidence_ids": _resolve_evidence_refs(item.evidence_ids, reference_map)
                        }
                    )
                    for item in parsed.established_findings
                ],
                "remaining_uncertainties": [
                    item.model_copy(
                        update={
                            "evidence_ids": _resolve_evidence_refs(item.evidence_ids, reference_map)
                        }
                    )
                    for item in parsed.remaining_uncertainties
                ],
                "hypothesis_assessments": [
                    item.model_copy(
                        update={
                            "evidence_ids": _resolve_evidence_refs(item.evidence_ids, reference_map)
                        }
                    )
                    for item in parsed.hypothesis_assessments
                ],
                "assumptions": [
                    item.model_copy(
                        update={
                            "evidence_ids": _resolve_evidence_refs(item.evidence_ids, reference_map)
                        }
                    )
                    for item in parsed.assumptions
                ],
                "follow_up_candidates": [
                    item.model_copy(
                        update={
                            "evidence_ids": _resolve_evidence_refs(item.evidence_ids, reference_map)
                        }
                    )
                    for item in parsed.follow_up_candidates
                ],
            }
        )
    if not isinstance(parsed, dict) or "evidence_refs" not in parsed:
        raise ValueError("model interpretation must return evidence_refs")
    normalized = dict(parsed)
    normalized["evidence_ids"] = _resolve_evidence_refs(
        normalized.pop("evidence_refs"), reference_map
    )
    assessments = []
    for assessment in normalized.get("evidence_assessments", []):
        assessment = dict(assessment)
        if "evidence_ref" not in assessment:
            raise ValueError("each evidence assessment must return evidence_ref")
        resolved = _resolve_evidence_refs([assessment.pop("evidence_ref")], reference_map)
        assessment["evidence_id"] = resolved[0]
        assessments.append(assessment)
    normalized["evidence_assessments"] = assessments
    for field_name in (
        "established_findings",
        "remaining_uncertainties",
        "hypothesis_assessments",
        "assumptions",
        "follow_up_candidates",
    ):
        items = []
        for item in normalized.get(field_name, []):
            item = dict(item)
            if "evidence_refs" in item:
                item["evidence_ids"] = _resolve_evidence_refs(
                    item.pop("evidence_refs"), reference_map
                )
            items.append(item)
        normalized[field_name] = items
    revision = normalized.get("hypothesis_revision")
    if revision is not None:
        revision = dict(revision)
        if "evidence_refs" not in revision:
            raise ValueError("hypothesis revision must return evidence_refs")
        revision["evidence_ids"] = _resolve_evidence_refs(
            revision.pop("evidence_refs"), reference_map
        )
        normalized["hypothesis_revision"] = revision
    return normalized


def _validate_interpretation_intelligence(
    interpretation: ResearchInterpretation,
    *,
    current_evidence: list[dict[str, Any]],
    known_hypothesis_ids: set[str],
) -> list[str]:
    """Check structured claims against persisted evidence without judging prose truth."""
    allowed = {item["evidence_id"]: item for item in current_evidence}
    errors: list[str] = []

    def metric_values(value: Any, name: str) -> list[Any]:
        """Find a named metric in persisted flat or per-step result mappings."""
        if not isinstance(value, Mapping):
            return []
        if "." in name:
            resolved = metric_value_at_path(value, name)
            return [] if resolved is None else [resolved]
        found = [value[name]] if name in value else []
        for child in value.values():
            if isinstance(child, Mapping):
                found.extend(metric_values(child, name))
        return found

    for finding in interpretation.established_findings:
        if not set(finding.evidence_ids).issubset(allowed):
            errors.append(
                f"finding {finding.claim!r} cites evidence outside the current experiment"
            )
            continue
        for metric_name, metric_value in finding.metrics.items():
            if not any(
                metric_value in metric_values(allowed[evidence_id].get("metrics", {}), metric_name)
                for evidence_id in finding.evidence_ids
            ):
                errors.append(
                    f"finding metric {metric_name!r} is absent or differs from cited persisted metrics"
                )
    for uncertainty in interpretation.remaining_uncertainties:
        if not set(uncertainty.evidence_ids).issubset(allowed):
            errors.append(f"uncertainty {uncertainty.question!r} cites unknown current evidence")
    for assumption in interpretation.assumptions:
        if not set(assumption.evidence_ids).issubset(allowed):
            errors.append(f"assumption {assumption.assumption_id!r} cites unknown current evidence")
        if assumption.status != "untested" and not assumption.evidence_ids:
            errors.append(f"tested assumption {assumption.assumption_id!r} requires evidence")
    for update in interpretation.hypothesis_assessments:
        if update.hypothesis_id not in known_hypothesis_ids:
            errors.append(f"unknown hypothesis ID {update.hypothesis_id!r}")
        if not set(update.evidence_ids).issubset(allowed):
            errors.append(
                f"hypothesis assessment for {update.hypothesis_id!r} cites unknown evidence"
            )
        if update.assessment != "untested" and not update.evidence_ids:
            errors.append(f"hypothesis assessment {update.hypothesis_id!r} requires evidence")
    for unassessed in interpretation.unassessed_hypotheses:
        if unassessed.hypothesis_id not in known_hypothesis_ids:
            errors.append(f"unassessed hypothesis {unassessed.hypothesis_id!r} is unknown")
    for candidate in interpretation.follow_up_candidates:
        if candidate.hypothesis_id and candidate.hypothesis_id not in known_hypothesis_ids:
            errors.append(f"candidate {candidate.candidate_id!r} references unknown hypothesis")
        if not set(candidate.evidence_ids).issubset(allowed):
            errors.append(f"candidate {candidate.candidate_id!r} cites unknown current evidence")
    return errors


def _qualify_grounded_metric_paraphrases(
    parsed: Any,
    *,
    reference_map: dict[str, str],
    current_evidence: list[dict[str, Any]],
) -> Any:
    """Keep grounded paraphrases as interpretations instead of rejecting the whole response.

    A direct observation must use the exact persisted metric literal. When a model marks a
    paraphrase as direct observation, downgrade only if every citation and every named metric
    value can be matched to the cited current evidence. The claim text is retained unchanged;
    fabricated IDs or values still fail the normal schema/evidence validation path.
    """
    if not isinstance(parsed, dict):
        return parsed
    findings = parsed.get("established_findings")
    if not isinstance(findings, list):
        return parsed
    evidence_by_id = {item.get("evidence_id"): item for item in current_evidence}
    normalized = dict(parsed)
    normalized_findings = []
    for item in findings:
        if not isinstance(item, dict):
            normalized_findings.append(item)
            continue
        finding = dict(item)
        metrics = finding.get("metrics")
        metric_values = metrics if isinstance(metrics, dict) else {}
        references = finding.get("evidence_refs", finding.get("evidence_ids", []))
        cited_ids = (
            [reference_map.get(ref) for ref in references] if isinstance(references, list) else []
        )
        exact_claims = {
            f"Persisted metric {name} = {json.dumps(value, sort_keys=True, allow_nan=False)}."
            for name, value in metric_values.items()
        }
        is_exact = finding.get("claim") in exact_claims
        grounded = bool(cited_ids) and all(
            evidence_id in evidence_by_id
            and all(
                name in evidence_by_id[evidence_id].get("metrics", {})
                and evidence_by_id[evidence_id]["metrics"][name] == value
                for name, value in metric_values.items()
            )
            for evidence_id in cited_ids
        )
        if finding.get("nature") == "direct_observation" and not is_exact and grounded:
            finding["nature"] = "qualified_interpretation"
        normalized_findings.append(finding)
    normalized["established_findings"] = normalized_findings
    return normalized


def _inherit_interpretation_level_citations(parsed: Any) -> Any:
    """Fill omitted nested assessment refs only from the response's own top-level citations."""
    if not isinstance(parsed, dict):
        return parsed
    top_level_refs = parsed.get("evidence_refs", parsed.get("evidence_ids", []))
    if not isinstance(top_level_refs, list) or not top_level_refs:
        return parsed
    assessments = parsed.get("hypothesis_assessments")
    if not isinstance(assessments, list):
        return parsed
    normalized = dict(parsed)
    updated_assessments = []
    for item in assessments:
        if not isinstance(item, dict):
            updated_assessments.append(item)
            continue
        assessment = dict(item)
        refs_key = "evidence_refs" if "evidence_refs" in parsed else "evidence_ids"
        if assessment.get("assessment") != "untested" and not assessment.get(refs_key):
            assessment[refs_key] = list(top_level_refs)
        updated_assessments.append(assessment)
    normalized["hypothesis_assessments"] = updated_assessments
    return normalized


def _resolve_synthesis_refs(parsed: Any, reference_map: dict[str, str]) -> Any:
    if isinstance(parsed, ResearchFinalSynthesis):
        return parsed.model_copy(
            update={
                name: _resolve_evidence_refs(getattr(parsed, name), reference_map)
                if set(getattr(parsed, name)).issubset(reference_map)
                else getattr(parsed, name)
                for name in (
                    "evidence_ids",
                    "supporting_evidence_ids",
                    "contradicting_evidence_ids",
                )
            }
        )
    if not isinstance(parsed, dict) or "evidence_refs" not in parsed:
        raise ValueError("model synthesis must return evidence_refs")
    normalized = dict(parsed)
    for model_field, reference_field in (
        ("evidence_ids", "evidence_refs"),
        ("supporting_evidence_ids", "supporting_evidence_refs"),
        ("contradicting_evidence_ids", "contradicting_evidence_refs"),
    ):
        refs = normalized.pop(reference_field, [])
        normalized[model_field] = _resolve_evidence_refs(refs, reference_map)
    return normalized


def _interpretation_runnable(model: Any, allowed_refs: set[str] | None = None) -> tuple[Any, Any]:
    schema = LLMResearchInterpretation.model_json_schema()
    if allowed_refs is not None:
        for definition in [schema, *schema.get("$defs", {}).values()]:
            for name, field_schema in definition.get("properties", {}).items():
                if name == "evidence_refs":
                    field_schema["items"]["enum"] = sorted(allowed_refs)
                elif name == "evidence_ref":
                    field_schema["enum"] = sorted(allowed_refs)
    structured = model.with_structured_output(
        schema,
        method="json_schema",
        include_raw=True,
    )
    prompt = _interpretation_prompt_template()
    return prompt | structured, prompt


def _schema_reference_enums(schema: dict[str, Any], fields: set[str], values: list[str]) -> dict[str, Any]:
    """Constrain selected provider string fields to this invocation's trusted catalog."""
    def visit(value: Any) -> None:
        if isinstance(value, dict):
            properties = value.get("properties", {})
            for name, field_schema in properties.items():
                if name in fields:
                    if field_schema.get("type") == "array":
                        field_schema.setdefault("items", {})["enum"] = values
                    else:
                        field_schema["enum"] = values
                visit(field_schema)
            for key, child in value.items():
                if key != "properties":
                    visit(child)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(schema)
    return schema


def _groq_parsed(response: Any) -> Any:
    if isinstance(response, dict) and set(response) == {"raw", "parsed", "parsing_error"}:
        if response["parsing_error"] is not None:
            raise ValueError(str(response["parsing_error"]))
        if response["parsed"] is None:
            raise ValueError("provider returned no parsed structured output")
        response = response["parsed"]
    return response.model_dump(mode="json") if isinstance(response, BaseModel) else response


def _planning_research_state(session: ResearchSessionRecord) -> ResearchState:
    """Classify the last persisted result for prompt selection, never as scientific proof."""
    if not session.experiments:
        return "initial"
    experiment = session.experiments[-1]
    if experiment.execution_status == "failed":
        return "execution_failure"
    decisions = [item for item in session.decisions if item.origin == "interpretation"]
    if decisions:
        assessments = [item.assessment for item in decisions[-1].evidence_assessments]
        if "contradicts" in assessments:
            return "contradictory"
        if assessments and all(item == "inconclusive" for item in assessments):
            return "inconclusive"
        if "supports" in assessments:
            return "successful"
    evidence = [
        item
        for item in session.evidence
        if item.originating_experiment_id == experiment.experiment_id
    ]
    if any(item.stance == "contradicts" for item in evidence):
        return "contradictory"
    if experiment.execution_status in {"succeeded", "partial"}:
        return "successful"
    return "inconclusive"


def _stable_record_id(prefix: str, *parts: str) -> str:
    identity = "|".join(parts)
    return f"{prefix}-{uuid5(NAMESPACE_URL, f'quant-agent:{identity}').hex}"


def _record_thread_id(thread_id: str) -> str:
    """Persist a stable thread identity without storing arbitrary external thread text."""
    return f"thread-{hashlib.sha256(thread_id.encode('utf-8')).hexdigest()}"


def _record_initial_request_action(
    service: ResearchRequestService,
    state: AdaptiveResearchInput,
    thread_id: str,
    dataset_id: str,
) -> str:
    """Persist the user's initial authorization as a decision/action without fake evidence."""
    graph_thread_id = _record_thread_id(thread_id)
    request_hash = _request_fingerprint(state)
    decision_id = _stable_record_id(
        "decision", state["session_id"], graph_thread_id, "0", "user-request"
    )
    action_id = _stable_record_id("action", decision_id, "execute_plan")
    now = datetime.now(UTC)
    idempotency_key = f"adaptive:{thread_id}:{state['session_id']}:iteration:0"
    decision = ResearchDecisionRecord(
        decision_id=decision_id,
        research_session_id=state["session_id"],
        graph_thread_id=graph_thread_id,
        graph_iteration=0,
        origin="user_request",
        decision="continue",
        status="accepted",
        rationale=(
            f"Accepted the caller's request to investigate {state['objective']!r}; "
            f"request fingerprint {request_hash}."
        ),
        evidence_ids=[],
        unresolved_questions=[],
        next_research_question=state["objective"],
        next_context=(
            "Caller context fingerprint "
            f"{hashlib.sha256(state['context'].encode('utf-8')).hexdigest()}; "
            f"dataset_id={dataset_id}."
        ),
        chosen_action_id=action_id,
        proposed_at=now,
        accepted_at=now,
    )
    action = ResearchActionRecord(
        action_id=action_id,
        research_session_id=state["session_id"],
        decision_id=decision_id,
        graph_thread_id=graph_thread_id,
        graph_iteration=0,
        action_type="execute_plan",
        status="accepted",
        idempotency_key=idempotency_key,
        created_at=now,
        updated_at=now,
    )
    service.lifecycle.accept_decision_action(state["session_id"], decision, action)
    return action_id


def _record_interpretation_decision(
    service: ResearchRequestService,
    interpretation: ResearchInterpretation,
    *,
    session_id: str,
    thread_id: str,
    iteration: int,
    hypothesis_revision: HypothesisRecord | None = None,
    context_snapshot: dict[str, Any] | None = None,
    active_hypothesis_ids: list[str] | None = None,
) -> tuple[str, ResearchSessionRecord]:
    """Persist proposal then accepted routed action with deterministic identities."""
    graph_thread_id = _record_thread_id(thread_id)
    decision_id = _stable_record_id(
        "decision", session_id, graph_thread_id, str(iteration), "interpretation"
    )
    action_type = "stop" if interpretation.decision == "stop" else "execute_plan"
    action_id = _stable_record_id("action", decision_id, action_type)
    now = datetime.now(UTC)
    decision = ResearchDecisionRecord(
        decision_id=decision_id,
        research_session_id=session_id,
        graph_thread_id=graph_thread_id,
        graph_iteration=iteration,
        origin="interpretation",
        decision=interpretation.decision,
        status="proposed",
        rationale=interpretation.rationale,
        evidence_ids=interpretation.evidence_ids,
        evidence_assessments=interpretation.evidence_assessments,
        active_hypothesis_ids=list(active_hypothesis_ids or []),
        context_snapshot=context_snapshot,
        interpretation_payload=interpretation.model_dump(mode="json"),
        unresolved_questions=interpretation.unresolved_questions,
        next_research_question=interpretation.next_research_question,
        next_context=interpretation.next_context,
        proposed_at=now,
    )
    service.lifecycle.record_decision_proposal(session_id, decision)
    accepted = ResearchDecisionRecord.model_validate(
        decision.model_dump(mode="python")
        | {"status": "accepted", "chosen_action_id": action_id, "accepted_at": now}
    )
    action = ResearchActionRecord(
        action_id=action_id,
        research_session_id=session_id,
        decision_id=decision_id,
        graph_thread_id=graph_thread_id,
        graph_iteration=iteration,
        action_type=action_type,
        status="accepted",
        idempotency_key=(
            f"adaptive:{thread_id}:{session_id}:iteration:{iteration}"
            if action_type == "execute_plan"
            else None
        ),
        created_at=now,
        updated_at=now,
    )
    session = service.lifecycle.accept_decision_action(
        session_id, accepted, action, hypothesis_revision=hypothesis_revision
    )
    return action_id, session


def _plan_signature(plan: ExperimentPlan, execution_context: ExecutionContext | None = None) -> str:
    """Canonicalize DAG IDs and execution-context defaults for duplicate detection."""
    canonical_ids = {step.step_id: f"step_{index}" for index, step in enumerate(plan.steps)}
    context_defaults = {}
    if execution_context is not None:
        context_defaults = {
            "timestamp_column": execution_context.timestamp_column,
            "entity_column": execution_context.entity_column,
            "target_column": execution_context.target_column,
            "feature_columns": execution_context.feature_columns,
        }

    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            if set(value) == {"$ref"} and isinstance(value["$ref"], str):
                step_id, separator, output = value["$ref"].partition(".")
                return {"$ref": f"{canonical_ids.get(step_id, step_id)}{separator}{output}"}
            # A different RNG seed changes a realization, not the scientific
            # question or method. It therefore cannot bypass the exact-repeat
            # gate; a justified replication must cite prior evidence separately.
            return {
                key: normalize(child)
                for key, child in value.items()
                if key.casefold() not in {"seed", "random_seed", "rng_seed"}
            }
        if isinstance(value, list):
            return [normalize(child) for child in value]
        return value

    definition = {
        "dataset_id": plan.dataset_id,
        "steps": [
            {
                "operation": step.operation,
                "inputs": normalize(
                    {
                        key: value
                        for key, value in step.inputs.items()
                        if key not in context_defaults
                        or context_defaults[key] is None
                        or value != context_defaults[key]
                    }
                ),
                "depends_on": sorted(canonical_ids.get(item, item) for item in step.depends_on),
                "condition": normalize(step.condition),
            }
            for step in plan.steps
        ],
        # output_steps selects which already-computed values are returned; changing this
        # projection does not make the underlying statistical experiment distinct.
    }
    return hashlib.sha256(
        json.dumps(definition, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _build_hypothesis_revision(
    service: ResearchRequestService,
    session_id: str,
    interpretation: ResearchInterpretation,
    active_hypothesis_ids: list[str],
) -> HypothesisRecord:
    proposal = interpretation.hypothesis_revision
    if proposal is None or len(active_hypothesis_ids) != 1:
        raise InterpretationError("a hypothesis revision requires exactly one active hypothesis")
    session = service.lifecycle.get(session_id)
    parent = next(
        (item for item in session.hypotheses if item.hypothesis_id == active_hypothesis_ids[0]),
        None,
    )
    if parent is None:
        raise InterpretationError("active hypothesis is missing from persisted session")
    return HypothesisRecord(
        hypothesis_id=f"hypothesis-{uuid4().hex}",
        statement=proposal.statement,
        status="testing",
        economic_mechanism=proposal.economic_mechanism,
        prediction=proposal.prediction,
        assumptions=proposal.assumptions,
        falsification_criteria=proposal.falsification_criteria,
        horizon=proposal.horizon,
        universe=proposal.universe,
        revision_number=parent.revision_number + 1,
        parent_hypothesis_id=parent.hypothesis_id,
        revision_rationale=proposal.rationale,
        revision_evidence_ids=proposal.evidence_ids,
    )


def _final_synthesis_packet(
    session: ResearchSessionRecord,
    *,
    original_hypothesis: Any,
    stopping_reason: str,
) -> dict[str, Any]:
    """Project durable state into a compact synthesis packet, excluding audit payloads.

    Decision context snapshots retain complete prompts and planning traces for recovery/audit.
    They are intentionally not copied into another model prompt; quantitative evidence,
    experiment structure, lineage, decisions, and exact citation IDs remain available.
    """
    hypothesis_fields = (
        "hypothesis_id",
        "statement",
        "status",
        "economic_mechanism",
        "prediction",
        "assumptions",
        "falsification_criteria",
        "horizon",
        "universe",
        "revision_number",
        "parent_hypothesis_id",
        "revision_rationale",
        "revision_evidence_ids",
        "supporting_evidence_ids",
        "contradicting_evidence_ids",
    )
    experiment_records = []
    for experiment in session.experiments:
        experiment_records.append(
            {
                "experiment_id": experiment.experiment_id,
                "objective": experiment.objective,
                "execution_status": experiment.execution_status,
                "trusted_operation_ids": experiment.trusted_operation_ids,
                "plan": {
                    "research_question": experiment.plan.research_question,
                    "steps": [
                        {
                            "step_id": step.step_id,
                            "operation": step.operation,
                            "inputs": step.inputs,
                            "depends_on": step.depends_on,
                        }
                        for step in experiment.plan.steps
                    ],
                },
                "metrics": experiment.metrics,
                "failure_details": experiment.failure_details,
                "evidence_ids": experiment.evidence_ids,
            }
        )
    evidence_records = [
        {
            "evidence_id": item.evidence_id,
            "originating_experiment_id": item.originating_experiment_id,
            "evidence_type": item.evidence_type,
            "stance": item.stance,
            "result": item.result,
            "metrics": item.metrics,
            "interpretation": item.interpretation,
            "assumptions": item.assumptions,
            "limitations": item.limitations,
            "uncertainty": item.uncertainty,
            "provenance": item.provenance,
        }
        for item in session.evidence
    ]
    decision_records = [
        {
            "decision_id": item.decision_id,
            "origin": item.origin,
            "status": item.status,
            "decision": item.decision,
            "rationale": item.rationale,
            "evidence_ids": item.evidence_ids,
            "evidence_assessments": [
                assessment.model_dump(mode="json") for assessment in item.evidence_assessments
            ],
            "next_research_question": item.next_research_question,
            "unresolved_questions": item.unresolved_questions,
        }
        for item in session.decisions
    ]
    return {
        "persisted_evidence_ids": sorted(item.evidence_id for item in session.evidence),
        "objective": session.objective,
        "original_hypothesis": {
            key: getattr(original_hypothesis, key) for key in hypothesis_fields
        },
        "hypotheses_and_lineage": [
            {key: getattr(item, key) for key in hypothesis_fields} for item in session.hypotheses
        ],
        "experiments_chronological": experiment_records,
        "evidence": evidence_records,
        "decisions": decision_records,
        "stopping_reason": stopping_reason,
        "remaining_execution_budget": session.remaining_execution_budget,
    }


def _finalize_research(
    service: ResearchRequestService,
    model: Any,
    state: AdaptiveResearchState,
    *,
    reason: str,
    lifecycle_status: Literal["completed", "stopped", "failed"],
    synthesis_trace: dict[str, Any] | None = None,
    config: RunnableConfig | None = None,
    use_accepted_interpretation: bool = False,
) -> ResearchSessionRecord:
    """Synthesize from the durable record graph, then atomically persist report and terminal state."""
    if synthesis_trace is not None:
        synthesis_trace.update({"model_invoked": False, "attempts": []})
    session = _session_snapshot(service, state["session_id"])
    # The checkpoint retains full diagnostics; the persisted report has a bounded reason field.
    reason = (session.stopping_reason or reason)[:2000]
    if session.final_report is not None:
        if synthesis_trace is not None:
            synthesis_trace["status"] = "already_finalized"
        return session
    hypotheses = {item.hypothesis_id: item for item in session.hypotheses}
    original_ids = state.get("hypothesis_ids", [])
    if not original_ids or original_ids[0] not in hypotheses:
        raise ResearchLifecycleError("final synthesis requires a persisted original hypothesis")
    evidence_ids = {item.evidence_id for item in session.evidence}
    operation_ids = {
        operation
        for experiment in session.experiments
        for operation in experiment.trusted_operation_ids
    }
    outcome_packet = _final_synthesis_packet(
        session,
        original_hypothesis=hypotheses[original_ids[0]],
        stopping_reason=reason,
    )
    synthesis: ResearchFinalSynthesis
    workflow_error = state.get("error", "") if state.get("status") == "failed" else ""
    if use_accepted_interpretation:
        accepted = [
            decision
            for decision in session.decisions
            if decision.origin == "interpretation" and decision.status == "accepted"
        ]
        latest = max(accepted, key=lambda item: item.graph_iteration, default=None)
        if (
            latest is not None
            and isinstance(latest.interpretation_payload, dict)
            and (
                not session.scientific_interpretations
                or latest.graph_iteration >= session.scientific_interpretations[-1].graph_iteration
            )
        ):
            assessments = latest.evidence_assessments
            uncertainty = list(latest.unresolved_questions)
            if latest.next_research_question and latest.decision != "stop":
                uncertainty.append(
                    f"Unresolved follow-up proposed: {latest.next_research_question}"
                )
            synthesis = ResearchFinalSynthesis(
                verdict="inconclusive",
                summary=(
                    f"Accepted model interpretation ({latest.decision}): {latest.rationale} "
                    f"Session ended with: {reason}"
                ),
                economic_viability="not_evaluated",
                evidence_ids=sorted(evidence_ids),
                supporting_evidence_ids=sorted(
                    {item.evidence_id for item in assessments if item.assessment == "supports"}
                ),
                contradicting_evidence_ids=sorted(
                    {item.evidence_id for item in assessments if item.assessment == "contradicts"}
                ),
                limitations=[
                    "This summary restates the last accepted model interpretation; its prose is not independently verified.",
                    "The final verdict is inconclusive; no additional model synthesis was requested.",
                ]
                + (
                    [f"Workflow stopped after an error: {workflow_error[:800]}"]
                    if workflow_error
                    else []
                ),
                uncertainty=uncertainty
                or ["Further evidence is required to resolve the research question."],
            )
            if synthesis_trace is not None:
                synthesis_trace.update(
                    {"status": "deterministic_from_accepted_interpretation", "model_invoked": False}
                )
        elif session.scientific_interpretations:
            accepted_interpretation = session.scientific_interpretations[-1]
            claims = [item.get("claim", "") for item in accepted_interpretation.findings if item.get("claim")]
            summary = (
                "Accepted scientific interpretation was persisted before research strategy. "
                + (" ".join(claims) if claims else "No finding was accepted from the available evidence.")
                + f" Session ended with: {reason}"
            )
            synthesis = ResearchFinalSynthesis(
                verdict="inconclusive",
                summary=summary[:8000],
                economic_viability="not_evaluated",
                evidence_ids=sorted(accepted_interpretation.evidence_ids),
                limitations=list(dict.fromkeys([
                    *accepted_interpretation.limitations,
                    "Research strategy did not produce an accepted decision; no follow-up is inferred.",
                    "This summary reflects the accepted interpretation and is not an independent scientific review.",
                ])) or ["No accepted research strategy was available."],
                uncertainty=[item.get("question", "") for item in accepted_interpretation.uncertainties] or ["No accepted strategy decision was available."],
            )
            if synthesis_trace is not None:
                synthesis_trace.update({"status": "deterministic_from_persisted_scientific_interpretation", "model_invoked": False})
        else:
            synthesis = ResearchFinalSynthesis(
                verdict="inconclusive",
                summary=(
                    "No accepted evidence interpretation was available. Persisted experiments and evidence are retained without a stronger scientific conclusion. "
                    f"Session ended with: {reason}"
                ),
                economic_viability="not_evaluated",
                evidence_ids=sorted(evidence_ids),
                limitations=["No accepted model interpretation was available for final synthesis."],
                uncertainty=["Human review of persisted evidence is required."],
            )
            if synthesis_trace is not None:
                synthesis_trace.update(
                    {
                        "status": "deterministic_fallback_without_interpretation",
                        "model_invoked": False,
                    }
                )
    elif workflow_error:
        if synthesis_trace is not None:
            synthesis_trace["status"] = "fallback_after_workflow_failure"
            synthesis_trace["failure"] = workflow_error
        has_accepted_interpretation = any(
            decision.origin == "interpretation" and decision.status == "accepted"
            for decision in session.decisions
        )
        if has_accepted_interpretation:
            fallback_summary = (
                "A structured interpretation citing persisted evidence was accepted, but the "
                "workflow stopped before a final model synthesis could be validated. Persisted "
                "outputs, evidence, and decisions remain linked in the session; this fallback "
                "draws no independent scientific conclusion."
            )
            fallback_uncertainty = [
                "No validated final synthesis was produced; review the accepted interpretation "
                "against the persisted quantitative evidence."
            ]
        else:
            fallback_summary = (
                "The workflow ended before an evidence-grounded interpretation was accepted. "
                "Persisted experiment outputs and evidence remain linked in the session, but no "
                "scientific conclusion is drawn from this interrupted analysis."
            )
            fallback_uncertainty = ["No accepted evidence interpretation was persisted."]
        synthesis = ResearchFinalSynthesis(
            verdict="inconclusive",
            summary=fallback_summary,
            economic_viability="not_evaluated",
            evidence_ids=sorted(evidence_ids),
            limitations=[
                f"Workflow interpretation or planning failed: {workflow_error}"[:1000],
                "Persisted quantitative observations do not establish statistical significance, "
                "generalizability, or economic viability by themselves.",
            ],
            uncertainty=fallback_uncertainty,
        )
    else:
        try:
            if synthesis_trace is not None:
                synthesis_trace["model_invoked"] = True
                synthesis_trace["status"] = "model_synthesis"
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", _FINAL_SYNTHESIS_SYSTEM),
                    (
                        "human",
                        "Cite only invocation-local evidence references from this catalog; "
                        "do not use experiment, action, decision, or artifact identifiers:\n"
                        "{evidence_catalog}\n\nPersisted session packet:\n{packet}",
                    ),
                ]
            )
            reference_map = _evidence_reference_map(evidence_ids)
            model_evidence = _model_evidence_packet(outcome_packet["evidence"], reference_map)
            runnable = prompt | model.with_structured_output(
                _citation_reference_schema(ResearchFinalSynthesis, set(reference_map)),
                method="json_schema",
                include_raw=True,
            )
            for citation_attempt in range(2):
                response = invoke_runnable(
                    runnable,
                    prompt_inputs := {
                        "evidence_catalog": json.dumps(
                            model_evidence, sort_keys=True, ensure_ascii=False, allow_nan=False
                        ),
                        "packet": json.dumps(
                            _model_evidence_packet(outcome_packet, reference_map),
                            sort_keys=True,
                            ensure_ascii=False,
                            allow_nan=False,
                        ),
                    },
                    config=child_trace_config(
                        config,
                        run_name=f"final_research_synthesis_attempt_{citation_attempt + 1}",
                        metadata={
                            "research_session_id": state["session_id"],
                            "persisted_evidence_ids": sorted(evidence_ids),
                            "citation_attempt": citation_attempt,
                            "report_status": lifecycle_status,
                            "termination_reason": reason[:500],
                        },
                    ),
                )
                if synthesis_trace is not None:
                    messages = prompt.format_messages(**prompt_inputs)
                    synthesis_trace["attempts"].append(
                        {
                            "prompt_messages": [
                                {"role": message.type, "content": str(message.content)}
                                for message in messages
                            ],
                            "prompt_character_count": sum(
                                len(str(message.content)) for message in messages
                            ),
                            "response": _structured_output_trace(response),
                        }
                    )
                if not isinstance(response, dict) or set(response) != {
                    "raw",
                    "parsed",
                    "parsing_error",
                }:
                    raise InterpretationError(
                        "final synthesizer returned an invalid structured response"
                    )
                if response["parsing_error"] is not None:
                    raise InterpretationError(
                        f"final synthesis parsing failed: {response['parsing_error']}"
                    )
                parsed = response["parsed"]
                synthesis = ResearchFinalSynthesis.model_validate(
                    _resolve_synthesis_refs(parsed, reference_map)
                    if isinstance(parsed, dict)
                    else _resolve_synthesis_refs(parsed, reference_map)
                )
                all_citations = set(
                    synthesis.evidence_ids
                    + synthesis.supporting_evidence_ids
                    + synthesis.contradicting_evidence_ids
                )
                citations_valid = all_citations.issubset(evidence_ids)
                has_session_citation = bool(synthesis.evidence_ids) or not evidence_ids
                no_evidence_verdict_valid = (
                    bool(evidence_ids) or synthesis.verdict == "inconclusive"
                )
                unsupported_significance = _claims_statistical_significance(
                    synthesis.model_dump(mode="json")
                ) and not _contains_inferential_result(outcome_packet["evidence"])
                if (
                    citations_valid
                    and has_session_citation
                    and no_evidence_verdict_valid
                    and not unsupported_significance
                ):
                    if synthesis_trace is not None:
                        synthesis_trace["status"] = "accepted"
                        synthesis_trace["accepted_attempt"] = citation_attempt
                    break
                if citation_attempt == 0:
                    outcome_packet["citation_correction"] = {
                        "allowed_ids": sorted(evidence_ids),
                        "received_ids": sorted(all_citations),
                        "instruction": (
                            "Regenerate the final synthesis. Copy exact IDs from the separate "
                            "allowed-evidence list into evidence_ids; never cite experiment, action, "
                            "decision, artifact, operation, or hypothesis IDs. Preserve supported "
                            "findings and use an inconclusive verdict if evidence is limited."
                            + (
                                " Do not claim statistical significance: no persisted p-value or "
                                "confidence interval is present."
                                if unsupported_significance
                                else ""
                            )
                        ),
                    }
                    continue
                if not citations_valid:
                    raise InterpretationError(
                        "final synthesis cited evidence outside persisted session"
                    )
                if not has_session_citation:
                    raise InterpretationError("final synthesis must cite persisted evidence IDs")
                if unsupported_significance:
                    raise InterpretationError(
                        "final synthesis claimed significance without persisted inferential results"
                    )
                raise InterpretationError(
                    "a session without evidence must have an inconclusive verdict"
                )
            if not any(
                "cost" in item.casefold() or "transaction" in item.casefold()
                for item in operation_ids
            ):
                synthesis = synthesis.model_copy(
                    update={
                        "economic_viability": "not_evaluated",
                        "limitations": list(
                            dict.fromkeys(
                                [
                                    *synthesis.limitations,
                                    "Economic viability was not evaluated by a trusted cost/transaction operation.",
                                ]
                            )
                        ),
                    }
                )
        except Exception as exc:
            if synthesis_trace is not None:
                synthesis_trace["status"] = "fallback_after_synthesis_failure"
                synthesis_trace["failure"] = f"{type(exc).__name__}: {exc}"
            synthesis = ResearchFinalSynthesis(
                verdict="inconclusive",
                summary=(
                    "A final model synthesis could not be validated; this report preserves the "
                    "persisted experiment and evidence history without drawing a stronger conclusion."
                ),
                economic_viability="not_evaluated",
                evidence_ids=sorted(evidence_ids),
                limitations=[
                    f"Final model synthesis unavailable: {type(exc).__name__}: {exc}"[:1000],
                    "No statistical validity or economic profitability is inferred from execution success.",
                ],
                uncertainty=["The persisted results require human review and interpretation."],
            )
    revision_ids = [item.hypothesis_id for item in session.hypotheses if item.revision_number > 1]
    synthetic_limitations = [
        "All empirical results in this session use deterministic synthetic data and do not establish Indian equity market behavior."
        for dataset in session.dataset_references
        if dataset.metadata and dataset.metadata.get("synthetic") is True
    ]
    report = FinalResearchReport(
        original_hypothesis_id=original_ids[0],
        hypothesis_revision_ids=revision_ids,
        experiment_ids=[item.experiment_id for item in session.experiments],
        evidence_ids=sorted(
            set(
                synthesis.evidence_ids
                + synthesis.supporting_evidence_ids
                + synthesis.contradicting_evidence_ids
            )
        ),
        supporting_evidence_ids=synthesis.supporting_evidence_ids,
        contradicting_evidence_ids=synthesis.contradicting_evidence_ids,
        verdict=synthesis.verdict,
        summary=synthesis.summary,
        economic_viability=synthesis.economic_viability,
        limitations=list(
            dict.fromkeys([*session.limitations, *synthesis.limitations, *synthetic_limitations])
        )
        or [
            "Dataset provenance, statistical calibration, and economic validity are not established."
        ],
        uncertainty=list(dict.fromkeys([*session.uncertainties, *synthesis.uncertainty])),
        stopping_reason=reason,
    )
    terminal = (
        session.lifecycle_status if session.lifecycle_status != "active" else lifecycle_status
    )
    return service.lifecycle.finalize(state["session_id"], report, lifecycle_status=terminal)


def _knowledge_update_from_interpretation(
    interpretation: ResearchInterpretation,
    session: ResearchSessionRecord,
    *,
    experiment_id: str,
    iteration: int,
    candidate_feasibility: dict[str, dict[str, Any]] | None = None,
) -> ResearchKnowledgeUpdate:
    """Translate a validated interpretation into an append-preserving knowledge delta."""
    from quant_agent.schemas.research_knowledge import (
        ResearchHypothesisKnowledge,
    )

    def stable_id(prefix: str, value: Any) -> str:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return f"{prefix}-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"

    existing = {item.hypothesis_id: item for item in session.research_knowledge.hypotheses}
    assessments = {item.hypothesis_id: item for item in interpretation.hypothesis_assessments}
    hypotheses = []
    for hypothesis in session.hypotheses:
        prior = existing.get(hypothesis.hypothesis_id)
        update = assessments.get(hypothesis.hypothesis_id)
        hypotheses.append(
            ResearchHypothesisKnowledge(
                hypothesis_id=hypothesis.hypothesis_id,
                statement=hypothesis.statement,
                assessment=update.assessment
                if update
                else (prior.assessment if prior else "untested"),
                assessment_evidence_ids=list(
                    dict.fromkeys(
                        [
                            *(prior.assessment_evidence_ids if prior else []),
                            *(update.evidence_ids if update else []),
                        ]
                    )
                ),
                assessment_rationale=update.rationale
                if update
                else (prior.assessment_rationale if prior else None),
                assessment_history=prior.assessment_history if prior else [],
                supporting_evidence_ids=list(
                    dict.fromkeys(
                        [
                            *(prior.supporting_evidence_ids if prior else []),
                            *hypothesis.supporting_evidence_ids,
                            *(
                                [
                                    evidence_id
                                    for evidence_id in update.evidence_ids
                                    if any(
                                        item.evidence_id == evidence_id
                                        and item.stance == "supports"
                                        for item in session.evidence
                                    )
                                ]
                                if update
                                else []
                            ),
                        ]
                    )
                ),
                contradicting_evidence_ids=list(
                    dict.fromkeys(
                        [
                            *(prior.contradicting_evidence_ids if prior else []),
                            *hypothesis.contradicting_evidence_ids,
                            *(
                                [
                                    evidence_id
                                    for evidence_id in update.evidence_ids
                                    if any(
                                        item.evidence_id == evidence_id
                                        and item.stance == "contradicts"
                                        for item in session.evidence
                                    )
                                ]
                                if update
                                else []
                            ),
                        ]
                    )
                ),
                unresolved_questions=list(
                    dict.fromkeys(
                        [
                            *(prior.unresolved_questions if prior else []),
                            *(
                                [item.question for item in interpretation.remaining_uncertainties]
                                if update
                                else []
                            ),
                        ]
                    )
                ),
            )
        )
    findings = [
        ResearchFinding(
            finding_id=stable_id(
                "finding",
                {
                    "claim": item.claim,
                    "evidence_ids": item.evidence_ids,
                    "metrics": item.metrics,
                },
            ),
            claim=item.claim,
            evidence_ids=item.evidence_ids,
            metrics=item.metrics,
            limitations=item.limitations,
            nature=item.nature,
        )
        for item in interpretation.established_findings
    ]
    questions = [
        ResearchQuestion(
            # Preserve the original ungrounded question snapshot; an evidence-linked occurrence is
            # a distinct append-only knowledge record and must not collide with it.
            question_id=stable_id(
                "question",
                {
                    "question": item.question,
                    "evidence_ids": sorted(item.evidence_ids),
                },
            ),
            question=item.question,
            status="unresolved",
            evidence_ids=item.evidence_ids,
            what_would_address=item.experiment_type,
        )
        for item in interpretation.remaining_uncertainties
    ]
    assumptions = [
        ResearchAssumption(
            assumption_id=item.assumption_id,
            statement=item.statement,
            status=item.status,
            evidence_ids=item.evidence_ids,
        )
        for item in interpretation.assumptions
    ]
    blocked = [
        BlockedExperimentProposal(
            proposal_id=stable_id(
                "blocked",
                {
                    "question": item.research_question,
                    "reason": item.reason,
                    "missing": item.missing_prerequisites,
                },
            ),
            research_question=item.research_question,
            reason=item.reason,
            missing_prerequisites=item.missing_prerequisites,
            retry_conditions=item.retry_conditions,
        )
        for item in interpretation.blocked_follow_ups
    ]
    candidate_feasibility = candidate_feasibility or {}
    candidates = []
    for item in interpretation.follow_up_candidates:
        feasibility = candidate_feasibility.get(item.candidate_id, {})
        candidates.append(
            CandidateFollowUpExperiment(
                candidate_id=f"iteration-{iteration}-{item.candidate_id}",
                research_question=item.research_question,
                hypothesis_id=item.hypothesis_id,
                uncertainty_addressed=item.uncertainty_addressed,
                scientific_rationale=item.scientific_rationale,
                expected_information_value=item.expected_information_value,
                required_data=item.required_data,
                required_capabilities=item.required_capabilities,
                known_limitations=item.known_limitations,
                evidence_ids=item.evidence_ids,
                feasibility_status=feasibility.get("status", "POTENTIALLY_FEASIBLE"),
                feasibility_notes=feasibility.get("missing_prerequisites", []),
            )
        )
    experiment = next(item for item in session.experiments if item.experiment_id == experiment_id)
    dependency = ExperimentDependency(
        experiment_id=experiment_id,
        hypothesis_ids=experiment.hypothesis_ids,
        depends_on_experiment_ids=experiment.parent_experiment_ids,
    )
    return ResearchKnowledgeUpdate(
        hypotheses=hypotheses,
        findings=findings,
        unresolved_questions=questions,
        assumptions=assumptions,
        blocked_proposals=blocked,
        candidate_follow_ups=candidates,
        experiment_dependencies=[dependency],
    )


def build_adaptive_research_graph(
    service: ResearchRequestService,
    interpretation_model: Any,
    *,
    strategist_model: Any | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    interrupt_before: list[str] | None = None,
    interrupt_after: list[str] | None = None,
    allow_initial_hypothesis_generation: bool = False,
    use_accepted_interpretation_for_final_report: bool = False,
):
    """Build a real StateGraph; execution is delegated only to the lifecycle-backed service."""
    if not isinstance(service, ResearchRequestService):
        raise TypeError("service must be a ResearchRequestService")
    if not callable(getattr(interpretation_model, "with_structured_output", None)):
        raise TypeError("interpretation_model must provide with_structured_output()")
    decomposed_interpretation = strategist_model is not None
    strategist_model = strategist_model or interpretation_model
    if not callable(getattr(strategist_model, "with_structured_output", None)):
        raise TypeError("strategist_model must provide with_structured_output()")

    graph = StateGraph(
        AdaptiveResearchState,
        context_schema=AdaptiveResearchRuntime,
        input_schema=AdaptiveResearchInput,
    )
    interpretation_prompt = _interpretation_prompt_template()

    def load_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
        config: RunnableConfig,
    ) -> dict[str, Any]:
        execution_context = runtime.context["execution_context"]
        if not isinstance(execution_context, ExecutionContext):
            return {"status": "failed", "error": "runtime execution_context is invalid"}
        if (
            not isinstance(state.get("max_iterations"), int)
            or isinstance(state.get("max_iterations"), bool)
            or state["max_iterations"] < 1
        ):
            return {"status": "failed", "error": "max_iterations must be a positive integer"}
        if state["max_iterations"] > MAX_GRAPH_ITERATIONS:
            return {
                "status": "failed",
                "error": f"max_iterations cannot exceed {MAX_GRAPH_ITERATIONS}",
            }
        if not state.get("session_id") or not state.get("objective"):
            return {"status": "failed", "error": "session_id and objective are required"}
        thread_id = config.get("configurable", {}).get("thread_id")
        if not isinstance(thread_id, str) or not thread_id:
            return {"status": "failed", "error": "a non-empty LangGraph thread_id is required"}
        request_hash = _request_fingerprint(state)
        if state.get("initialized"):
            if state.get("request_fingerprint") != request_hash:
                return {
                    "status": "failed",
                    "error": "checkpoint thread is bound to a different research request",
                }
            if state.get("status") != "running":
                return {}
            try:
                session = _session_snapshot(service, state["session_id"])
            except Exception as exc:
                return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            try:
                current_hypotheses = state.get("hypothesis_ids", [])
                if current_hypotheses:
                    service.lifecycle.ensure_executable(state["session_id"], current_hypotheses)
                elif not (
                    allow_initial_hypothesis_generation
                    and service.planning_mode == "research_design"
                ):
                    raise ResearchLifecycleError("request must reference known session hypotheses")
            except ResearchLifecycleError as exc:
                session = service.lifecycle.get(state["session_id"])
                return {
                    "status": "stopped",
                    "stop_reason": session.stopping_reason or str(exc),
                    "session_lifecycle_status": session.lifecycle_status,
                    "remaining_execution_budget": session.remaining_execution_budget,
                    "last_session_version": session.state_version,
                }
            return {
                "session_lifecycle_status": session.lifecycle_status,
                "remaining_execution_budget": session.remaining_execution_budget,
                "last_session_version": session.state_version,
                "graph_thread_id": _record_thread_id(thread_id),
            }

        try:
            session = _session_snapshot(service, state["session_id"])
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        if execution_context.dataset_id not in {
            item.dataset_id for item in session.dataset_references
        }:
            return {"status": "failed", "error": "runtime dataset is not declared by the session"}
        known_hypotheses = {item.hypothesis_id for item in session.hypotheses}
        initial_empty_hypothesis_mode = (
            allow_initial_hypothesis_generation
            and service.planning_mode == "research_design"
            and not state.get("hypothesis_ids")
            and not known_hypotheses
        )
        if not initial_empty_hypothesis_mode and (
            not state.get("hypothesis_ids")
            or not set(state["hypothesis_ids"]).issubset(known_hypotheses)
        ):
            return {"status": "failed", "error": "request must reference known session hypotheses"}
        try:
            if not initial_empty_hypothesis_mode:
                service.lifecycle.ensure_executable(state["session_id"], state["hypothesis_ids"])
        except ResearchLifecycleError as exc:
            session = service.lifecycle.get(state["session_id"])
            return {
                "status": "stopped",
                "stop_reason": session.stopping_reason or str(exc),
                "session_lifecycle_status": session.lifecycle_status,
                "remaining_execution_budget": session.remaining_execution_budget,
                "last_session_version": session.state_version,
            }
        try:
            active_action_id = _record_initial_request_action(
                service, state, thread_id, execution_context.dataset_id
            )
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        return {
            "initialized": True,
            "request_fingerprint": request_hash,
            "iteration": 0,
            "status": "running",
            "current_objective": state["objective"],
            "original_context": state["context"],
            "current_context": state["context"],
            "session_lifecycle_status": session.lifecycle_status,
            "remaining_execution_budget": session.remaining_execution_budget,
            "last_session_version": session.state_version,
            "active_action_id": active_action_id,
            "graph_thread_id": _record_thread_id(thread_id),
        }

    def plan_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
        config: RunnableConfig,
    ) -> dict[str, Any]:
        planning_trace: dict[str, Any] = {}
        try:
            thread_id = config.get("configurable", {}).get("thread_id")
            if not isinstance(thread_id, str) or not thread_id:
                raise ValueError("a non-empty LangGraph thread_id is required")
            execution_context = runtime.context["execution_context"]
            session = _session_snapshot(service, state["session_id"])
            planning_context = _planning_context(
                state.get("current_context", state["original_context"]),
                session,
                state.get("interpretation_json"),
                state.get("active_hypothesis_ids", state["hypothesis_ids"]),
            )
            iteration = state.get("iteration", 0)
            idempotency_key = f"adaptive:{thread_id}:{state['session_id']}:iteration:{iteration}"
            prepared = service.prepare_plan(
                state["session_id"],
                objective=state.get("current_objective", state["objective"]),
                context=planning_context,
                execution_context=execution_context,
                idempotency_key=idempotency_key,
                planning_stage="initial" if iteration == 0 else "follow_up",
                research_state=_planning_research_state(session),
                config=config,
            )
            planning_trace = prepared.planning_trace
            candidate_signature = _plan_signature(prepared.plan, execution_context)
            equivalent = next(
                (
                    prior
                    for prior in session.experiments
                    if _plan_signature(prior.plan, execution_context) == candidate_signature
                ),
                None,
            )
            if equivalent is not None:
                justification = prepared.plan.repeat_justification or ""
                evidence_ids = set(equivalent.evidence_ids)
                if len(justification.strip()) < 40 or not any(
                    evidence_id in justification for evidence_id in evidence_ids
                ):
                    raise ResearchLifecycleError(
                        "equivalent experiment already exists; repeat_justification must explain "
                        "a distinct purpose and cite prior evidence"
                    )
            if state.get("active_action_id"):
                plan_fingerprint = hashlib.sha256(
                    prepared.plan.model_dump_json().encode("utf-8")
                ).hexdigest()
                bound_session = service.lifecycle.bind_action_plan(
                    state["session_id"],
                    state["active_action_id"],
                    plan_fingerprint=plan_fingerprint,
                    idempotency_key=idempotency_key,
                )
            else:
                bound_session = session
            return {
                "current_plan_json": prepared.plan.model_dump_json(),
                "planning_trace_json": json.dumps(
                    prepared.planning_trace, sort_keys=True, ensure_ascii=False, allow_nan=False
                ),
                "dataset_fingerprint": prepared.dataset_fingerprint,
                "registry_fingerprint": prepared.registry_fingerprint,
                "idempotency_key": idempotency_key,
                "last_execution_status": "",
                "status": "running",
                "error": "",
                "last_session_version": bound_session.state_version,
            }
        except Exception as exc:
            planning_trace = getattr(exc, "planning_trace", planning_trace)
            serialized_trace = json.dumps(
                planning_trace, sort_keys=True, ensure_ascii=False, allow_nan=False
            )
            _reject_accepted_action(
                service,
                state["session_id"],
                state.get("active_action_id"),
                f"plan composition failed: {type(exc).__name__}: {exc}",
                planning_trace=planning_trace,
            )
            return {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "planning_trace_json": serialized_trace,
            }

    def validate_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
    ) -> dict[str, Any]:
        try:
            plan = ExperimentPlan.model_validate_json(state["current_plan_json"])
            prepared = PreparedResearchPlan(
                plan=plan,
                dataset_fingerprint=state["dataset_fingerprint"],
                registry_fingerprint=state["registry_fingerprint"],
                planning_trace=json.loads(state.get("planning_trace_json", "{}")),
            )
            service.validate_prepared_plan(
                state["session_id"], prepared, runtime.context["execution_context"]
            )
            trace = json.loads(state.get("planning_trace_json", "{}"))
            trace["preflight_validation"] = {"status": "accepted"}
            return {
                "status": "running",
                "error": "",
                "planning_trace_json": json.dumps(
                    trace, sort_keys=True, ensure_ascii=False, allow_nan=False
                ),
            }
        except Exception as exc:
            _reject_accepted_action(
                service,
                state["session_id"],
                state.get("active_action_id"),
                f"plan validation failed: {type(exc).__name__}: {exc}",
            )
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def execute_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
    ) -> dict[str, Any]:
        plan = ExperimentPlan.model_validate_json(state["current_plan_json"])
        prepared = PreparedResearchPlan(
            plan=plan,
            dataset_fingerprint=state["dataset_fingerprint"],
            registry_fingerprint=state["registry_fingerprint"],
            planning_trace=json.loads(state.get("planning_trace_json", "{}")),
        )
        try:
            session = service.execute_prepared_plan(
                state["session_id"],
                prepared,
                runtime.context["execution_context"],
                hypothesis_ids=state.get("active_hypothesis_ids", state["hypothesis_ids"]),
                objective=state.get("current_objective", state["objective"]),
                assumptions=state.get("assumptions", []),
                idempotency_key=state["idempotency_key"],
                planning_trace=prepared.planning_trace,
                parent_experiment_ids=(
                    [state["last_experiment_id"]] if state.get("last_experiment_id") else []
                ),
            )
            record = _find_experiment(session, str(plan.experiment_id))
            if record is None:
                return {
                    "status": "failed",
                    "error": "lifecycle returned without the submitted experiment record",
                }
            state_update = _execution_state_update(state, session, record)
            state_update.update(_reconcile_action_outcome(service, state, session, record))
            return state_update
        except ResearchExecutionError as exc:
            state_update = _reload_failed_execution(service, state, str(exc.experiment_id), exc)
            return _reconcile_action_state(service, state, state_update)
        except ResearchLifecycleError as exc:
            state_update = _reload_failed_execution(service, state, str(plan.experiment_id), exc)
            return _reconcile_action_state(service, state, state_update)
        except Exception as exc:
            state_update = _reload_failed_execution(service, state, str(plan.experiment_id), exc)
            return _reconcile_action_state(service, state, state_update)

    def interpret_node(
        state: AdaptiveResearchState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        interpretation_attempts: list[dict[str, Any]] = []
        try:
            session = _session_snapshot(service, state["session_id"])
            if not state.get("last_experiment_id"):
                raise InterpretationError("graph has no persisted experiment to interpret")
            experiment = _find_experiment(session, state["last_experiment_id"])
            if experiment is None:
                raise InterpretationError("persisted experiment is missing from its session")
            evidence = [
                item.model_dump(mode="json")
                for item in session.evidence
                if item.originating_experiment_id == experiment.experiment_id
            ]
            current_experiment_evidence_ids = [item["evidence_id"] for item in evidence]
            prior_evidence = [
                {
                    key: value
                    for key, value in item.model_dump(mode="json").items()
                    if key
                    not in {
                        "evidence_id",
                        "originating_experiment_id",
                        "hypothesis_ids",
                        "input_references",
                        "output_references",
                    }
                }
                for item in session.evidence[-32:]
                if item.originating_experiment_id != experiment.experiment_id
            ]
            current_assessment_state: ResearchState = (
                "execution_failure"
                if experiment.execution_status == "failed"
                else "contradictory"
                if any(item.get("stance") == "contradicts" for item in evidence)
                else "inconclusive"
                if not _contains_inferential_result(experiment.metrics)
                else "successful"
            )
            active_hypotheses = [
                item
                for item in session.hypotheses
                if item.hypothesis_id in state.get("active_hypothesis_ids", state["hypothesis_ids"])
            ]
            capability_query_parts = [
                session.objective,
                experiment.plan.research_question,
                *[
                    item
                    for hypothesis in active_hypotheses
                    for item in hypothesis.falsification_criteria
                ],
                *[str(key) for key in experiment.metrics],
            ]
            if not _contains_inferential_result(experiment.metrics):
                capability_query_parts.append(
                    "statistical hypothesis test null distribution permutation test placebo "
                    "randomization p-value confidence interval uncertainty"
                )
            capability_query = " ".join(capability_query_parts)
            try:
                relevant_capabilities = service.discover_capabilities(
                    capability_query,
                    config=child_trace_config(
                        config,
                        run_name="interpretation_capability_discovery",
                        metadata={
                            "research_session_id": state["session_id"],
                            "iteration": state.get("iteration", 0),
                            "research_state": current_assessment_state,
                        },
                    ),
                )
                capability_discovery_error = None
            except Exception as exc:
                relevant_capabilities = []
                capability_discovery_error = f"{type(exc).__name__}: {exc}"
            outcome_packet = {
                "current_experiment_evidence_ids": current_experiment_evidence_ids,
                "current_research_state": current_assessment_state,
                "objective": session.objective,
                "current_plan_research_question": experiment.plan.research_question,
                "current_plan_steps": [
                    {
                        "step_id": step.step_id,
                        "operation": step.operation,
                        "inputs": step.inputs,
                        "depends_on": step.depends_on,
                    }
                    for step in experiment.plan.steps
                ],
                "active_hypotheses": [
                    item.model_dump(mode="json")
                    for item in session.hypotheses
                    if item.hypothesis_id
                    in state.get("active_hypothesis_ids", state["hypothesis_ids"])
                ],
                "hypothesis_lineage": [item.model_dump(mode="json") for item in session.hypotheses],
                "experiment": {
                    "objective": experiment.objective,
                    "execution_status": experiment.execution_status,
                    "trusted_operation_ids": experiment.trusted_operation_ids,
                    "metrics": experiment.metrics,
                    "failure_details": experiment.failure_details,
                },
                "evidence": [
                    {
                        key: value
                        for key, value in item.items()
                        if key
                        not in {
                            "originating_experiment_id",
                            "hypothesis_ids",
                            "input_references",
                            "output_references",
                        }
                    }
                    for item in evidence
                ],
                "prior_experiments": [
                    {
                        "objective": item.objective,
                        "execution_status": item.execution_status,
                        "trusted_operation_ids": item.trusted_operation_ids,
                        "metrics": item.metrics,
                    }
                    for item in session.experiments[-9:-1]
                ],
                "prior_evidence": prior_evidence,
                "prior_decisions": [
                    {
                        "decision": item.decision,
                        "rationale": item.rationale,
                        "next_research_question": item.next_research_question,
                        "unresolved_questions": item.unresolved_questions,
                    }
                    for item in session.decisions[-8:]
                ],
                "persisted_research_knowledge": session.research_knowledge.model_dump(mode="json"),
                "known_hypothesis_ids": [item.hypothesis_id for item in session.hypotheses],
                "known_metric_names": sorted(
                    {key for item in session.evidence for key in item.metrics}
                ),
                "session_lifecycle_status": session.lifecycle_status,
                "remaining_execution_budget": session.remaining_execution_budget,
                "iteration": state.get("iteration", 0),
                "max_iterations": state["max_iterations"],
                "relevant_trusted_capabilities": relevant_capabilities,
                "capability_discovery_error": capability_discovery_error,
            }
            experiment_evidence = {item["evidence_id"] for item in evidence}
            state_guidance = interpreter_state_guidance(current_assessment_state)
            all_evidence_ids = {item.evidence_id for item in session.evidence}
            reference_map = _evidence_reference_map(all_evidence_ids)
            reverse_reference_map = {evidence_id: ref for ref, evidence_id in reference_map.items()}
            for citation_attempt in range(2):
                execution_context = None
                available_data: set[str] | None = None
                # Dataset metadata is safe to describe; raw rows and the operation catalog are
                # intentionally excluded from the interpreter context.
                try:
                    execution_context = runtime.context["execution_context"]
                    dataset = execution_context.dataset
                    dataset_reference = next(
                        (
                            item
                            for item in session.dataset_references
                            if item.dataset_id == execution_context.dataset_id
                        ),
                        None,
                    )
                    synthetic_dataset = bool(
                        (
                            dataset_reference is not None
                            and dataset_reference.metadata
                            and dataset_reference.metadata.get("synthetic") is True
                        )
                        or any("synthetic" in item.casefold() for item in session.limitations)
                    )
                    dataset_metadata = {
                        "dataset_id": execution_context.dataset_id,
                        "synthetic": synthetic_dataset,
                        "provenance_status": (
                            dataset_reference.provenance_status if dataset_reference else "unknown"
                        ),
                        "row_count": int(len(dataset)),
                        "columns": [str(column) for column in dataset.columns],
                        "feature_columns": list(execution_context.feature_columns or []),
                        "target_column": execution_context.target_column,
                        "date_column": execution_context.date_column,
                        "entity_column": execution_context.entity_column,
                        "available_sources": sorted(
                            execution_context.available_context_resources()
                        ),
                        "resource_columns": {
                            name: [str(column) for column in resource.columns]
                            for name, resource in execution_context.available_context_resources().items()
                            if hasattr(resource, "columns")
                        },
                    }
                    available_data = set(dataset_metadata["columns"]) | set(
                        dataset_metadata["available_sources"]
                    )
                except Exception:
                    dataset_metadata = {"available": False}
                prompt_packet = {
                    "objective": session.objective,
                    "decision_state": current_assessment_state,
                    "active_hypotheses": [
                        {
                            "hypothesis_id": item.hypothesis_id,
                            "statement": item.statement,
                            "status": item.status,
                            "falsification_criteria": item.falsification_criteria,
                        }
                        for item in active_hypotheses
                    ],
                    "current_experiment": {
                        "research_question": experiment.plan.research_question,
                        "operation_ids": experiment.trusted_operation_ids,
                        "status": experiment.execution_status,
                        "metrics": experiment.metrics,
                        "limitations": list(
                            dict.fromkeys(
                                [
                                    *session.limitations,
                                    *session.research_knowledge.dataset_limitations,
                                    *[v for e in evidence for v in e.get("limitations", [])],
                                ]
                            )
                        ),
                    },
                    "evidence": [
                        {
                            "evidence_ref": reverse_reference_map[item["evidence_id"]],
                            "evidence_type": item.get("evidence_type"),
                            "stance": item.get("stance"),
                            "metrics": item.get("metrics", {}),
                            "interpretation": item.get("interpretation"),
                            "limitations": item.get("limitations", []),
                            "uncertainty": item.get("uncertainty"),
                        }
                        for item in evidence
                        if item["evidence_id"] in reference_map
                    ],
                    "prior_knowledge": {
                        "hypothesis_assessments": [
                            {
                                "hypothesis_id": item.hypothesis_id,
                                "assessment": item.assessment,
                                "assessment_rationale": item.assessment_rationale,
                                "assessment_evidence_ids": item.assessment_evidence_ids,
                            }
                            for item in session.research_knowledge.hypotheses
                        ],
                        "findings": [
                            item.model_dump(mode="json")
                            for item in session.research_knowledge.findings[-12:]
                        ],
                        "unresolved_questions": [
                            item.model_dump(mode="json")
                            for item in session.research_knowledge.unresolved_questions[-12:]
                        ],
                        "previous_experiments": [
                            {
                                "research_question": item.plan.research_question,
                                "operation_ids": item.trusted_operation_ids,
                                "status": item.execution_status,
                                "metrics": item.metrics,
                            }
                            for item in session.experiments[-5:-1]
                        ],
                    },
                    "dataset_metadata": dataset_metadata,
                    "remaining_budget": session.remaining_execution_budget,
                    "iteration": state.get("iteration", 0),
                    "current_experiment_evidence_refs": [
                        reverse_reference_map[item] for item in current_experiment_evidence_ids
                    ],
                    "repair_feedback": outcome_packet.get("interpretation_correction")
                    or outcome_packet.get("structured_evidence_correction")
                    or outcome_packet.get("citation_correction"),
                    "previous_response": outcome_packet.get("last_interpretation_response"),
                    "allowed_evidence_refs": sorted(
                        reverse_reference_map[item]
                        for item in experiment_evidence
                        if item in reverse_reference_map
                    ),
                    "allowed_hypothesis_ids": sorted(
                        item.hypothesis_id for item in active_hypotheses
                    ),
                }
                prompt_inputs = {
                    "outcome_packet": json.dumps(
                        prompt_packet, sort_keys=True, ensure_ascii=False, allow_nan=False
                    )
                }
                rendered_messages = interpretation_prompt.format_messages(**prompt_inputs)
                interpretation, _ = _interpretation_runnable(
                    interpretation_model,
                    {
                        reference
                        for reference, evidence_id in reference_map.items()
                        if evidence_id in experiment_evidence
                    },
                )
                result = invoke_runnable(
                    interpretation,
                    prompt_inputs,
                    config=child_trace_config(
                        config,
                        run_name=f"evidence_interpretation_attempt_{citation_attempt + 1}",
                        metadata={
                            "research_session_id": state["session_id"],
                            "experiment_id": experiment.experiment_id,
                            "available_evidence_refs": sorted(
                                reference
                                for reference, evidence_id in reference_map.items()
                                if evidence_id in experiment_evidence
                            ),
                            "citation_attempt": citation_attempt,
                            "research_state": current_assessment_state,
                            "remaining_budget": session.remaining_execution_budget,
                        },
                    ),
                )
                attempt_trace = _structured_output_trace(result)
                attempt_trace["rendered_prompt"] = [
                    {"role": message.type, "content": str(message.content)}
                    for message in rendered_messages
                ]
                attempt_trace["prompt_character_count"] = sum(
                    len(str(message.content)) for message in rendered_messages
                )
                interpretation_attempts.append(attempt_trace)
                if isinstance(result, dict):
                    previous_parsed = result.get("parsed")
                    outcome_packet["last_interpretation_response"] = (
                        previous_parsed.model_dump(mode="json")
                        if isinstance(previous_parsed, BaseModel)
                        else previous_parsed
                        if previous_parsed is not None
                        else str(result.get("raw", ""))[:6000]
                    )
                if not isinstance(result, dict) or set(result) != {
                    "raw",
                    "parsed",
                    "parsing_error",
                }:
                    if citation_attempt == 0:
                        outcome_packet["interpretation_correction"] = _interpretation_repair(
                            "structured interpreter returned an invalid include_raw response",
                            reference_map,
                            experiment_evidence,
                        )
                        continue
                    raise InterpretationError("structured interpreter returned an invalid response")
                if result["parsing_error"] is not None:
                    parse_error = result["parsing_error"]
                    if citation_attempt == 0:
                        outcome_packet["interpretation_correction"] = _interpretation_repair(
                            f"structured interpretation parsing failed: {parse_error}",
                            reference_map,
                            experiment_evidence,
                        )
                        continue
                    cause = (
                        parse_error
                        if isinstance(parse_error, BaseException)
                        else ValueError(str(parse_error))
                    )
                    raise InterpretationError(
                        "structured interpretation parsing failed after one correction attempt"
                    ) from cause
                parsed = result["parsed"]
                outcome_packet["last_interpretation_response"] = (
                    parsed.model_dump(mode="json") if isinstance(parsed, BaseModel) else parsed
                )
                if isinstance(parsed, (ResearchInterpretation, LLMResearchInterpretation)):
                    try:
                        interpretation_value = _normalize_llm_interpretation(
                            parsed.model_dump(mode="json")
                            if isinstance(parsed, LLMResearchInterpretation)
                            else parsed,
                            reference_map=reference_map,
                            active_hypothesis_ids=set(
                                state.get("active_hypothesis_ids", state["hypothesis_ids"])
                            ),
                            available_data=available_data,
                            dataset_is_synthetic=bool(dataset_metadata.get("synthetic")),
                        )
                    except (ValidationError, ValueError) as exc:
                        if citation_attempt == 0:
                            outcome_packet["interpretation_correction"] = {
                                "diagnostics": str(exc)[:1500],
                                "instruction": (
                                    "Repair the fields named in diagnostics. For each active hypothesis, either provide "
                                    "assessment, rationale, and at least one allowed evidence_ref, or set assessment to null "
                                    "and give an explicit unassessed_reason. Never use an empty evidence_refs list with a "
                                    "non-null assessment. If required data is unavailable, stop and record a blocked follow-up. "
                                    "Use only allowed evidence/hypothesis IDs."
                                ),
                            }
                            continue
                        raise InterpretationError(
                            f"compact interpretation failed validation: {exc}"
                        ) from exc
                elif isinstance(parsed, dict):
                    if "hypothesis_reviews" in parsed:
                        try:
                            interpretation_value = _normalize_llm_interpretation(
                                parsed,
                                reference_map=reference_map,
                                active_hypothesis_ids=set(
                                    state.get("active_hypothesis_ids", state["hypothesis_ids"])
                                ),
                                available_data=available_data,
                                dataset_is_synthetic=bool(dataset_metadata.get("synthetic")),
                            )
                        except (ValidationError, ValueError) as exc:
                            if citation_attempt == 0:
                                outcome_packet["interpretation_correction"] = {
                                    "diagnostics": str(exc)[:1500],
                                    "instruction": (
                                        "Repair the fields named in diagnostics. For each active hypothesis, either provide "
                                        "assessment, rationale, and at least one allowed evidence_ref, or set assessment to null "
                                        "and give an explicit unassessed_reason. Never use an empty evidence_refs list with a "
                                        "non-null assessment. If required data is unavailable, stop and record a blocked follow-up. "
                                        "Use only allowed evidence/hypothesis IDs."
                                    ),
                                }
                                continue
                            raise InterpretationError(
                                f"compact interpretation failed validation: {exc}"
                            ) from exc
                    else:
                        parsed = _inherit_interpretation_level_citations(parsed)
                        parsed = _qualify_grounded_metric_paraphrases(
                            parsed,
                            reference_map=reference_map,
                            current_evidence=evidence,
                        )
                    if "hypothesis_reviews" not in parsed:
                        try:
                            resolved = _resolve_interpretation_refs(parsed, reference_map)
                            interpretation_value = ResearchInterpretation.model_validate(resolved)
                        except (ValueError, ValidationError) as exc:
                            if citation_attempt == 0:
                                outcome_packet["interpretation_correction"] = {
                                    "diagnostics": str(exc)[:1500],
                                    "instruction": "Repair only invalid or missing structured fields; preserve correct scientific content.",
                                }
                                continue
                            raise InterpretationError(
                                f"structured interpretation validation failed after one correction: {exc}"
                            ) from exc
                else:
                    if citation_attempt == 0:
                        outcome_packet["interpretation_correction"] = _interpretation_repair(
                            "structured interpreter returned no parsed interpretation",
                            reference_map,
                            experiment_evidence,
                        )
                        continue
                    raise InterpretationError(
                        "structured interpreter returned no typed interpretation"
                    )
                if not interpretation_value.evidence_ids:
                    raise InterpretationError(
                        "interpretation must cite persisted evidence for the current experiment"
                    )
                intelligence_errors = _validate_interpretation_intelligence(
                    interpretation_value,
                    current_evidence=evidence,
                    known_hypothesis_ids={item.hypothesis_id for item in session.hypotheses},
                )
                if intelligence_errors:
                    if citation_attempt == 0:
                        outcome_packet["structured_evidence_correction"] = {
                            "diagnostics": intelligence_errors,
                            "allowed_evidence_refs": sorted(
                                reference
                                for reference, evidence_id in reference_map.items()
                                if evidence_id in experiment_evidence
                            ),
                            "allowed_hypothesis_ids": sorted(
                                item.hypothesis_id for item in session.hypotheses
                            ),
                            "instruction": (
                                "Correct only the listed structured evidence/hypothesis fields. "
                                "Copy metric names and values from persisted evidence. Preserve "
                                "all validated narrative and decision fields."
                            ),
                        }
                        continue
                    raise InterpretationError(
                        "structured evidence claims failed validation: "
                        + "; ".join(intelligence_errors)
                    )
                if _claims_statistical_significance(
                    interpretation_value.model_dump(mode="json")
                ) and not _contains_inferential_result(experiment.metrics):
                    if citation_attempt == 0:
                        outcome_packet["interpretation_correction"] = _interpretation_repair(
                            "significance was claimed without a persisted p-value or confidence interval",
                            reference_map,
                            experiment_evidence,
                        )
                        continue
                    raise InterpretationError(
                        "interpretation claimed statistical significance without persisted inferential results"
                    )
                if not set(interpretation_value.evidence_ids).issubset(experiment_evidence):
                    if citation_attempt == 0:
                        outcome_packet["citation_correction"] = {
                            "error": "The previous response cited an ID outside this experiment.",
                            "allowed_ids": sorted(experiment_evidence),
                            "received_ids": interpretation_value.evidence_ids,
                            "instruction": (
                                "Correct only the invalid evidence citation. Preserve the previous "
                                "decision, rationale, next_research_question, next_context, "
                                "unresolved_questions, and substantive assessments; do not change "
                                "continue/revise/stop because of a citation-format error. Replace "
                                "the invalid ID with the exact corresponding allowed evidence ID "
                                "below and reassess only evidence listed in evidence."
                            ),
                            "preserve_decision": interpretation_value.decision,
                            "preserve_rationale": interpretation_value.rationale,
                            "preserve_next_research_question": interpretation_value.next_research_question,
                        }
                        continue
                    raise InterpretationError(
                        "interpretation cited evidence not linked to the current experiment; "
                        f"allowed={sorted(experiment_evidence)!r}, "
                        f"received={interpretation_value.evidence_ids!r}"
                    )
                assessment_ids = [
                    item.evidence_id for item in interpretation_value.evidence_assessments
                ]
                if len(assessment_ids) != len(set(assessment_ids)) or not set(
                    assessment_ids
                ).issubset(set(interpretation_value.evidence_ids)):
                    if citation_attempt == 0:
                        outcome_packet["interpretation_correction"] = {
                            "error": (
                                "evidence_assessments must uniquely cite only IDs in evidence_ids."
                            ),
                            "allowed_ids": interpretation_value.evidence_ids,
                            "instruction": (
                                "Regenerate the interpretation with one assessment per cited "
                                "current evidence ID, copied exactly."
                            ),
                        }
                        continue
                    raise InterpretationError(
                        "evidence assessments must uniquely cite evidence_ids from the current experiment"
                    )
                revision = interpretation_value.hypothesis_revision
                if revision is not None and interpretation_value.decision != "revise":
                    # Revision proposals are optional metadata. A valid evidence-grounded
                    # continue/stop decision must not be discarded because the model also
                    # emitted an inconsistent, unrequested revision proposal.
                    outcome_packet["discarded_hypothesis_revision"] = {
                        "reason": "a hypothesis revision requires decision='revise'",
                        "received_decision": interpretation_value.decision,
                        "statement": revision.statement,
                        "evidence_refs": [
                            reference
                            for reference, evidence_id in reference_map.items()
                            if evidence_id in revision.evidence_ids
                        ],
                    }
                    interpretation_value = interpretation_value.model_copy(
                        update={
                            "hypothesis_revision": None,
                            "next_context": (
                                f"{interpretation_value.next_context}\n"
                                "The optional hypothesis revision was not applied because the "
                                "decision was not revise; the evidence-grounded follow-up remains valid."
                            ),
                        }
                    )
                    revision = None
                if revision is not None and not set(revision.evidence_ids).issubset(
                    set(interpretation_value.evidence_ids)
                ):
                    # The optional financial-hypothesis revision is not trustworthy if its
                    # citations are invalid. Preserve the independently valid experiment
                    # decision/question while refusing to append that revision.
                    outcome_packet["discarded_hypothesis_revision"] = {
                        "reason": "revision evidence IDs were not among the interpretation's validated evidence IDs",
                        "received_evidence_ids": revision.evidence_ids,
                        "allowed_evidence_ids": interpretation_value.evidence_ids,
                    }
                    interpretation_value = interpretation_value.model_copy(
                        update={
                            "hypothesis_revision": None,
                            "next_context": (
                                f"{interpretation_value.next_context}\n"
                                "The proposed hypothesis revision was not applied because its "
                                "evidence citations were invalid; the experiment-design question "
                                "remains available for follow-up."
                            ),
                        }
                    )
                break
            revision = interpretation_value.hypothesis_revision
            if (
                experiment.execution_status == "failed"
                and interpretation_value.decision == "continue"
            ):
                raise InterpretationError(
                    "a failed execution cannot be interpreted as a successful continuation"
                )
            if experiment.execution_status == "uncertain":
                raise InterpretationError(
                    "an uncertain execution must be reconciled before interpretation"
                )
            if interpretation_value.decision == "continue" and any(
                item["stance"] == "contradicts" for item in evidence
            ):
                interpretation_value = interpretation_value.model_copy(
                    update={
                        "decision": "revise",
                        "next_context": (
                            f"{interpretation_value.next_context}\n"
                            "Persisted contradictory evidence requires reassessing the "
                            "hypothesis or experiment design before further continuation."
                        ),
                    }
                )
            return {
                "interpretation_json": interpretation_value.model_dump_json(),
                "interpretation_packet_json": json.dumps(
                    outcome_packet, sort_keys=True, ensure_ascii=False, allow_nan=False
                ),
                "interpretation_attempts_json": json.dumps(
                    interpretation_attempts, sort_keys=True, ensure_ascii=False, allow_nan=False
                ),
                # Every continuation is driven by the interpreter's unresolved question. Keeping
                # the original objective here caused capability discovery to repeat the first
                # search even when the interpretation requested a different follow-up.
                "current_objective": interpretation_value.next_research_question,
                "current_context": _next_context(state, interpretation_value),
                "remaining_execution_budget": session.remaining_execution_budget,
                "session_lifecycle_status": session.lifecycle_status,
                "last_session_version": session.state_version,
                "status": "running",
            }
        except Exception as exc:
            return {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "interpretation_attempts_json": json.dumps(
                    interpretation_attempts, sort_keys=True, ensure_ascii=False, allow_nan=False
                ),
            }

    def interpret_evidence_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """LLM2A: interpret only the persisted experiment and save it before strategy."""
        try:
            session = _session_snapshot(service, state["session_id"])
            experiment = _find_experiment(session, state.get("last_experiment_id", ""))
            if experiment is None or experiment.execution_status not in {"succeeded", "partial"}:
                raise InterpretationError("scientific interpretation requires successful persisted evidence")
            evidence = [item for item in session.evidence if item.originating_experiment_id == experiment.experiment_id]
            if not evidence:
                raise InterpretationError("experiment has no persisted evidence to interpret")
            reference_map = _evidence_reference_map({item.evidence_id for item in evidence})
            reverse_map = {record_id: ref for ref, record_id in reference_map.items()}
            metric_map: dict[str, tuple[str, str, Any]] = {}
            evidence_packet = []
            for item in evidence:
                ref = reverse_map[item.evidence_id]
                metric_refs = []
                scalar_metrics = _flatten_numeric_metrics(item.metrics)
                for metric, value in scalar_metrics.items():
                    metric_ref = f"{ref}.{metric}"
                    metric_map[metric_ref] = (item.evidence_id, metric, value)
                    metric_refs.append(metric_ref)
                evidence_packet.append({
                    "evidence_ref": ref,
                    "evidence_type": item.evidence_type,
                    "stance": item.stance,
                    "metrics": {f"{ref}.{key}": value for key, value in scalar_metrics.items()},
                    "limitations": item.limitations,
                    "uncertainty": item.uncertainty,
                    "metric_refs": metric_refs,
                })
            active_ids = state.get("active_hypothesis_ids", state.get("hypothesis_ids", []))
            hypotheses = [item for item in session.hypotheses if item.hypothesis_id in active_ids]
            trace = experiment.planning_trace
            design = trace.get("research_design") if isinstance(trace, dict) else None
            context = runtime.context["execution_context"]
            from quant_agent.research.scientific_templates import ScientificTemplateRegistry

            template_registry = ScientificTemplateRegistry()
            selected_template_keys = trace.get("selected_templates", []) if isinstance(trace, dict) else []
            methodology = {
                "selected_templates": [
                    {
                        "identifier": key,
                        "description": template_registry.get(key).description,
                        "supported_methods": list(template_registry.get(key).supported_methods),
                        "assumptions": list(template_registry.get(key).assumptions),
                        "preconditions": list(template_registry.get(key).preconditions),
                        "temporal_requirements": list(template_registry.get(key).temporal_requirements),
                    }
                    for key in selected_template_keys
                ],
                "signal_definition": (
                    {key: design.get(key) for key in ("signal", "signal_definitions", "signals", "feature_transforms") if key in design}
                    if isinstance(design, dict) else None
                ),
                "trusted_operations": experiment.trusted_operation_ids,
                "parameters": experiment.parameters or {},
                "assumptions": experiment.assumptions,
                "target": context.target_column,
                "prediction_horizon": context.metadata.get("prediction_horizon"),
                "dataset_scope": {
                    "dataset_id": context.dataset_id,
                    "synthetic": bool(context.metadata.get("synthetic")),
                    "rows": len(context.dataset),
                    "date_min": str(context.dataset[context.timestamp_column].min()),
                    "date_max": str(context.dataset[context.timestamp_column].max()),
                    "partition": trace.get("partition_summary") if isinstance(trace, dict) else None,
                },
                "method_limitations": list(dict.fromkeys([
                    *session.limitations,
                    *[limitation for item in evidence for limitation in item.limitations],
                ])),
            }
            packet = {
                "objective": session.objective,
                "question": experiment.plan.research_question,
                "hypotheses": [{"hypothesis_id": item.hypothesis_id, "statement": item.statement} for item in hypotheses],
                "previous_findings": [item.model_dump(mode="json") for item in session.research_knowledge.findings[-8:]],
                "previous_scientific_interpretations": [
                    {"experiment_id": item.experiment_id, "findings": item.findings,
                     "hypothesis_assessments": item.hypothesis_assessments,
                     "uncertainties": item.uncertainties, "limitations": item.limitations}
                    for item in session.scientific_interpretations
                    if item.experiment_id != experiment.experiment_id
                ][-5:],
                "methodology": methodology,
                "experiment": {
                    "experiment_id": experiment.experiment_id,
                    "status": experiment.execution_status,
                    "evidence_ids": [item.evidence_id for item in evidence],
                    "metrics": experiment.metrics,
                },
                "evidence": evidence_packet,
                "allowed_hypothesis_ids": active_ids,
            }
            schema = LLM2AScientificInterpretation.model_json_schema()
            _schema_reference_enums(schema, {"evidence_refs"}, sorted(reference_map))
            _schema_reference_enums(schema, {"metric_refs"}, sorted(metric_map))
            _schema_reference_enums(schema, {"hypothesis_id"}, sorted(active_ids))
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are the scientific interpreter. Assess only what this completed experiment establishes. Do not select a next question, continue/stop, request data, or design methodology. Use evidence and metric references exactly as supplied. A direct_observation finding must cite exactly one scalar metric and its claim must use this exact format: Persisted metric <metric path after E#> = <JSON value>. Include the full numeric value exactly as shown in the packet. Use qualified_interpretation for prose claims. Directional association is not formal significance unless an inferential result is present. Qualify conclusions to the dataset, target, horizon, partition and method; do not claim causality, robustness, profitability or external generalization unless measured. Every active hypothesis must receive one appropriately qualified assessment or be marked inconclusive."),
                ("human", "Research and experiment packet:\n{packet}\n\nOn correction, fix only the validation issue described here while preserving scientifically supported content. Exact feedback:\n{feedback}\n\nOriginal response (empty on the first attempt):\n{previous_response}"),
            ])
            attempts = []
            accepted = None
            feedback = "None."
            previous_response = "None."
            for attempt in range(2):
                prompt_inputs = {"packet": json.dumps(packet, sort_keys=True, ensure_ascii=False), "feedback": feedback, "previous_response": previous_response}
                messages = prompt.format_messages(**prompt_inputs)
                runnable = prompt | interpretation_model.with_structured_output(schema, method="json_schema", include_raw=True)
                response = invoke_runnable(runnable, prompt_inputs, config=child_trace_config(config, run_name=f"scientific_interpretation_{attempt + 1}", metadata={"research_session_id": state["session_id"], "experiment_id": experiment.experiment_id}))
                trace_item = _structured_output_trace(response)
                trace_item["rendered_prompt"] = [{"role": message.type, "content": str(message.content)} for message in messages]
                attempts.append(trace_item)
                try:
                    parsed = LLM2AScientificInterpretation.model_validate(_groq_parsed(response))
                    assessments = parsed.hypothesis_assessments
                    if len({item.hypothesis_id for item in assessments}) != len(assessments) or {item.hypothesis_id for item in assessments} != set(active_ids):
                        raise ValueError("hypothesis_assessments must cover every active hypothesis exactly once")
                    known_evidence = set(reference_map)
                    all_refs = [*sum((item.evidence_refs for item in assessments), []), *sum((item.evidence_refs for item in parsed.findings), []), *sum((item.evidence_refs for item in parsed.uncertainties), [])]
                    if not set(all_refs).issubset(known_evidence):
                        raise ValueError("interpretation contains an unknown evidence reference")
                    for finding in parsed.findings:
                        if not set(finding.metric_refs).issubset(metric_map):
                            raise ValueError("finding contains a metric reference absent from persisted results")
                        if not set(finding.evidence_refs):
                            raise ValueError("findings must cite persisted evidence")
                        for metric_ref in finding.metric_refs:
                            if metric_map[metric_ref][0] not in _resolve_evidence_refs(finding.evidence_refs, reference_map):
                                raise ValueError("finding metric is not contained in its cited evidence")
                        if finding.nature == "direct_observation":
                            if len(finding.metric_refs) != 1:
                                raise ValueError("direct observations must cite exactly one persisted metric")
                            evidence_id, metric_name, metric_value = metric_map[finding.metric_refs[0]]
                            exact_claim = f"Persisted metric {metric_name} = {json.dumps(metric_value, sort_keys=True, allow_nan=False)}."
                            if finding.claim != exact_claim:
                                raise ValueError("direct observations must exactly state their cited persisted metric")
                    accepted = parsed
                    break
                except (ValidationError, ValueError, TypeError) as exc:
                    if attempt:
                        raise InterpretationError(f"scientific interpretation invalid after one correction: {exc}") from exc
                    feedback = str(exc)[:1200]
                    try:
                        previous_response = json.dumps(_groq_parsed(response), ensure_ascii=False, default=str)[:6000]
                    except Exception:
                        previous_response = str(response)[:6000]
            if accepted is None:
                raise InterpretationError("no valid scientific interpretation was produced")
            canonical_findings = []
            for item in accepted.findings:
                metrics = {metric_map[ref][1]: metric_map[ref][2] for ref in item.metric_refs}
                canonical_findings.append({
                    "claim": item.claim,
                    "evidence_ids": _resolve_evidence_refs(item.evidence_refs, reference_map),
                    "metrics": metrics,
                    "limitations": item.limitations,
                    "nature": item.nature,
                    "confidence": "uncertain" if item.nature == "qualified_interpretation" else "moderate",
                })
            interpretation_id = _stable_record_id("scientific-interpretation", state["session_id"], experiment.experiment_id)
            record = ScientificInterpretationRecord(
                interpretation_id=interpretation_id,
                experiment_id=experiment.experiment_id,
                graph_iteration=max(0, state.get("iteration", 1) - 1),
                evidence_ids=sorted({reference_map[ref] for ref in all_refs} or set(reference_map.values())),
                hypothesis_assessments=[item.model_dump(mode="json") | {"evidence_ids": _resolve_evidence_refs(item.evidence_refs, reference_map)} for item in accepted.hypothesis_assessments],
                findings=canonical_findings,
                uncertainties=[item.model_dump(mode="json") | {"evidence_ids": _resolve_evidence_refs(item.evidence_refs, reference_map)} for item in accepted.uncertainties],
                limitations=accepted.limitations,
                provenance={"provider_schema": "LLM2AScientificInterpretation", "attempt_count": len(attempts), "metric_references": {key: {"evidence_id": value[0], "metric": value[1]} for key, value in metric_map.items()}},
                accepted_at=datetime.now(UTC),
            )
            persisted = service.lifecycle.record_scientific_interpretation(state["session_id"], record)
            return {
                "scientific_interpretation_json": record.model_dump_json(),
                "scientific_interpretation_packet_json": json.dumps({"packet": packet, "attempts": attempts}, sort_keys=True, ensure_ascii=False, allow_nan=False),
                "status": "running",
                "last_session_version": persisted.state_version,
                "session_lifecycle_status": persisted.lifecycle_status,
            }
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def select_research_direction_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """LLM2B: select a research direction from persisted interpretation and trusted inventory."""
        try:
            session = _session_snapshot(service, state["session_id"])
            if not state.get("scientific_interpretation_json"):
                raise InterpretationError("strategy requires a persisted accepted interpretation")
            interpretation = ScientificInterpretationRecord.model_validate_json(state["scientific_interpretation_json"])
            if session.remaining_execution_budget <= 0:
                return {
                    "status": "running",
                    "controller_termination": True,
                    "stop_reason": "execution-attempt budget exhausted by controller; no scientific stop was selected",
                }
            context = runtime.context["execution_context"]
            evidence_map = _evidence_reference_map(set(interpretation.evidence_ids))
            evidence_reverse = {value: key for key, value in evidence_map.items()}
            uncertainty_map = {f"U{i}": item for i, item in enumerate(interpretation.uncertainties, 1)}
            limitation_map = {f"L{i}": item for i, item in enumerate(interpretation.limitations, 1)}
            templates = __import__("quant_agent.research.scientific_templates", fromlist=["ScientificTemplateRegistry"]).ScientificTemplateRegistry().all()
            capability_map = {f"C{i}": item for i, item in enumerate(templates, 1)}
            resource_values: dict[str, str] = {}
            for i, name in enumerate(sorted(set(map(str, context.dataset.columns)) | set(context.available_context_resources())), 1):
                resource_values[f"R{i}"] = name
            resources = [{"resource_ref": key, "identity": value, "kind": "dataset_column" if value in context.dataset.columns else "available_context_resource"} for key, value in resource_values.items()]
            capabilities = [{"capability_ref": key, "identifier": value.key, "question_family": value.family, "information": value.description, "prerequisites": list(value.preconditions), "limitations": list(value.assumptions)} for key, value in capability_map.items()]
            metrics = []
            for evidence_id in interpretation.evidence_ids:
                record = next(item for item in session.evidence if item.evidence_id == evidence_id)
                metrics.extend({"evidence_ref": evidence_reverse[evidence_id], "name": key, "value": value} for key, value in record.metrics.items())
            prior_questions = [item.plan.research_question for item in session.experiments[:-1]]
            packet = {
                "objective": session.objective,
                "current_question": next((item.plan.research_question for item in session.experiments if item.experiment_id == interpretation.experiment_id), ""),
                "iteration": interpretation.graph_iteration + 1,
                "remaining_experiment_budget": session.remaining_execution_budget,
                "interpretation": {
                    "hypothesis_assessments": interpretation.hypothesis_assessments,
                    "findings": interpretation.findings,
                    "uncertainties": [{"uncertainty_ref": key, **value} for key, value in uncertainty_map.items()],
                    "limitations": [{"limitation_ref": key, "statement": value} for key, value in limitation_map.items()],
                    "evidence": metrics,
                },
                "history": {"previous_questions": prior_questions, "accepted_findings": [item.model_dump(mode="json") for item in session.research_knowledge.findings[-8:]], "blocked_or_rejected_questions": [item.research_question for item in session.research_knowledge.blocked_proposals[-8:]]},
                "available_capabilities": capabilities,
                "available_resources": resources,
                "dataset": {"identity": context.dataset_id, "columns": list(map(str, context.dataset.columns)), "features": list(context.feature_columns or []), "target": context.target_column, "prediction_horizon": context.metadata.get("prediction_horizon"), "timestamp_range": [str(context.dataset[context.timestamp_column].min()), str(context.dataset[context.timestamp_column].max())], "synthetic": bool(context.metadata.get("synthetic"))},
            }
            schema = LLM2BResearchStrategyDecision.model_json_schema()
            _schema_reference_enums(schema, {"motivating_uncertainty_refs"}, sorted(uncertainty_map))
            _schema_reference_enums(schema, {"motivating_evidence_refs"}, sorted(evidence_map))
            _schema_reference_enums(schema, {"relevant_limitation_refs"}, sorted(limitation_map))
            _schema_reference_enums(schema, {"relevant_capability_refs"}, sorted(capability_map))
            _schema_reference_enums(schema, {"required_available_resource_refs"}, sorted(resource_values))
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are the research strategist. Choose one meaningful next research direction or stop. The supplied interpretation is accepted and must not be rewritten. Choose only among the exact supplied uncertainty, limitation, evidence, capability and resource references. A continuation is eligible only when its needed inputs and method are present in those inventories. Distinguish unavailable data or unsupported methods as unresolved limitations; never rename or substitute a resource. Do not specify signal formulas, method parameters, templates as a design, dependencies, or operations; LLM1 independently designs any accepted question. Do not force continuation or repeat prior questions."),
                ("human", "Trusted research packet:\n{packet}\n\nValidation feedback from the prior strategy proposal (if any):\n{feedback}\n\nPrior response (if any):\n{previous_response}"),
            ])
            feedback = "None."
            previous = "None."
            attempts = []
            chosen = None
            for attempt in range(2):
                prompt_inputs = {"packet": json.dumps(packet, sort_keys=True, ensure_ascii=False), "feedback": feedback, "previous_response": previous}
                messages = prompt.format_messages(**prompt_inputs)
                runnable = prompt | strategist_model.with_structured_output(schema, method="json_schema", include_raw=True)
                response = invoke_runnable(runnable, prompt_inputs, config=child_trace_config(config, run_name=f"research_strategy_{attempt + 1}", metadata={"research_session_id": state["session_id"], "experiment_id": interpretation.experiment_id}))
                item_trace = _structured_output_trace(response)
                item_trace["rendered_prompt"] = [{"role": message.type, "content": str(message.content)} for message in messages]
                attempts.append(item_trace)
                try:
                    parsed = LLM2BResearchStrategyDecision.model_validate(_groq_parsed(response))
                    if not set(parsed.motivating_uncertainty_refs).issubset(uncertainty_map):
                        raise ValueError("strategy references an unknown unresolved uncertainty")
                    if not set(parsed.motivating_evidence_refs).issubset(evidence_map):
                        raise ValueError("strategy references evidence outside the accepted interpretation")
                    if not set(parsed.relevant_limitation_refs).issubset(limitation_map):
                        raise ValueError("strategy references an unknown scientific limitation")
                    if not set(parsed.relevant_capability_refs).issubset(capability_map):
                        raise ValueError("strategy references an unavailable capability")
                    if not set(parsed.required_available_resource_refs).issubset(resource_values):
                        raise ValueError("strategy references an unavailable resource")
                    if parsed.decision == "continue" and parsed.next_question in prior_questions + [packet["current_question"]]:
                        raise ValueError("strategy repeats an already investigated question")
                    if parsed.decision == "stop" and limitation_map and not parsed.relevant_limitation_refs:
                        raise ValueError("stop must cite a remaining scientific limitation or uncertainty")
                    chosen = parsed
                    break
                except (ValidationError, ValueError, TypeError) as exc:
                    if attempt:
                        raise InterpretationError(f"research strategy invalid after one repair: {exc}") from exc
                    feedback = str(exc)[:1200]
                    try:
                        previous = json.dumps(_groq_parsed(response), ensure_ascii=False, default=str)[:4000]
                    except Exception:
                        previous = str(response)[:4000]
            if chosen is None:
                raise InterpretationError("no valid research strategy was produced")
            current_experiment_evidence = [item for item in session.evidence if item.originating_experiment_id == interpretation.experiment_id]
            strategy_evidence_ids = [evidence_map[ref] for ref in chosen.motivating_evidence_refs]
            canonical_evidence_ids = list(dict.fromkeys([*interpretation.evidence_ids, *strategy_evidence_ids]))
            canonical_assessments = [EvidenceAssessment(evidence_id=item.evidence_id, assessment=item.stance, rationale="Trusted execution evidence stance; scientific interpretation is recorded separately.") for item in current_experiment_evidence]
            canonical_findings = [InterpretationFinding(claim=item["claim"], evidence_ids=item["evidence_ids"], metrics=item.get("metrics", {}), limitations=item.get("limitations", []), nature=item.get("nature", "qualified_interpretation")) for item in interpretation.findings]
            canonical_uncertainties = [InterpretationUncertainty(question=item["question"], why_unresolved=item["why_unresolved"], evidence_ids=item.get("evidence_ids", []), experiment_type="To be selected by LLM1 if strategically pursued.") for item in interpretation.uncertainties]
            candidates = []
            decision = chosen.decision
            if decision == "continue":
                uncertainty = uncertainty_map[chosen.motivating_uncertainty_refs[0]]
                candidates = [FollowUpCandidate(
                    candidate_id=f"strategy-{hashlib.sha256(chosen.next_question.encode()).hexdigest()[:20]}",
                    research_question=chosen.next_question,
                    uncertainty_addressed=uncertainty["question"],
                    scientific_rationale=chosen.decision_rationale,
                    expected_information_value="uncertain",
                    required_data=[resource_values[ref] for ref in chosen.required_available_resource_refs],
                    required_capabilities=[capability_map[ref].key for ref in chosen.relevant_capability_refs],
                    evidence_ids=canonical_evidence_ids,
                )]
            canonical = ResearchInterpretation(
                decision=decision,
                rationale=chosen.decision_rationale,
                evidence_ids=canonical_evidence_ids,
                unresolved_questions=[item.question for item in canonical_uncertainties],
                next_research_question=chosen.next_question or packet["current_question"],
                next_context=(f"Expected information: {chosen.expected_information}\n" f"Strategy rationale: {chosen.decision_rationale}\n" f"Relevant limitations: {[limitation_map[item] for item in chosen.relevant_limitation_refs]}"),
                evidence_assessments=canonical_assessments,
                established_findings=canonical_findings,
                remaining_uncertainties=canonical_uncertainties,
                hypothesis_assessments=[HypothesisAssessmentProposal(**{key: value for key, value in item.items() if key in {"hypothesis_id", "assessment", "rationale", "evidence_ids"}}) for item in interpretation.hypothesis_assessments],
                follow_up_candidates=candidates,
                continuation_rationale=chosen.decision_rationale,
            )
            scientific_packet = json.loads(state.get("scientific_interpretation_packet_json", "{}"))
            return {
                "interpretation_json": canonical.model_dump_json(),
                "interpretation_packet_json": json.dumps({"scientific_interpretation": scientific_packet, "strategy_packet": packet}, sort_keys=True, ensure_ascii=False, allow_nan=False),
                "interpretation_attempts_json": json.dumps({"llm2a": scientific_packet.get("attempts", []), "llm2b": attempts}, sort_keys=True, ensure_ascii=False, allow_nan=False),
                "strategy_attempts_json": json.dumps(attempts, sort_keys=True, ensure_ascii=False, allow_nan=False),
                "strategy_packet_json": json.dumps(packet, sort_keys=True, ensure_ascii=False, allow_nan=False),
                "status": "running",
            }
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def persist_decision_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
        config: RunnableConfig,
    ) -> dict[str, Any]:
        try:
            interpretation_value = ResearchInterpretation.model_validate_json(
                state["interpretation_json"]
            )
            thread_id = config.get("configurable", {}).get("thread_id")
            if not isinstance(thread_id, str) or not thread_id:
                raise InterpretationError("a non-empty LangGraph thread_id is required")
            revision_record = (
                _build_hypothesis_revision(
                    service,
                    state["session_id"],
                    interpretation_value,
                    state.get("active_hypothesis_ids", state["hypothesis_ids"]),
                )
                if interpretation_value.hypothesis_revision is not None
                else None
            )
            interpretation_context = json.loads(state.get("interpretation_packet_json", "{}"))
            interpretation_context["interpretation_attempts"] = json.loads(
                state.get("interpretation_attempts_json", "[]")
            )
            action_id, session = _record_interpretation_decision(
                service,
                interpretation_value,
                session_id=state["session_id"],
                thread_id=thread_id,
                iteration=state.get("iteration", 0),
                hypothesis_revision=revision_record,
                context_snapshot=interpretation_context,
                active_hypothesis_ids=state.get("active_hypothesis_ids", state["hypothesis_ids"]),
            )
            from quant_agent.research.intent_compiler import CompilerContext
            from quant_agent.research.research_feasibility import assess_research_feasibility

            execution_context = runtime.context["execution_context"]
            compiler_context = CompilerContext.from_execution_context(execution_context)
            registry = service.lifecycle.operation_registry
            candidate_feasibility = {
                candidate.candidate_id: assess_research_feasibility(
                    research_question=candidate.research_question,
                    context=compiler_context,
                    registry=registry,
                    required_data=candidate.required_data,
                    required_capabilities=candidate.required_capabilities,
                    remaining_budget=session.remaining_execution_budget,
                    completed_experiments=session.experiments,
                ).model_dump()
                for candidate in interpretation_value.follow_up_candidates
            }
            interpretation_context["candidate_feasibility"] = candidate_feasibility
            knowledge_update = _knowledge_update_from_interpretation(
                interpretation_value,
                session,
                experiment_id=state["last_experiment_id"],
                iteration=state.get("iteration", 0),
                candidate_feasibility=candidate_feasibility,
            )
            session = service.lifecycle.update_research_knowledge(
                state["session_id"], knowledge_update
            )
            revision = interpretation_value.hypothesis_revision
            return {
                "active_action_id": action_id,
                "graph_thread_id": _record_thread_id(thread_id),
                "last_session_version": session.state_version,
                "session_lifecycle_status": session.lifecycle_status,
                **(
                    {"active_hypothesis_ids": [revision_record.hypothesis_id]}
                    if revision_record is not None
                    else {}
                ),
            }
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def stop_node(state: AdaptiveResearchState, config: RunnableConfig) -> dict[str, Any]:
        session = _session_snapshot(service, state["session_id"])
        reason = state.get("stop_reason") or "interpreter selected stop"
        action_id = state.get("active_action_id")
        if action_id:
            action = next((item for item in session.actions if item.action_id == action_id), None)
            if action is not None and action.status == "accepted" and action.action_type == "stop":
                session = service.lifecycle.update_action(
                    state["session_id"], action_id, "completed", recovery_note=reason
                )
        synthesis_trace: dict[str, Any] = {}
        session = _finalize_research(
            service,
            interpretation_model,
            state,
            reason=reason,
            lifecycle_status="stopped",
            synthesis_trace=synthesis_trace,
            config=config,
            use_accepted_interpretation=use_accepted_interpretation_for_final_report,
        )
        return {
            "status": session.lifecycle_status,
            "stop_reason": session.stopping_reason or reason,
            "session_lifecycle_status": session.lifecycle_status,
            "remaining_execution_budget": session.remaining_execution_budget,
            "last_session_version": session.state_version,
            "final_synthesis_trace_json": json.dumps(
                synthesis_trace, sort_keys=True, ensure_ascii=False, allow_nan=False
            ),
        }

    def finish_node(state: AdaptiveResearchState, config: RunnableConfig) -> dict[str, Any]:
        reason = state.get("stop_reason") or "adaptive loop bound or lifecycle budget reached"
        _reject_accepted_action(
            service,
            state["session_id"],
            state.get("active_action_id"),
            f"action was not executed because the graph finished: {reason}",
        )
        # Graph termination at its iteration bound does not stop the research session.
        session = _session_snapshot(service, state["session_id"])
        synthesis_trace: dict[str, Any] = {}
        session = _finalize_research(
            service,
            interpretation_model,
            state,
            reason=session.stopping_reason or reason,
            lifecycle_status="completed",
            synthesis_trace=synthesis_trace,
            config=config,
            use_accepted_interpretation=use_accepted_interpretation_for_final_report,
        )
        return {
            "status": session.lifecycle_status,
            "stop_reason": reason,
            "session_lifecycle_status": session.lifecycle_status,
            "remaining_execution_budget": session.remaining_execution_budget,
            "last_session_version": session.state_version,
            "final_synthesis_trace_json": json.dumps(
                synthesis_trace, sort_keys=True, ensure_ascii=False, allow_nan=False
            ),
        }

    def finalize_failure_node(
        state: AdaptiveResearchState, config: RunnableConfig
    ) -> dict[str, Any]:
        reason = state.get("error") or state.get("stop_reason") or "adaptive workflow terminated"
        try:
            _reject_accepted_action(
                service, state["session_id"], state.get("active_action_id"), reason
            )
            current = _session_snapshot(service, state["session_id"])
            # Before the first hypothesis there is no honest scientific synthesis
            # to persist. Close the lifecycle as failed; the CLI writes a factual
            # failure report from this durable session snapshot.
            if not current.hypotheses:
                session = service.lifecycle.fail(state["session_id"], reason)
                return {
                    "status": "failed",
                    "stop_reason": session.stopping_reason or reason,
                    "session_lifecycle_status": "failed",
                    "remaining_execution_budget": session.remaining_execution_budget,
                    "last_session_version": session.state_version,
                    "error": state.get("error") or reason,
                    "final_synthesis_trace_json": json.dumps(
                        {"model_invoked": False, "status": "not_applicable_no_hypothesis"},
                        sort_keys=True,
                        ensure_ascii=False,
                    ),
                }
            synthesis_trace: dict[str, Any] = {}
            session = _finalize_research(
                service,
                interpretation_model,
                state,
                reason=reason,
                lifecycle_status="failed",
                synthesis_trace=synthesis_trace,
                config=config,
                use_accepted_interpretation=use_accepted_interpretation_for_final_report,
            )
            return {
                "status": session.lifecycle_status,
                "stop_reason": session.stopping_reason or reason,
                "session_lifecycle_status": session.lifecycle_status,
                "remaining_execution_budget": session.remaining_execution_budget,
                "last_session_version": session.state_version,
                "error": state.get("error") or (reason if state.get("status") == "failed" else ""),
                "final_synthesis_trace_json": json.dumps(
                    synthesis_trace, sort_keys=True, ensure_ascii=False, allow_nan=False
                ),
            }
        except Exception as exc:
            return {"status": "failed", "error": f"{reason}; finalization failed: {exc}"}

    graph.add_node("load", load_node)
    graph.add_node("plan", plan_node)
    graph.add_node("validate", validate_node)
    graph.add_node("execute", execute_node)
    graph.add_node("interpret", interpret_node)
    graph.add_node("interpret_evidence", interpret_evidence_node)
    graph.add_node("select_research_direction", select_research_direction_node)
    graph.add_node("persist_decision", persist_decision_node)
    graph.add_node("stop", stop_node)
    graph.add_node("finish", finish_node)
    graph.add_node("finalize_failure", finalize_failure_node)
    graph.add_edge(START, "load")
    graph.add_conditional_edges(
        "load", _load_route, {"plan": "plan", "finalize": "finalize_failure", "end": END}
    )
    graph.add_conditional_edges(
        "plan", _status_route, {"continue": "validate", "end": "finalize_failure"}
    )
    graph.add_conditional_edges(
        "validate", _status_route, {"continue": "execute", "end": "finalize_failure"}
    )
    graph.add_conditional_edges(
        "execute",
        _execute_route,
        {"interpret": "interpret_evidence" if decomposed_interpretation else "interpret", "finalize": "finalize_failure"},
    )
    if decomposed_interpretation:
        graph.add_conditional_edges(
            "interpret_evidence",
            lambda state: "strategy" if state.get("status") == "running" else "end",
            {"strategy": "select_research_direction", "end": "finalize_failure"},
        )
        graph.add_conditional_edges(
            "select_research_direction",
            lambda state: "finish" if state.get("controller_termination") else "persist" if state.get("status") == "running" else "end",
            {"persist": "persist_decision", "finish": "finish", "end": "finalize_failure"},
        )
    else:
        graph.add_conditional_edges(
            "interpret",
            lambda state: "persist" if state.get("status") == "running" else "end",
            {"persist": "persist_decision", "end": "finalize_failure"},
        )
    graph.add_conditional_edges(
        "persist_decision",
        lambda state: _interpret_route(state, service),
        {"plan": "plan", "stop": "stop", "finish": "finish", "finalize": "finalize_failure"},
    )
    graph.add_edge("stop", END)
    graph.add_edge("finish", END)
    graph.add_edge("finalize_failure", END)
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
        interrupt_after=interrupt_after,
    )


def _load_route(state: AdaptiveResearchState) -> str:
    if state.get("status") == "running":
        return "plan"
    return (
        "finalize" if state.get("session_lifecycle_status") or state.get("initialized") else "end"
    )


def _status_route(state: AdaptiveResearchState) -> str:
    return "continue" if state.get("status") == "running" else "end"


def _execute_route(state: AdaptiveResearchState) -> str:
    if state.get("status") != "running":
        return "finalize"
    try:
        current_plan = ExperimentPlan.model_validate_json(state["current_plan_json"])
    except (KeyError, ValidationError):
        return "finalize"
    has_matching_record = state.get("last_experiment_id") == str(current_plan.experiment_id)
    return (
        "interpret"
        if has_matching_record
        and state.get("last_execution_status") in {"succeeded", "partial"}
        else "finalize"
    )


def _interpret_route(state: AdaptiveResearchState, service: ResearchRequestService) -> str:
    if state.get("status") != "running":
        return "finalize"
    try:
        interpretation_value = ResearchInterpretation.model_validate_json(
            state["interpretation_json"]
        )
    except (KeyError, ValidationError):
        return "finalize"
    if interpretation_value.decision == "stop":
        return "stop"
    if state.get("iteration", 0) >= state["max_iterations"]:
        return "finish"
    session = _session_snapshot(service, state["session_id"])
    if session.lifecycle_status != "active" or session.remaining_execution_budget <= 0:
        return "finish"
    return "plan"


def _find_experiment(session: ResearchSessionRecord, experiment_id: str):
    return next((item for item in session.experiments if item.experiment_id == experiment_id), None)


def _execution_state_update(
    state: AdaptiveResearchState,
    session: ResearchSessionRecord,
    record: Any,
) -> dict[str, Any]:
    experiment_hypotheses = list(getattr(record, "hypothesis_ids", []) or [])
    initial_hypotheses = list(state.get("hypothesis_ids", [])) or experiment_hypotheses
    return {
        "hypothesis_ids": initial_hypotheses,
        "active_hypothesis_ids": experiment_hypotheses
        or state.get("active_hypothesis_ids", initial_hypotheses),
        "iteration": state.get("iteration", 0) + 1,
        "last_experiment_id": record.experiment_id,
        "last_execution_status": record.execution_status,
        "last_session_version": session.state_version,
        "remaining_execution_budget": session.remaining_execution_budget,
        "session_lifecycle_status": session.lifecycle_status,
        "status": "uncertain" if record.execution_status == "uncertain" else "running",
        "error": record.failure_details or "",
    }


def _reject_accepted_action(
    service: ResearchRequestService,
    session_id: str,
    action_id: str | None,
    reason: str,
    *,
    planning_trace: dict[str, Any] | None = None,
) -> ResearchSessionRecord | None:
    if not action_id:
        return None
    session = _session_snapshot(service, session_id)
    action = next((item for item in session.actions if item.action_id == action_id), None)
    if action is None or action.status != "accepted":
        return session
    return service.lifecycle.update_action(
        session_id,
        action_id,
        "rejected",
        error=reason[:5000],
        planning_trace=planning_trace,
    )


def _reconcile_action_outcome(
    service: ResearchRequestService,
    state: AdaptiveResearchState,
    session: ResearchSessionRecord,
    experiment: Any,
) -> dict[str, Any]:
    action_id = state.get("active_action_id")
    if not action_id:
        return {}
    action = next((item for item in session.actions if item.action_id == action_id), None)
    if action is None:
        raise ResearchLifecycleError("execution action is missing from persisted session")
    if action.experiment_id not in {None, experiment.experiment_id}:
        raise ResearchLifecycleError("execution action is linked to a different experiment")
    action_status = action.status
    terminal_status = {
        "succeeded": "completed",
        "partial": "partial",
        "failed": "failed",
        "uncertain": "uncertain",
    }.get(experiment.execution_status)
    terminal_action_states = {
        "rejected",
        "completed",
        "partial",
        "failed",
        "interrupted",
        "uncertain",
    }
    if action_status in terminal_action_states:
        if terminal_status and action_status != terminal_status:
            raise ResearchLifecycleError(
                "terminal execution action status conflicts with persisted experiment"
            )
    elif terminal_status:
        session = service.lifecycle.update_action(
            state["session_id"],
            action_id,
            terminal_status,
            experiment_id=experiment.experiment_id,
            error=experiment.failure_details,
            recovery_note=(
                "Reconciled against the persisted experiment record."
                if experiment.execution_status == "failed" and not experiment.failure_details
                else None
            ),
        )
    return {
        "last_session_version": session.state_version,
        "session_lifecycle_status": session.lifecycle_status,
        "remaining_execution_budget": session.remaining_execution_budget,
    }


def _reconcile_action_state(
    service: ResearchRequestService,
    state: AdaptiveResearchState,
    graph_update: dict[str, Any],
) -> dict[str, Any]:
    experiment_id = graph_update.get("last_experiment_id")
    execution_status = graph_update.get("last_execution_status")
    if experiment_id and execution_status in {"succeeded", "partial", "failed", "uncertain"}:
        session = _session_snapshot(service, state["session_id"])
        experiment = _find_experiment(session, experiment_id)
        if experiment is not None:
            graph_update.update(_reconcile_action_outcome(service, state, session, experiment))
            return graph_update
    try:
        _reject_accepted_action(
            service,
            state["session_id"],
            state.get("active_action_id"),
            graph_update.get("error", "execution was rejected before an experiment was persisted"),
        )
    except Exception as action_error:
        graph_update["error"] = (
            f"{graph_update.get('error', 'execution failed')}; "
            f"action reconciliation failed: {type(action_error).__name__}: {action_error}"
        )
    return graph_update


def _reload_failed_execution(
    service: ResearchRequestService,
    state: AdaptiveResearchState,
    experiment_id: str,
    error: BaseException,
) -> dict[str, Any]:
    """Reconcile execute exceptions with lifecycle records before routing onward."""
    try:
        session = _session_snapshot(service, state["session_id"])
        record = _find_experiment(session, experiment_id)
        if record is not None and record.execution_status == "running":
            session = service.lifecycle.recover_incomplete(
                state["session_id"], experiment_id=experiment_id
            )
            record = _find_experiment(session, experiment_id)
        if record is not None and record.execution_status in {
            "failed",
            "succeeded",
            "partial",
            "uncertain",
        }:
            update = _execution_state_update(state, session, record)
            update["error"] = f"{type(error).__name__}: {error}"
            return update
        return {
            "status": "stopped" if session.lifecycle_status != "active" else "failed",
            "stop_reason": session.stopping_reason or "execution was rejected before reservation",
            "error": f"{type(error).__name__}: {error}",
            "last_execution_status": "",
            "last_experiment_id": "",
            "session_lifecycle_status": session.lifecycle_status,
            "remaining_execution_budget": session.remaining_execution_budget,
            "last_session_version": session.state_version,
        }
    except Exception as reconciliation_error:
        return {
            "status": "failed",
            "error": (
                f"{type(error).__name__}: {error}; lifecycle reconciliation failed: "
                f"{type(reconciliation_error).__name__}: {reconciliation_error}"
            ),
        }


def _next_context(
    state: AdaptiveResearchState, interpretation_value: ResearchInterpretation
) -> str:
    reference_map = _evidence_reference_map(set(interpretation_value.evidence_ids))
    evidence_refs = [
        reference
        for reference, evidence_id in reference_map.items()
        if evidence_id in set(interpretation_value.evidence_ids)
    ]
    packet = {
        "previous_research_question": state.get("current_objective", state["objective"]),
        "decision": interpretation_value.decision,
        "rationale": interpretation_value.rationale,
        "evidence_refs": evidence_refs,
        "unresolved_questions": interpretation_value.unresolved_questions,
        "next_context": interpretation_value.next_context,
    }
    encoded = json.dumps(packet, sort_keys=True, ensure_ascii=False, allow_nan=False)
    base = state.get("current_context", state["context"])
    wrapper_length = len("\n<prior_interpretation_json>\n</prior_interpretation_json>")
    if len(base) + len(encoded) + wrapper_length > 24000:
        raise ValueError(
            "prior interpretation and caller context exceed the planning context limit"
        )
    return f"{base}\n<prior_interpretation_json>\n{encoded}\n</prior_interpretation_json>"


def _interpretation_repair(
    error: str, reference_map: dict[str, str], allowed_ids: set[str]
) -> dict[str, Any]:
    """Bound one targeted correction for malformed or ungrounded structured output."""
    return {
        "error": error[:2000],
        "allowed_evidence_refs": sorted(
            reference
            for reference, evidence_id in reference_map.items()
            if evidence_id in allowed_ids
        ),
        "instruction": (
            "You are correcting a quantitative research interpretation. Correct the exact error "
            "above while preserving supported conclusions. Return a complete ResearchInterpretation. "
            "The allowed_evidence_refs are invocation-local evidence references only; experiment_id, "
            "action_id, decision_id, artifact_id, operation names, and hypothesis IDs are different "
            "record identifiers and must not be cited as evidence. Copy only E references from the "
            "allowed_evidence_refs list and provide one assessment per cited reference. Set "
            "hypothesis_revision to null unless you can provide every required revision field; "
            "an experiment-design change does not require changing the financial hypothesis. "
            "Do not invent results or change a valid conclusion merely to satisfy formatting. "
            + (
                "No p-value or confidence interval is present in current experiment metrics: "
                "state that statistical significance cannot be established; do not make an "
                "affirmative significance claim."
                if "significance" in error.casefold()
                else ""
            )
        ),
    }


def _structured_output_trace(response: Any) -> dict[str, Any]:
    """Bound raw and parsed model output so accepted/failing interpretation attempts are inspectable."""
    if not isinstance(response, dict):
        return {"response_type": type(response).__name__, "response": str(response)[:8000]}
    raw = response.get("raw")
    content = getattr(raw, "content", None)
    parsed = response.get("parsed")
    if hasattr(parsed, "model_dump"):
        parsed = parsed.model_dump(mode="json")
    if not isinstance(parsed, (dict, list, str, int, float, bool, type(None))):
        parsed = str(parsed)[:8000]
    if content is not None and not isinstance(content, (dict, list, str, int, float, bool)):
        content = str(content)
    encoded_content = (
        json.dumps(content, ensure_ascii=False, allow_nan=False) if content is not None else ""
    )
    return {
        "raw_output": encoded_content[:8000],
        "parsed": parsed,
        "parsing_error": str(response.get("parsing_error"))[:2000]
        if response.get("parsing_error") is not None
        else None,
    }


def _claims_statistical_significance(value: Any) -> bool:
    """Detect affirmative significance claims in structured narrative fields."""
    pattern = re.compile(
        r"\b(?:statistically significant|significant (?:association|relationship|effect|difference|result)|"
        r"significance (?:is|was) established|p[- ]?value\s*(?:=|<|>))\b",
        re.IGNORECASE,
    )
    negation = re.compile(
        r"\b(?:not|no|without|cannot|can't|unable to|fails? to|does not|do not)\b",
        re.IGNORECASE,
    )
    prospective = re.compile(
        r"\b(?:whether|test(?:ing)?|assess(?:ing)?|evaluat(?:e|ing)|determin(?:e|ing)|"
        r"investigat(?:e|ing)|could|would|might|can)\b",
        re.IGNORECASE,
    )
    narrative_keys = {"rationale", "summary", "interpretation", "conclusion"}

    def strings(item: Any, key: str | None = None) -> list[str]:
        if isinstance(item, str) and key in narrative_keys:
            return [item]
        if isinstance(item, dict):
            return [
                part
                for child_key, child in item.items()
                for part in strings(child, str(child_key).casefold())
            ]
        if isinstance(item, list):
            return [part for child in item for part in strings(child, key)]
        return []

    for text in strings(value):
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if (
                pattern.search(sentence)
                and not negation.search(sentence)
                and not prospective.search(sentence)
            ):
                return True
    return False


def _contains_inferential_result(value: Any) -> bool:
    """Require a persisted p-value or confidence interval before allowing significance claims."""
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).casefold().replace("_", "").replace("-", "")
            if "pvalue" in normalized and _finite_probability(item):
                return True
            if normalized in {"confidenceinterval", "ci", "ci95", "confidenceinterval95"}:
                if (
                    isinstance(item, (list, tuple))
                    and len(item) >= 2
                    and all(_finite_number(bound) for bound in item[:2])
                ):
                    return True
                if isinstance(item, dict) and all(
                    _finite_number(item.get(bound)) for bound in ("lower", "upper")
                ):
                    return True
            if _contains_inferential_result(item):
                return True
    elif isinstance(value, list):
        return any(_contains_inferential_result(item) for item in value)
    return False


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _finite_probability(value: Any) -> bool:
    return _finite_number(value) and 0 <= value <= 1


@contextmanager
def sqlite_checkpointer(path: str | Path):
    """Yield the supported durable SQLite saver; keep it open while using the compiled graph."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        saver.setup()
        yield saver


__all__ = [
    "AdaptiveResearchInput",
    "AdaptiveResearchRuntime",
    "AdaptiveResearchState",
    "InterpretationError",
    "ResearchInterpretation",
    "build_adaptive_research_graph",
    "sqlite_checkpointer",
]
