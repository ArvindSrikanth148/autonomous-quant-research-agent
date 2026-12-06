"""Pure validation and append-preserving updates for session research knowledge."""
from __future__ import annotations

from typing import Any

from quant_agent.schemas.research_knowledge import (
    HypothesisAssessmentRevision, ResearchKnowledgeState, ResearchKnowledgeUpdate,
)


class ResearchKnowledgeError(ValueError):
    """A proposed knowledge update is unsupported by persisted session records."""


def apply_research_knowledge_update(
    current_state: ResearchKnowledgeState,
    proposed_update: ResearchKnowledgeUpdate,
    *,
    persisted_evidence: list[Any],
    persisted_experiments: list[Any],
    hypothesis_ids: set[str],
) -> ResearchKnowledgeState:
    """Validate all references and deterministically merge without deleting history."""
    evidence_by_id = {_get(item, "evidence_id"): item for item in persisted_evidence}
    experiments_by_id = {_get(item, "experiment_id"): item for item in persisted_experiments}

    def evidence(ids: list[str], label: str) -> list[Any]:
        if len(ids) != len(set(ids)):
            raise ResearchKnowledgeError(f"{label} contains duplicate evidence IDs")
        unknown = sorted(set(ids) - set(evidence_by_id))
        if unknown:
            raise ResearchKnowledgeError(f"{label} cites evidence absent from this session: {unknown}")
        return [evidence_by_id[item] for item in ids]

    hypotheses = {item.hypothesis_id: item for item in current_state.hypotheses}
    for proposed in proposed_update.hypotheses:
        if proposed.hypothesis_id not in hypothesis_ids:
            raise ResearchKnowledgeError(f"unknown hypothesis ID {proposed.hypothesis_id!r}")
        if proposed.hypothesis_id not in hypotheses:
            hypotheses[proposed.hypothesis_id] = proposed
            existing = proposed.model_copy(update={"assessment": "untested", "assessment_history": []})
        else:
            existing = hypotheses[proposed.hypothesis_id]
            if existing.statement != proposed.statement:
                raise ResearchKnowledgeError("hypothesis knowledge cannot silently replace its statement")
        supporting = evidence(proposed.supporting_evidence_ids, "supporting evidence")
        contradicting = evidence(proposed.contradicting_evidence_ids, "contradicting evidence")
        for item in supporting:
            if _get(item, "stance") != "supports" or proposed.hypothesis_id not in _get(item, "hypothesis_ids", []):
                raise ResearchKnowledgeError("supporting evidence stance/hypothesis does not match")
        for item in contradicting:
            if _get(item, "stance") != "contradicts" or proposed.hypothesis_id not in _get(item, "hypothesis_ids", []):
                raise ResearchKnowledgeError("contradicting evidence stance/hypothesis does not match")
        history = list(existing.assessment_history)
        if proposed.assessment != existing.assessment:
            cited = list(dict.fromkeys([
                *proposed.assessment_evidence_ids, *proposed.supporting_evidence_ids,
                *proposed.contradicting_evidence_ids,
            ]))
            if not cited and proposed.assessment != "untested":
                raise ResearchKnowledgeError("an assessed hypothesis requires persisted evidence")
            evidence(cited, "hypothesis assessment")
            history.append(HypothesisAssessmentRevision(
                assessment=proposed.assessment,
                evidence_ids=cited,
                rationale="Validated model-proposed assessment; not a calibrated probability.",
            ))
        hypotheses[proposed.hypothesis_id] = existing.model_copy(update={
            "assessment": proposed.assessment,
            "assessment_evidence_ids": list(dict.fromkeys([
                *existing.assessment_evidence_ids, *proposed.assessment_evidence_ids
            ])),
            "assessment_rationale": proposed.assessment_rationale or existing.assessment_rationale,
            "assessment_history": history,
            "supporting_evidence_ids": list(dict.fromkeys([
                *existing.supporting_evidence_ids, *proposed.supporting_evidence_ids
            ])),
            "contradicting_evidence_ids": list(dict.fromkeys([
                *existing.contradicting_evidence_ids, *proposed.contradicting_evidence_ids
            ])),
            "unresolved_questions": list(dict.fromkeys([
                *existing.unresolved_questions, *proposed.unresolved_questions
            ])),
        })

    findings = _merge_by_id(current_state.findings, proposed_update.findings, "finding_id", "finding")
    for finding in proposed_update.findings:
        cited = evidence(finding.evidence_ids, "finding")
        for metric_name, metric_value in finding.metrics.items():
            if not any(
                metric_name in _get(item, "metrics", {})
                and _get(item, "metrics", {}).get(metric_name) == metric_value
                for item in cited
            ):
                raise ResearchKnowledgeError(
                    f"finding metric {metric_name!r} does not match cited persisted evidence"
                )
    questions = _merge_by_id(current_state.unresolved_questions, proposed_update.unresolved_questions, "question_id", "question")
    for item in proposed_update.unresolved_questions:
        evidence(item.evidence_ids, "research question")
    assumptions = _merge_by_id(current_state.assumptions, proposed_update.assumptions, "assumption_id", "assumption")
    for item in proposed_update.assumptions:
        evidence(item.evidence_ids, "assumption")
        if item.status != "untested" and not item.evidence_ids:
            raise ResearchKnowledgeError("tested assumptions require persisted evidence")
    blocked = _merge_by_id(current_state.blocked_proposals, proposed_update.blocked_proposals, "proposal_id", "blocked proposal")
    candidates = _merge_by_id(current_state.candidate_follow_ups, proposed_update.candidate_follow_ups, "candidate_id", "candidate follow-up")
    for item in proposed_update.candidate_follow_ups:
        evidence(item.evidence_ids, "candidate follow-up")
        if item.hypothesis_id is not None and item.hypothesis_id not in hypothesis_ids:
            raise ResearchKnowledgeError("candidate follow-up references an unknown hypothesis")
    dependencies = _merge_by_id(current_state.experiment_dependencies, proposed_update.experiment_dependencies, "experiment_id", "experiment dependency")
    for item in dependencies:
        if item.experiment_id not in experiments_by_id:
            raise ResearchKnowledgeError(f"dependency references unknown experiment {item.experiment_id!r}")
        unknown = set(item.depends_on_experiment_ids) - set(experiments_by_id)
        if unknown:
            raise ResearchKnowledgeError(f"dependency references unknown experiments: {sorted(unknown)}")
        if not set(item.hypothesis_ids).issubset(hypothesis_ids):
            raise ResearchKnowledgeError("dependency references unknown hypotheses")

    merged = ResearchKnowledgeState(
        schema_version="1.0", revision=current_state.revision,
        completed_experiment_ids=list(dict.fromkeys([
            *current_state.completed_experiment_ids,
            *[_get(item, "experiment_id") for item in persisted_experiments
              if _get(item, "execution_status") in {"succeeded", "partial"}],
        ])),
        dataset_limitations=list(dict.fromkeys([
            *current_state.dataset_limitations, *proposed_update.dataset_limitations,
        ])),
        hypotheses=list(hypotheses.values()), findings=findings,
        unresolved_questions=questions, assumptions=assumptions,
        blocked_proposals=blocked, candidate_follow_ups=candidates,
        experiment_dependencies=dependencies,
    )
    _validate_all_state_references(merged, evidence_by_id, experiments_by_id, hypothesis_ids)
    if merged.model_dump(mode="json") == current_state.model_dump(mode="json"):
        return current_state
    return merged.model_copy(update={"revision": current_state.revision + 1})


def _merge_by_id(existing: list[Any], incoming: list[Any], id_field: str, label: str) -> list[Any]:
    output = list(existing)
    by_id = {_get(item, id_field): item for item in existing}
    for item in incoming:
        item_id = _get(item, id_field)
        prior = by_id.get(item_id)
        if prior is None:
            by_id[item_id] = item
            output.append(item)
        elif prior.model_dump(mode="json") != item.model_dump(mode="json"):
            raise ResearchKnowledgeError(f"{label} ID {item_id!r} already exists with different content")
    return output


def _validate_all_state_references(state: ResearchKnowledgeState, evidence: dict[str, Any], experiments: dict[str, Any], hypothesis_ids: set[str]) -> None:
    if set(state.completed_experiment_ids) - set(experiments):
        raise ResearchKnowledgeError("knowledge state contains an unknown completed experiment")
    for hypothesis in state.hypotheses:
        if hypothesis.hypothesis_id not in hypothesis_ids:
            raise ResearchKnowledgeError("knowledge state contains a hypothesis outside the session")
        ids = set(hypothesis.supporting_evidence_ids + hypothesis.contradicting_evidence_ids)
        ids.update(hypothesis.assessment_evidence_ids)
        ids.update(evidence_id for revision in hypothesis.assessment_history for evidence_id in revision.evidence_ids)
        if ids - set(evidence):
            raise ResearchKnowledgeError("knowledge state contains evidence outside the session")
    for finding in state.findings:
        if set(finding.evidence_ids) - set(evidence):
            raise ResearchKnowledgeError("knowledge finding contains evidence outside the session")
    for item in state.unresolved_questions + state.assumptions + state.candidate_follow_ups:
        if set(item.evidence_ids) - set(evidence):
            raise ResearchKnowledgeError("knowledge item contains evidence outside the session")
    for item in state.experiment_dependencies:
        if item.experiment_id not in experiments or set(item.depends_on_experiment_ids) - set(experiments):
            raise ResearchKnowledgeError("knowledge dependencies must refer to persisted experiments")


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


__all__ = ["ResearchKnowledgeError", "apply_research_knowledge_update"]
