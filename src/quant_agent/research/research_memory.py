"""Deterministic retrieval and bounded rendering for persisted research knowledge."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from quant_agent.schemas.research_knowledge import ResearchKnowledgeState
from quant_agent.schemas.research_design import ResearchDesign


@dataclass(frozen=True)
class ResearchMemoryPacket:
    text: str
    references: dict[str, str]
    selected_count: int
    omitted_count: int
    design_fingerprint: str
    artifact_references: dict[str, str] = None


def design_fingerprint(
    design: ResearchDesign, *, dataset_id: str | None = None,
    template_registry: object | None = None,
) -> str:
    """Canonical identity for a scientific design, optionally bound to its dataset.

    Presentation labels and packet-local aliases do not change scientific identity.
    Template versions are included so changed trusted lowerings are distinguishable.
    """
    payload = design.model_dump(mode="json", exclude={"name", "memory_references"})
    if dataset_id is not None:
        payload["dataset_id"] = dataset_id
    from quant_agent.research.scientific_templates import ScientificTemplateRegistry
    catalog = template_registry if template_registry is not None else ScientificTemplateRegistry()
    payload["template_versions"] = {}
    for item in design.analyses:
        try:
            payload["template_versions"][item.template] = catalog.get(item.template).version
        except ValueError:
            payload["template_versions"][item.template] = "unversioned"
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def render_research_memory(
    state: ResearchKnowledgeState,
    objective: str,
    *,
    max_chars: int = 6000,
    prior_design_fingerprints: Iterable[str] = (),
    design: ResearchDesign | None = None,
    experiments: Iterable[Any] = (),
    evidence: Iterable[Any] = (),
    artifacts: Iterable[Mapping[str, Any]] = (),
) -> ResearchMemoryPacket:
    """Retrieve relevant persisted facts in deterministic order under a hard budget.

    Internal persistence IDs stay out of model-facing text. Scoped references M1...
    can be resolved from the returned packet mapping by the trusted caller.
    """
    if max_chars < 256:
        raise ValueError("max_chars must be at least 256")
    terms = set(re.findall(r"[a-z0-9_]+", objective.lower()))
    records: list[tuple[int, str, str, str]] = []
    support_weight: dict[str, int] = {}
    for hypothesis in state.hypotheses:
        for evidence_id in hypothesis.supporting_evidence_ids:
            support_weight[evidence_id] = max(support_weight.get(evidence_id, 0), 2)
        for evidence_id in hypothesis.contradicting_evidence_ids:
            support_weight[evidence_id] = max(support_weight.get(evidence_id, 0), 5)
    for item in state.findings:
        evidence_weight = max((support_weight.get(ref, 0) for ref in item.evidence_ids), default=0)
        label = "Contradictory finding" if evidence_weight >= 5 else "Supporting finding" if evidence_weight else "Finding"
        text = f"{label}: {item.claim}; metrics={json.dumps(item.metrics, sort_keys=True, default=str)}"
        records.append((_score(text, terms) + 3 + evidence_weight, item.finding_id, text, "finding"))
    for item in state.unresolved_questions:
        text = f"Open question: {item.question}; needed: {item.what_would_address}"
        records.append((_score(text, terms) + (2 if item.status != "addressed" else -2), item.question_id, text, "question"))
    for item in state.hypotheses:
        text = (f"Hypothesis ({item.assessment}): {item.statement}; "
                f"supporting findings={len(item.supporting_evidence_ids)}, "
                f"contradicting findings={len(item.contradicting_evidence_ids)}; "
                f"rationale: {item.assessment_rationale or 'not recorded'}")
        records.append((_score(text, terms), item.hypothesis_id, text, "hypothesis"))
    evidence_by_experiment = {item.originating_experiment_id: item for item in evidence}
    for experiment in experiments:
        if experiment.execution_status not in {"succeeded", "partial", "failed", "uncertain"}:
            continue
        evidence_record = evidence_by_experiment.get(experiment.experiment_id)
        metrics = evidence_record.metrics if evidence_record is not None else experiment.metrics
        result = _compact_scientific_metrics(metrics)
        templates = experiment.planning_trace.get("selected_templates", [])
        method = ", ".join(templates) if templates else "registered analysis"
        text = (f"Measured execution observation: status={experiment.execution_status}; "
                f"question={experiment.plan.research_question}; method={method}; metrics={result}. "
                "This is an observation; it does not establish a hypothesis interpretation.")
        records.append((_score(text, terms) + 15, experiment.experiment_id, text, "observation"))
    artifact_rows = list(artifacts)
    artifact_rows.sort(key=lambda item: (
        item["metadata"].semantic_role,
        item["metadata"].producing_experiment_id,
        item["reference"].artifact_id,
    ))
    records.sort(key=lambda row: (-row[0], row[3], row[1]))
    selected: list[tuple[str, str]] = []
    refs: dict[str, str] = {}
    artifact_refs: dict[str, str] = {}
    fingerprints = set(prior_design_fingerprints)
    header = "Persisted research memory (evidence-grounded):"
    trailer = "Prior design duplicate: " + (
        "yes" if design is not None and design_fingerprint(design) in fingerprints
        else "no/unknown"
    )
    rendered = [header]
    for _, record_id, text, kind in records:
        label = f"M{len(selected) + 1}"
        line = f"[{label}] {text}"
        reserved = len(trailer) + 240
        if sum(len(item) + 1 for item in rendered) + len(line) + reserved > max_chars:
            continue
        selected.append((record_id, kind))
        refs[label] = record_id
        rendered.append(line)
    rendered.append(trailer)
    rendered.append("Reusable scientific outputs:")
    omitted_artifacts = 0
    for item in artifact_rows:
        meta, descriptor = item["metadata"], item["descriptor"]
        alias = f"A{len(artifact_refs) + 1}"
        status = item["status"]
        same_dataset = meta.dataset_id is not None and descriptor.compatibility.get("same_dataset") is True
        line = (f"[{alias}] {meta.semantic_role} ({meta.structural_type}); "
                f"dataset={'current' if same_dataset else 'different or unknown'}; "
                f"target={meta.target_identity or 'unknown'}; horizon={meta.prediction_horizon or 'unknown'}; "
                f"partition={meta.partition_provenance}; status={status}; "
                f"method={', '.join(meta.producing_templates) or 'registered analysis'}.")
        if sum(len(part) + 1 for part in rendered) + len(line) > max_chars:
            omitted_artifacts += 1
            continue
        artifact_refs[alias] = item["reference"].artifact_id
        rendered.append(line)
    if omitted_artifacts:
        notice = f"Artifact descriptions omitted by memory budget: {omitted_artifacts}."
        if sum(len(part) + 1 for part in rendered) + len(notice) <= max_chars:
            rendered.append(notice)
    omitted = len(records) - len(selected)
    if omitted:
        notice = f"Evidence/finding items omitted by memory budget: {omitted}; contradiction prioritized."
        if sum(len(part) + 1 for part in rendered) + len(notice) <= max_chars:
            rendered.append(notice)
    output = "\n".join(rendered)
    if len(output) > max_chars:
        output = output[:max_chars - 30] + "\n[Memory truncated by budget.]"
    return ResearchMemoryPacket(output, refs, len(selected), omitted,
                                design_fingerprint(design) if design else "", artifact_refs)


def _score(text: str, terms: set[str]) -> int:
    words = set(re.findall(r"[a-z0-9_]+", text.lower()))
    return len(words & terms)


def _compact_scientific_metrics(value: Any) -> str:
    names = {
        "mean_ic", "mean_rank_ic", "validation_mse", "t_statistic", "standard_error",
        "permutation_p_value", "p_value_two_sided", "observations", "rows_evaluated",
        "ic_observations", "rank_ic_observations", "permutations", "count", "n_observations",
    }
    found: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                name = str(key).casefold()
                if name in names and isinstance(child, (int, float)) and not isinstance(child, bool):
                    found.append(f"{name}={child:g}")
                else:
                    visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    return ", ".join(dict.fromkeys(found[:8])) or "no scalar summary metrics recorded"
