"""Versioned, operation-agnostic scientific research intent records.

These records capture research choices. They intentionally contain no executable
DAG identifiers, references, or context bindings.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


_ALIAS = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


def _finite_json(value: Any, label: str) -> Any:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain only finite JSON values") from exc
    return value


class IntentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)


class IntentSource(IntentModel):
    """A scientific source decision, separate from compiler wiring."""

    mode: Literal["selected", "infer", "unresolved"]
    source_kind: Literal[
        "operation_output", "dataset", "context_resource", "dataset_feature",
        "dataset_target", "dataset_column",
    ] | None = None
    operation_alias: str | None = Field(default=None, pattern=_ALIAS.pattern)
    output_key: str | None = Field(default=None, min_length=1, max_length=128)
    field_name: str | None = Field(default=None, min_length=1, max_length=128)
    rationale: str | None = Field(default=None, max_length=1000)
    clarification: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def source_is_explicit_or_unresolved(self) -> IntentSource:
        if self.mode == "selected":
            if self.source_kind == "operation_output":
                if not self.operation_alias or self.field_name:
                    raise ValueError("selected operation_output requires operation_alias and no field_name")
            elif self.source_kind == "dataset":
                if self.operation_alias or self.output_key or self.field_name:
                    raise ValueError("selected dataset source takes no alias, port, or field")
            elif self.source_kind == "context_resource":
                if not self.field_name or self.operation_alias or self.output_key:
                    raise ValueError("selected context_resource requires field_name as resource name")
            elif self.source_kind in {"dataset_feature", "dataset_target", "dataset_column"}:
                if not self.field_name or self.operation_alias or self.output_key:
                    raise ValueError("selected dataset source requires field_name only")
            else:
                raise ValueError("selected source requires source_kind")
            if self.clarification:
                raise ValueError("selected source cannot require clarification")
        elif self.mode == "infer":
            if any((self.source_kind, self.operation_alias, self.output_key, self.field_name, self.clarification)):
                raise ValueError("infer source must not preselect a source or request clarification")
        else:
            if not self.clarification:
                raise ValueError("unresolved source requires clarification")
            if any((self.source_kind, self.operation_alias, self.output_key, self.field_name)):
                raise ValueError("unresolved source cannot contain a selected source")
        return self


class IntentOperation(IntentModel):
    """One scientific use of a registered operation; aliases allow repetition."""

    alias: str = Field(pattern=_ALIAS.pattern)
    operation_id: str = Field(min_length=3, max_length=160)
    # Stage 3 payloads predate this field; defaulting to execute preserves their meaning.
    selection: Literal["execute", "consideration", "unresolved"] = "execute"
    parameters: dict[str, Any] = Field(default_factory=dict)
    sources: dict[str, IntentSource] = Field(default_factory=dict)
    feature_choices: list[str] = Field(default_factory=list, max_length=100)
    rationale: str | None = Field(default=None, max_length=2000)

    @field_validator("parameters")
    @classmethod
    def parameters_are_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _finite_json(value, "parameters")


class IntentRelationship(IntentModel):
    """Scientific relationship among aliases, without executable dependency edges."""

    operation_aliases: list[str] = Field(min_length=2, max_length=100)
    relationship: Literal[
        "compares", "tests_robustness_of", "follows_up_on", "alternative_to", "jointly_interpreted", "other"
    ]
    rationale: str | None = Field(default=None, max_length=2000)


class ScientificAlternative(IntentModel):
    """A distinct method or hypothesis the investigation may compare."""

    alternative_id: str = Field(pattern=_ALIAS.pattern)
    description: str = Field(min_length=5, max_length=1000)
    operation_aliases: list[str] = Field(default_factory=list, max_length=100)
    selection: Literal["informational", "compare_selected", "unresolved"] = "informational"
    rationale: str | None = Field(default=None, max_length=1000)


class RequestedResearchOutput(IntentModel):
    """A desired scientific result; output port may be omitted for compiler inference."""

    description: str = Field(min_length=3, max_length=1000)
    operation_alias: str | None = Field(default=None, pattern=_ALIAS.pattern)
    output_key: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def output_key_has_operation(self) -> RequestedResearchOutput:
        if self.output_key and not self.operation_alias:
            raise ValueError("output_key requires operation_alias")
        return self


class ResearchPlanIntent(IntentModel):
    """Scientific intent for a future compiler to lower into an ExperimentPlan."""

    schema_version: Literal["1.0"] = "1.0"
    research_question: str = Field(min_length=10, max_length=2000)
    hypotheses: list[str] = Field(default_factory=list, max_length=100)
    operations: list[IntentOperation] = Field(min_length=1, max_length=100)
    relationships: list[IntentRelationship] = Field(default_factory=list, max_length=200)
    alternatives: list[ScientificAlternative] = Field(default_factory=list, max_length=100)
    requested_outputs: list[RequestedResearchOutput] = Field(default_factory=list, max_length=100)
    prior_evidence_ids: list[str] = Field(default_factory=list, max_length=1000)
    rationale: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def aliases_and_references_are_consistent(self) -> ResearchPlanIntent:
        aliases = [item.alias for item in self.operations]
        if len(aliases) != len(set(aliases)):
            raise ValueError("operation aliases must be unique; use distinct aliases for repeated operations")
        known = set(aliases)
        graph: dict[str, set[str]] = defaultdict(set)
        for operation in self.operations:
            for source in operation.sources.values():
                if source.mode == "selected" and source.source_kind == "operation_output":
                    if source.operation_alias not in known:
                        raise ValueError(f"source references unknown operation alias {source.operation_alias!r}")
                    if source.operation_alias == operation.alias:
                        raise ValueError("an operation cannot select its own output as an input source")
                    graph[operation.alias].add(source.operation_alias)
        for relation in self.relationships:
            if not set(relation.operation_aliases).issubset(known):
                raise ValueError("relationship references an unknown operation alias")
        for alternative in self.alternatives:
            if not set(alternative.operation_aliases).issubset(known):
                raise ValueError("alternative references an unknown operation alias")
        alternative_ids = [item.alternative_id for item in self.alternatives]
        if len(alternative_ids) != len(set(alternative_ids)):
            raise ValueError("alternative_id values must be unique")
        for output in self.requested_outputs:
            if output.operation_alias and output.operation_alias not in known:
                raise ValueError("requested output references an unknown operation alias")
        if len(self.prior_evidence_ids) != len(set(self.prior_evidence_ids)):
            raise ValueError("prior_evidence_ids must be unique")
        cycle = find_intent_dependency_cycle(aliases, graph)
        if cycle:
            raise ValueError(f"cyclic scientific source dependencies: {' -> '.join(cycle)}")
        return self


def find_intent_dependency_cycle(
    aliases: list[str] | tuple[str, ...], graph: dict[str, set[str]] | None = None,
) -> list[str] | None:
    """Return a deterministic closed alias cycle; relationships are not data edges."""
    edges = graph or {}
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for neighbor in sorted(edges.get(node, ())):
            if state.get(neighbor, 0) == 0:
                cycle = visit(neighbor)
                if cycle:
                    return cycle
            elif state.get(neighbor) == 1:
                start = stack.index(neighbor)
                return [*stack[start:], neighbor]
        stack.pop()
        state[node] = 2
        return None

    for alias in sorted(set(aliases)):
        if state.get(alias, 0) == 0:
            cycle = visit(alias)
            if cycle:
                return cycle
    return None


__all__ = [
    "IntentOperation", "IntentRelationship", "IntentSource", "RequestedResearchOutput",
    "ResearchPlanIntent", "ScientificAlternative",
    "find_intent_dependency_cycle",
]
