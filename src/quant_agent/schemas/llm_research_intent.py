"""Compact model-facing intent schema and strict canonical normalization."""
from __future__ import annotations

import json
from typing import Any, Literal, Mapping, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_agent.schemas.research_intent import (
    IntentOperation,
    IntentRelationship,
    IntentSource,
    ResearchPlanIntent,
    RequestedResearchOutput,
    ScientificAlternative,
)


class _LLMModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class LLMOperationOutputSource(_LLMModel):
    """Compact explicit producer selection; output may be omitted for compiler resolution."""

    kind: Literal["operation_output"]
    operation: str = Field(min_length=1, max_length=64)
    output: str | None = Field(default=None, min_length=1, max_length=128)


class LLMNamedSource(_LLMModel):
    """Explicit dataset field, feature, target, or owner-allowlisted resource."""

    kind: Literal["dataset_feature", "dataset_target", "dataset_column", "context_resource"]
    name: str = Field(min_length=1, max_length=128)


class LLMUnresolvedSource(_LLMModel):
    kind: Literal["unresolved"]
    reason: str = Field(min_length=1, max_length=1000)


LLMSource = Union[
    Literal["infer", "dataset"],
    LLMOperationOutputSource,
    LLMNamedSource,
    LLMUnresolvedSource,
]


class LLMIntentOperation(_LLMModel):
    alias: str = Field(min_length=1, max_length=64)
    operation_id: str = Field(min_length=3, max_length=160)
    selection: Literal["execute", "consideration", "unresolved"] = "execute"
    parameters: dict[str, Any] = Field(default_factory=dict)
    sources: dict[str, LLMSource] = Field(default_factory=dict)
    feature_choices: list[str] = Field(
        default_factory=list, max_length=100,
        description=(
            "Dataset predictor feature names used as scientific choices. Do not include the target column; "
            "use dataset_target only when an operation input explicitly consumes a target source."
        ),
    )
    rationale: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def parameters_are_json(self) -> LLMIntentOperation:
        json.dumps(self.parameters, allow_nan=False)
        return self


class LLMResearchIntent(_LLMModel):
    """Small-model output form. Normalize it before canonical validation/compilation."""

    schema_version: Literal["llm-1.0"] = "llm-1.0"
    planning_status: Literal["ready", "unsupported"] = "ready"
    unsupported_reason: str | None = Field(default=None, max_length=1000)
    research_question: str = Field(min_length=10, max_length=2000)
    hypotheses: list[str] = Field(default_factory=list, max_length=100)
    operations: list[LLMIntentOperation] = Field(default_factory=list, max_length=100)
    relationships: list[IntentRelationship] = Field(default_factory=list, max_length=200)
    alternatives: list[ScientificAlternative] = Field(default_factory=list, max_length=100)
    requested_outputs: list[RequestedResearchOutput] = Field(default_factory=list, max_length=100)
    prior_evidence_ids: list[str] = Field(default_factory=list, max_length=1000)
    rationale: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def status_matches_payload(self) -> LLMResearchIntent:
        if self.planning_status == "ready":
            if not self.operations:
                raise ValueError("ready intent requires at least one operation")
            if self.unsupported_reason is not None:
                raise ValueError("ready intent cannot include unsupported_reason")
        elif self.operations or not self.unsupported_reason:
            raise ValueError("unsupported intent requires a reason and no operations")
        return self


class LLMIntentUnsupportedError(ValueError):
    """The model explicitly reported that the request cannot be represented."""


def normalize_llm_intent(value: LLMResearchIntent | Mapping[str, Any]) -> ResearchPlanIntent:
    """Purely normalize compact source forms to the unchanged canonical schema.

    No operation IDs, ports, fields, evidence IDs, or parameters are inferred here.
    """
    compact = value if isinstance(value, LLMResearchIntent) else LLMResearchIntent.model_validate(value)
    if compact.planning_status == "unsupported":
        raise LLMIntentUnsupportedError(compact.unsupported_reason or "unsupported request")
    operations = []
    for operation in compact.operations:
        sources: dict[str, IntentSource] = {}
        for input_name, source in operation.sources.items():
            if source == "infer":
                sources[input_name] = IntentSource(mode="infer")
            elif source == "dataset":
                sources[input_name] = IntentSource(mode="selected", source_kind="dataset")
            elif isinstance(source, LLMOperationOutputSource):
                sources[input_name] = IntentSource(
                    mode="selected", source_kind="operation_output",
                    operation_alias=source.operation, output_key=source.output,
                )
            elif isinstance(source, LLMNamedSource):
                sources[input_name] = IntentSource(
                    mode="selected", source_kind=source.kind,
                    field_name=source.name,
                )
            elif isinstance(source, LLMUnresolvedSource):
                sources[input_name] = IntentSource(
                    mode="unresolved", clarification=source.reason,
                )
            else:  # The schema union should make this unreachable.
                raise ValueError(f"unsupported source declaration for input {input_name!r}")
        operations.append(IntentOperation(
            alias=operation.alias,
            operation_id=operation.operation_id,
            selection=operation.selection,
            parameters=operation.parameters,
            sources=sources,
            feature_choices=operation.feature_choices,
            rationale=operation.rationale,
        ))
    return ResearchPlanIntent(
        schema_version="1.0",
        research_question=compact.research_question,
        hypotheses=compact.hypotheses,
        operations=operations,
        relationships=compact.relationships,
        alternatives=compact.alternatives,
        requested_outputs=compact.requested_outputs,
        prior_evidence_ids=compact.prior_evidence_ids,
        rationale=compact.rationale,
    )


__all__ = [
    "LLMIntentOperation", "LLMIntentUnsupportedError", "LLMNamedSource",
    "LLMOperationOutputSource", "LLMResearchIntent", "LLMUnresolvedSource",
    "normalize_llm_intent",
]
