"""Small, versioned handoffs for decomposed scientific planning."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExplicitScientificParameter(BaseModel):
    """Machine-checkable parameter choice stated by scientific reasoning."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    value: str | int | float | bool | list[str | int | float | bool]


class ScientificHandoff(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Literal["ready", "unsupported", "needs_prerequisite"] = "ready"
    question: str = Field(min_length=10, max_length=1000)
    rationale: str = Field(min_length=1, max_length=1200)
    steps: list[str] = Field(default_factory=list, max_length=8)
    hypothesis: str | None = Field(default=None, max_length=800)
    evidence_references: list[str] = Field(default_factory=list, max_length=12)
    unresolved_prerequisites: list[str] = Field(default_factory=list, max_length=8)
    required_signal_formulas: list[str] = Field(default_factory=list, max_length=8)
    required_parameters: list[ExplicitScientificParameter] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def status_is_coherent(self) -> ScientificHandoff:
        if self.status == "ready" and not self.steps:
            raise ValueError("ready handoffs require at least one scientific step")
        if self.status != "ready" and not self.unresolved_prerequisites:
            raise ValueError("non-ready handoffs must state the unresolved prerequisite")
        return self


class LogicalInputBinding(BaseModel):
    """A scientific source description, independent of executor references."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    kind: Literal["dataset", "signal", "artifact", "method_output"]
    entity: str | None = Field(default=None, min_length=1, max_length=120)
    artifact_alias: str | None = Field(default=None, pattern=r"^A[1-9][0-9]*$")
    producer: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    output: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")

    @model_validator(mode="after")
    def binding_shape(self) -> LogicalInputBinding:
        if self.kind == "artifact" and not self.artifact_alias:
            raise ValueError("artifact bindings require artifact_alias")
        if self.kind == "method_output" and not self.producer:
            raise ValueError("method_output bindings require producer")
        if self.kind in {"dataset", "signal"} and not self.entity:
            raise ValueError(f"{self.kind} bindings require an entity description")
        if self.kind != "method_output" and self.output is not None:
            raise ValueError("only method_output bindings may select an output")
        return self


class LogicalMethodNode(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    template: str = Field(min_length=3, max_length=80)
    parameters: dict[str, Any] = Field(default_factory=dict, max_length=32)
    inputs: dict[str, LogicalInputBinding] = Field(default_factory=dict, max_length=16)

    @model_validator(mode="before")
    @classmethod
    def discard_legacy_purpose(cls, value: Any) -> Any:
        # Older scripted/planner responses may still contain this descriptive-only field.
        if isinstance(value, dict) and "purpose" in value:
            value = dict(value)
            value.pop("purpose", None)
        return value


class LogicalSignal(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    formula: str = Field(min_length=1, max_length=500)


class LogicalFeatureTransform(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    template: Literal["returns", "volume", "volatility"]
    parameters: dict[str, Any] = Field(default_factory=dict, max_length=16)


class LogicalMethodGraph(BaseModel):
    """Compact method graph selected by LLM 2; no step IDs or `$ref`s."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Literal["ready", "unsupported", "needs_prerequisite"] = "ready"
    unsupported_requirements: list[str] = Field(default_factory=list, max_length=8)
    methods: list[LogicalMethodNode] = Field(default_factory=list, max_length=12)
    signals: list[LogicalSignal] = Field(default_factory=list, max_length=8)
    feature_transforms: list[LogicalFeatureTransform] = Field(default_factory=list, max_length=8)
    step_implementations: dict[str, list[str]] = Field(max_length=8)

    @model_validator(mode="before")
    @classmethod
    def default_legacy_step_map(cls, value: Any) -> Any:
        if isinstance(value, dict) and "step_implementations" not in value:
            value = dict(value)
            value["step_implementations"] = {}
        return value

    @model_validator(mode="after")
    def outcome_is_coherent(self) -> LogicalMethodGraph:
        ids = [node.id for node in self.methods]
        if len(ids) != len(set(ids)):
            raise ValueError("logical method IDs must be unique")
        names = [signal.name for signal in self.signals]
        if len(names) != len(set(names)):
            raise ValueError("signal names must be unique")
        if self.status == "ready" and not self.methods:
            raise ValueError("ready method graphs require at least one method")
        if self.status != "ready" and not self.unsupported_requirements:
            raise ValueError("non-ready method graphs must state unsupported requirements")
        return self


class ScientificDecisionResolution(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: Literal["resolved", "cannot_resolve"]
    choices: dict[str, str] = Field(default_factory=dict, max_length=8)
    reason: str | None = Field(default=None, max_length=600)

    @model_validator(mode="after")
    def resolution_is_coherent(self) -> ScientificDecisionResolution:
        if self.status == "resolved" and not self.choices:
            raise ValueError("resolved decisions must include at least one choice")
        if self.status == "cannot_resolve" and not self.reason:
            raise ValueError("cannot_resolve must include a reason")
        return self
