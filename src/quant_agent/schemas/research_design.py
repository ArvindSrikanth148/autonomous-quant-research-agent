"""Compact model-facing scientific design, independent of executor step IDs."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from quant_agent.schemas.signal import SignalExpression


class ResearchAnalysis(BaseModel):
    """One packet-scoped node in a scientific composition graph."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)

    template: str = Field(min_length=3, max_length=80)
    parameters: dict[str, Any] = Field(default_factory=dict)
    source: Literal["dataset", "discovery_partition", "validation_partition"] = "dataset"
    label: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    inputs: dict[str, str] = Field(
        default_factory=dict, max_length=16,
        description=("Bind a semantic port to @dataset, @features, @signal, @signal:NAME, an invocation-local "
                     "@artifact:A# reference, or a prior node-label.output-role. Never use persistent IDs."),
    )

    @field_validator("inputs")
    @classmethod
    def validate_input_references(cls, values: dict[str, str]) -> dict[str, str]:
        import re
        pattern = re.compile(r"^(?:@dataset|@features|@signal|@signal:[A-Za-z][A-Za-z0-9_-]{0,63}|@artifact:A[1-9][0-9]*|[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z][A-Za-z0-9_-]*)$")
        if any(not pattern.fullmatch(value) for value in values.values()):
            raise ValueError("scientific input references must be a supported dataset, feature, signal, artifact alias, or node output")
        return values


class ResearchFeatureTransform(BaseModel):
    """A named, trusted transformation; never accepts a handler or operation ID."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    template: Literal["returns", "volume", "volatility"]
    parameters: dict[str, Any] = Field(default_factory=dict)


class ResearchDesign(BaseModel):
    """Versioned design contract; trusted Python owns operation selection/lowering."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)

    version: Literal[1] = 1
    question: str = Field(min_length=10, max_length=2000)
    hypothesis: str | None = Field(default=None, max_length=1000)
    signal: SignalExpression | None = None
    signal_definitions: dict[str, SignalExpression] = Field(
        default_factory=dict, max_length=8,
        description="Optional independently named signal expressions referenced as @signal:NAME; legacy signal remains supported as @signal.",
    )
    feature_transforms: list[ResearchFeatureTransform] = Field(default_factory=list, max_length=8)
    memory_references: list[str] = Field(default_factory=list, max_length=24)
    analyses: list[ResearchAnalysis] = Field(min_length=1, max_length=12)
    name: str = Field(default="Research design", min_length=3, max_length=160)

    @field_validator("signal_definitions")
    @classmethod
    def validate_signal_names(cls, values: dict[str, SignalExpression]) -> dict[str, SignalExpression]:
        import re
        if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name) for name in values):
            raise ValueError("signal definition names must be compact identifiers")
        return values

    @field_validator("memory_references")
    @classmethod
    def validate_memory_references(cls, values: list[str]) -> list[str]:
        import re
        if len(values) != len(set(values)) or any(not re.fullmatch(r"M[1-9][0-9]*", value) for value in values):
            raise ValueError("memory_references must be unique packet references such as M1")
        return values
