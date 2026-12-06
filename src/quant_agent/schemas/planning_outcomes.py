"""Validated status union for intent-planning boundaries and recoverable failures."""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_agent.schemas.research_intent import ResearchPlanIntent


class PlanningDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    code: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)
    field: str | None = Field(default=None, max_length=300)
    corrective_action: str = Field(min_length=1, max_length=2000)


class ReadyPlanningOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["READY"] = "READY"
    intent: ResearchPlanIntent
    diagnostics: list[PlanningDiagnostic] = Field(default_factory=list)


class NonReadyPlanningOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["NEEDS_CLARIFICATION", "INSUFFICIENT_DATA", "UNSUPPORTED", "INVALID"]
    diagnostics: list[PlanningDiagnostic] = Field(min_length=1, max_length=100)
    rejected_proposal: dict | None = None


PlanningOutcome = Annotated[
    Union[ReadyPlanningOutcome, NonReadyPlanningOutcome], Field(discriminator="status")
]


def planning_outcome(value: dict) -> PlanningOutcome:
    from pydantic import TypeAdapter
    return TypeAdapter(PlanningOutcome).validate_python(value)


__all__ = [
    "NonReadyPlanningOutcome", "PlanningDiagnostic", "PlanningOutcome",
    "ReadyPlanningOutcome", "planning_outcome",
]
