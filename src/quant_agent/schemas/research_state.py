"""Validated state carried between autonomous research iterations."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ResearchStatus(str, Enum):
    READY = "ready"
    RUNNING = "running"
    NEEDS_REVIEW = "needs_review"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"


class NextAction(str, Enum):
    FORM_HYPOTHESIS = "form_hypothesis"
    BUILD_SIGNAL = "build_signal"
    RUN_DIAGNOSTIC = "run_diagnostic"
    FALSIFY = "falsify"
    VALIDATE_OOS = "validate_oos"
    REVISE_HYPOTHESIS = "revise_hypothesis"
    REPORT = "report"
    STOP = "stop"


class ResearchState(BaseModel):
    """Serializable run state; detailed tabular artifacts remain in the artifact store."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    run_id: UUID = Field(default_factory=uuid4)
    dataset_id: str = Field(min_length=2, max_length=120)
    research_question: str = Field(min_length=10, max_length=2000)
    status: ResearchStatus = ResearchStatus.READY
    iteration: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=8, ge=1, le=50)
    max_experiments: int = Field(default=30, ge=1, le=500)
    experiments_used: int = Field(default=0, ge=0)
    current_hypothesis_id: UUID | None = None
    candidate_signal_ids: list[UUID] = Field(default_factory=list, max_length=500)
    experiment_ids: list[UUID] = Field(default_factory=list, max_length=500)
    evidence: list[dict[str, Any]] = Field(default_factory=list, max_length=1000)
    next_action: NextAction = NextAction.FORM_HYPOTHESIS
    stopping_reason: str | None = Field(default=None, max_length=2000)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("created_at", "updated_at")
    @classmethod
    def timestamps_are_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        return value

    @field_validator("candidate_signal_ids", "experiment_ids")
    @classmethod
    def ids_are_unique(cls, value: list[UUID]) -> list[UUID]:
        if len(value) != len(set(value)):
            raise ValueError("identifier lists must not contain duplicates")
        return value

    @field_validator("evidence")
    @classmethod
    def evidence_is_json_like(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Pydantic validates shape; serialization is checked explicitly so state can persist.
        import json
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("evidence must contain JSON-serializable finite values") from exc
        return value

    @field_validator("experiments_used")
    @classmethod
    def budget_nonnegative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("experiments_used cannot be negative")
        return value

    def budget_remaining(self) -> int:
        """Return the number of experiment executions still available."""
        return max(0, self.max_experiments - self.experiments_used)

    def can_continue(self) -> bool:
        """Return whether iteration and experiment budgets permit another step."""
        return self.iteration < self.max_iterations and self.experiments_used < self.max_experiments
