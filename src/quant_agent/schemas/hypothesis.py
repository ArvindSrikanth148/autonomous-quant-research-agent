
"""Typed schema for financial research hypotheses.

A hypothesis is a structured research artifact that connects an economic
mechanism to a testable prediction and explicit falsification criteria.
"""

from datetime import datetime, timezone
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ExpectedDirection(str, Enum):
    """Expected direction of the relationship being investigated."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    CONDITIONAL = "conditional"
    NON_DIRECTIONAL = "non_directional"


class HypothesisOrigin(str, Enum):
    """Origin of a research hypothesis."""

    HUMAN = "human"
    AGENT = "agent"
    REVISED = "revised"


class ResearchHypothesis(BaseModel):
    """Validated representation of a quantitative research hypothesis.

    The schema records the economic reasoning and empirical claims that
    motivate an experiment. It does not assert that the hypothesis is true.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    hypothesis_id: UUID = Field(
        default_factory=uuid4,
        description="Unique identifier for this hypothesis version.",
    )

    title: str = Field(
        min_length=8,
        max_length=160,
        description="Concise title describing the proposed financial effect.",
    )

    research_question: str = Field(
        min_length=20,
        max_length=1000,
        description="The empirical question the research process will investigate.",
    )

    economic_mechanism: str = Field(
        min_length=30,
        max_length=3000,
        description=(
            "Economic or market mechanism that could produce the proposed effect."
        ),
    )

    testable_prediction: str = Field(
        min_length=20,
        max_length=1500,
        description=(
            "Observable empirical prediction that could support or contradict "
            "the hypothesis."
        ),
    )

    expected_direction: ExpectedDirection = Field(
        description="Expected direction of the signal-return relationship.",
    )

    target_variable: str = Field(
        min_length=2,
        max_length=120,
        description="Outcome to be predicted, such as next-day equity returns.",
    )

    prediction_horizon_days: int = Field(
        gt=0,
        le=252,
        description="Prediction horizon measured in trading days.",
    )

    universe: str = Field(
        min_length=2,
        max_length=120,
        description="Proposed investment universe, such as NIFTY 100 equities.",
    )

    assumptions: list[str] = Field(
        min_length=1,
        max_length=20,
        description="Explicit assumptions required for the proposed mechanism.",
    )

    falsification_criteria: list[str] = Field(
        min_length=1,
        max_length=20,
        description=(
            "Observable outcomes or tests that would weaken or reject the hypothesis."
        ),
    )

    origin: HypothesisOrigin = Field(
        default=HypothesisOrigin.AGENT,
        description="Whether the hypothesis originated with a human or the agent.",
    )

    parent_hypothesis_id: UUID | None = Field(
        default=None,
        description=(
            "Identifier of the hypothesis from which this version was revised, "
            "if applicable."
        ),
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timezone-aware creation timestamp.",
    )

    @field_validator("assumptions", "falsification_criteria")
    @classmethod
    def validate_nonempty_entries(cls, entries: list[str]) -> list[str]:
        """Reject empty or whitespace-only items in research criteria."""
        cleaned = [entry.strip() for entry in entries]

        if any(not entry for entry in cleaned):
            raise ValueError("List entries must not be empty or whitespace-only.")

        return cleaned

    @field_validator("created_at")
    @classmethod
    def require_timezone_aware_timestamp(cls, value: datetime) -> datetime:
        """Ensure timestamps have an explicit timezone."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware.")

        return value
