"""Engine-aligned experiment contracts for autonomous quantitative research.

These models describe supported Project 1 experiment configurations.
They validate requests; they do not execute research computations.
"""

from datetime import date, datetime, timezone
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class ExperimentConfigBase(BaseModel):
    """Shared strict configuration for one experiment family."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class ICEvaluationConfig(ExperimentConfigBase):
    """Configuration for cross-sectional IC and Rank IC evaluation."""

    kind: Literal["ic_evaluation"] = "ic_evaluation"
    signal_column: str = Field(default="reversal_5d", min_length=1, max_length=120)
    price_column: str = Field(default="Close_adjusted", min_length=1, max_length=120)
    horizons: tuple[int, ...] = Field(default=(1,), min_length=1, max_length=10)
    min_observations: int = Field(default=3, ge=2, le=10000)

    @field_validator("horizons")
    @classmethod
    def validate_horizons(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        """Require unique positive forward-return horizons."""
        if any(horizon <= 0 or horizon > 252 for horizon in value):
            raise ValueError("horizons must be between 1 and 252.")
        if len(set(value)) != len(value):
            raise ValueError("horizons must not contain duplicates.")
        return value


class SignalDecayConfig(ExperimentConfigBase):
    """Configuration for signal predictive-information decay."""

    kind: Literal["signal_decay"] = "signal_decay"
    signal_column: str = Field(default="reversal_5d", min_length=1, max_length=120)
    price_column: str = Field(default="Close_adjusted", min_length=1, max_length=120)
    horizons: tuple[int, ...] = Field(default=(1, 2, 3, 5, 10), min_length=1, max_length=10)
    min_observations: int = Field(default=3, ge=2, le=10000)

    @field_validator("horizons")
    @classmethod
    def validate_horizons(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        """Require unique positive forward-return horizons."""
        if any(horizon <= 0 or horizon > 252 for horizon in value):
            raise ValueError("horizons must be between 1 and 252.")
        if len(set(value)) != len(value):
            raise ValueError("horizons must not contain duplicates.")
        return value


class PortfolioConfig(ExperimentConfigBase):
    """Portfolio parameters shared by compatible Project 1 experiments."""

    signal_column: str = Field(default="reversal_5d", min_length=1, max_length=120)
    return_column: str = Field(default="forward_return_1d", min_length=1, max_length=120)
    n_quantiles: int = Field(default=10, ge=2, le=20)
    gross_exposure: float = Field(default=1.0, gt=0, le=2)
    periods_per_year: int = Field(default=252, ge=1, le=366)
    hac_max_lag: int = Field(default=5, ge=0, le=60)
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)


class ParameterRobustnessConfig(PortfolioConfig):
    """Configuration for lookback and holding-period robustness."""

    kind: Literal["parameter_robustness"] = "parameter_robustness"
    lookbacks: tuple[int, ...] = Field(default=(1, 3, 5, 10), min_length=1, max_length=20)
    holding_horizons: tuple[int, ...] = Field(
        default=(1, 2, 3, 5, 10), min_length=1, max_length=20
    )
    baseline_lookback: int = Field(default=5, ge=1, le=252)
    baseline_horizon: int = Field(default=1, ge=1, le=252)
    cost_rates_bps: tuple[float, ...] = Field(
        default=(5.0, 10.0, 20.0, 30.0, 50.0), min_length=1, max_length=20
    )

    @model_validator(mode="after")
    def validate_parameter_grids(self) -> "ParameterRobustnessConfig":
        """Ensure parameter grids are valid and contain the baseline."""
        for label, values in (
            ("lookbacks", self.lookbacks),
            ("holding_horizons", self.holding_horizons),
        ):
            if any(value <= 0 or value > 252 for value in values):
                raise ValueError(f"{label} must contain values between 1 and 252.")
            if len(set(values)) != len(values):
                raise ValueError(f"{label} must not contain duplicates.")
        if self.baseline_lookback not in self.lookbacks:
            raise ValueError("baseline_lookback must be included in lookbacks.")
        if self.baseline_horizon not in self.holding_horizons:
            raise ValueError("baseline_horizon must be included in holding_horizons.")
        if any(not 0 <= rate <= 1000 for rate in self.cost_rates_bps):
            raise ValueError("cost_rates_bps must be between 0 and 1000.")
        return self


class OOSValidationConfig(PortfolioConfig):
    """Configuration for chronological out-of-sample portfolio evaluation."""

    kind: Literal["oos_validation"] = "oos_validation"
    split_date: date = Field(
        description="First date belonging to the out-of-sample period."
    )
    portfolio_type: Literal["equal_weighted", "signal_weighted"] = "equal_weighted"


class SubperiodStabilityConfig(PortfolioConfig):
    """Configuration for predefined chronological subperiod comparisons."""

    kind: Literal["subperiod_stability"] = "subperiod_stability"
    subperiods: dict[str, tuple[date, date]] = Field(min_length=2, max_length=20)

    @model_validator(mode="after")
    def validate_subperiod_ranges(self) -> "SubperiodStabilityConfig":
        """Require named, valid, non-overlapping chronological periods."""
        ranges = []
        for name, bounds in self.subperiods.items():
            if not name.strip():
                raise ValueError("Subperiod names must be non-empty.")
            start, end = bounds
            if start >= end:
                raise ValueError(f"Subperiod '{name}' must start before it ends.")
            ranges.append((start, end, name))
        ranges.sort(key=lambda item: item[0])
        for previous, current in zip(ranges, ranges[1:]):
            if current[0] <= previous[1]:
                raise ValueError(
                    f"Subperiods '{previous[2]}' and '{current[2]}' overlap."
                )
        return self


class PlaceboPermutationConfig(PortfolioConfig):
    """Configuration for within-date signal permutation falsification."""

    kind: Literal["placebo_permutation"] = "placebo_permutation"
    portfolio_types: tuple[Literal["equal_weighted", "signal_weighted"], ...] = (
        "equal_weighted",
        "signal_weighted",
    )
    n_permutations: int = Field(default=1000, ge=100, le=100000)
    random_seed: int = Field(default=42, ge=0, le=2**32 - 1)

    @field_validator("portfolio_types")
    @classmethod
    def validate_portfolio_types(
        cls, value: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Require at least one unique supported portfolio type."""
        if not value:
            raise ValueError("portfolio_types cannot be empty.")
        if len(set(value)) != len(value):
            raise ValueError("portfolio_types must not contain duplicates.")
        return value


class RegimeRobustnessConfig(PortfolioConfig):
    """Configuration for testing performance across predefined market regimes."""

    kind: Literal["regime_robustness"] = "regime_robustness"
    include_market_regime: bool = True
    cost_bps: float = Field(default=5.0, ge=0, le=1000)


class UniverseRobustnessConfig(PortfolioConfig):
    """Configuration for comparing supported investment universes."""

    kind: Literal["universe_robustness"] = "universe_robustness"
    universes: tuple[Literal["NIFTY100", "NIFTY50"], ...] = ("NIFTY100", "NIFTY50")
    state_coefficient: float = Field(default=0.25, ge=-5, le=5)

    @field_validator("universes")
    @classmethod
    def validate_universes(
        cls, value: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Require unique supported universe identifiers."""
        if not value:
            raise ValueError("universes cannot be empty.")
        if len(set(value)) != len(value):
            raise ValueError("universes must not contain duplicates.")
        return value


class FactorNeutralizationConfig(PortfolioConfig):
    """Configuration for market/momentum factor-neutralization analysis."""

    kind: Literal["factor_neutralization"] = "factor_neutralization"
    portfolio_types: tuple[Literal["equal_weighted", "signal_weighted"], ...] = (
        "equal_weighted",
        "signal_weighted",
    )
    include_momentum: bool = True
    include_size: bool | None = None
    include_value: bool | None = None


class ConditionalAlphaConfig(PortfolioConfig):
    """Configuration for comparing an existing baseline and conditional signal."""

    kind: Literal["conditional_alpha"] = "conditional_alpha"
    baseline_signal_column: str = Field(default="reversal_5d", min_length=1, max_length=120)
    conditional_signal_column: str = Field(
        default="conditional_signal", min_length=1, max_length=120
    )


ExperimentConfig = Annotated[
    ICEvaluationConfig
    | SignalDecayConfig
    | ParameterRobustnessConfig
    | OOSValidationConfig
    | SubperiodStabilityConfig
    | PlaceboPermutationConfig
    | RegimeRobustnessConfig
    | UniverseRobustnessConfig
    | FactorNeutralizationConfig
    | ConditionalAlphaConfig,
    Field(discriminator="kind"),
]


class ExperimentSpecification(BaseModel):
    """Validated request for one supported Project 1 research experiment."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    experiment_id: UUID = Field(default_factory=uuid4)
    hypothesis_id: UUID
    signal_id: UUID
    name: str = Field(min_length=3, max_length=120)
    research_question: str = Field(min_length=10, max_length=1500)
    dataset_id: str = Field(min_length=2, max_length=120)
    universe: Literal["NIFTY100", "NIFTY50"] = "NIFTY100"
    start_date: date
    end_date: date
    config: ExperimentConfig
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("created_at")
    @classmethod
    def require_timezone_aware_timestamp(cls, value: datetime) -> datetime:
        """Require creation timestamps to include timezone information."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware.")
        return value

    @model_validator(mode="after")
    def validate_experiment_period(self) -> "ExperimentSpecification":
        """Require a valid experiment window and compatible OOS split."""
        if self.start_date >= self.end_date:
            raise ValueError("start_date must be earlier than end_date.")
        if isinstance(self.config, OOSValidationConfig):
            if not self.start_date < self.config.split_date < self.end_date:
                raise ValueError(
                    "For OOS validation, split_date must be strictly between "
                    "start_date and end_date."
                )
        return self
