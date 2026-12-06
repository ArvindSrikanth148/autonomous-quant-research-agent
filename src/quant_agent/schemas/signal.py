
"""Typed signal specifications and expression trees for quant research.

Signals are represented as validated data structures, never as arbitrary
LLM-generated Python code.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)


class ExpressionKind(str, Enum):
    """Structural type of an expression-tree node."""

    FEATURE = "feature"
    CONSTANT = "constant"
    UNARY = "unary"
    BINARY = "binary"
    ROLLING = "rolling"


class UnaryOperator(str, Enum):
    """Permitted operators that take one expression operand."""

    NEGATE = "negate"
    ABSOLUTE = "absolute"
    RANK = "rank"
    ZSCORE = "zscore"
    LOG = "log"


class BinaryOperator(str, Enum):
    """Permitted operators that take two expression operands."""

    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"


class RollingOperator(str, Enum):
    """Permitted rolling-window transformations."""

    MEAN = "mean"
    STD = "std"
    SUM = "sum"
    MIN = "min"
    MAX = "max"


NumericConstant = Annotated[
    StrictInt | StrictFloat,
    Field(ge=-1_000_000_000, le=1_000_000_000),
]


class SignalExpression(BaseModel):
    """A node in a constrained, recursively defined signal expression tree."""

    # Preserve enum instances: validate_node_structure relies on their types.
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    kind: ExpressionKind = Field(
        description="Structural type of this expression node.",
    )

    feature: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Feature name; required only for feature nodes.",
    )

    value: NumericConstant | None = Field(
        default=None,
        description="Numeric literal; required only for constant nodes.",
    )

    operator: UnaryOperator | BinaryOperator | RollingOperator | None = Field(
        default=None,
        description="Operator used by unary, binary, or rolling nodes.",
    )

    children: list["SignalExpression"] = Field(
        default_factory=list,
        max_length=2,
        description="Ordered child expressions; their count depends on node kind.",
    )

    window: int | None = Field(
        default=None,
        ge=2,
        le=252,
        description="Rolling window in trading observations, for rolling nodes only.",
    )

    @model_validator(mode="after")
    def validate_node_structure(self) -> "SignalExpression":
        """Enforce the allowed fields and arity for each expression kind."""
        kind = self.kind
        child_count = len(self.children)

        if kind == ExpressionKind.FEATURE:
            if self.feature is None:
                raise ValueError("Feature nodes require a feature name.")
            if self.value is not None or self.operator is not None:
                raise ValueError("Feature nodes cannot define value or operator.")
            if child_count or self.window is not None:
                raise ValueError("Feature nodes cannot have children or a window.")

        elif kind == ExpressionKind.CONSTANT:
            if self.value is None:
                raise ValueError("Constant nodes require a numeric value.")
            if self.feature is not None or self.operator is not None:
                raise ValueError("Constant nodes cannot define feature or operator.")
            if child_count or self.window is not None:
                raise ValueError("Constant nodes cannot have children or a window.")

        elif kind == ExpressionKind.UNARY:
            if not isinstance(self.operator, UnaryOperator):
                raise ValueError("Unary nodes require a valid unary operator.")
            if child_count != 1:
                raise ValueError("Unary nodes require exactly one child.")
            if self.feature is not None or self.value is not None:
                raise ValueError("Unary nodes cannot define feature or value.")
            if self.window is not None:
                raise ValueError("Unary nodes cannot define a rolling window.")

        elif kind == ExpressionKind.BINARY:
            if not isinstance(self.operator, BinaryOperator):
                raise ValueError("Binary nodes require a valid binary operator.")
            if child_count != 2:
                raise ValueError("Binary nodes require exactly two children.")
            if self.feature is not None or self.value is not None:
                raise ValueError("Binary nodes cannot define feature or value.")
            if self.window is not None:
                raise ValueError("Binary nodes cannot define a rolling window.")

        elif kind == ExpressionKind.ROLLING:
            if not isinstance(self.operator, RollingOperator):
                raise ValueError("Rolling nodes require a valid rolling operator.")
            if child_count != 1:
                raise ValueError("Rolling nodes require exactly one child.")
            if self.window is None:
                raise ValueError("Rolling nodes require a window.")
            if self.feature is not None or self.value is not None:
                raise ValueError("Rolling nodes cannot define feature or value.")

        return self


class SignalSpecification(BaseModel):
    """Validated metadata and expression for one proposed research signal."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=True,
    )

    signal_id: UUID = Field(
        default_factory=uuid4,
        description="Unique identifier for this signal specification.",
    )

    hypothesis_id: UUID = Field(
        description="Identifier of the hypothesis this signal is intended to test.",
    )

    name: str = Field(
        min_length=3,
        max_length=120,
        description="Short, human-readable signal name.",
    )

    description: str = Field(
        min_length=20,
        max_length=1500,
        description="Explanation of the signal's intended economic interpretation.",
    )

    expression: SignalExpression = Field(
        description="Validated expression tree defining the signal computation.",
    )

    target_variable: str = Field(
        min_length=2,
        max_length=120,
        description="Outcome against which the signal will be evaluated.",
    )

    prediction_horizon_days: int = Field(
        gt=0,
        le=252,
        description="Prediction horizon measured in trading days.",
    )

    universe: str = Field(
        min_length=2,
        max_length=120,
        description="Investment universe for the proposed signal.",
    )

    version: int = Field(
        default=1,
        ge=1,
        description="Version number for this signal specification.",
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timezone-aware creation timestamp.",
    )

    @field_validator("created_at")
    @classmethod
    def require_timezone_aware_timestamp(cls, value: datetime) -> datetime:
        """Require timestamps to include timezone information."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware.")
        return value
