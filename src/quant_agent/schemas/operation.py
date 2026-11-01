
"""Generic schemas for proposed and registered research operations.

An OperationSpec describes what an operation does, what it consumes,
what it produces, and how it is intended to be implemented.

IMPORTANT:
- Schema validation does not make an operation executable.
- Only operations with trusted, registered handlers may be executed.
- LLM-proposed custom implementations must pass a separate validation,
  testing, and approval process.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------

ValueType = Literal[
    "string",
    "integer",
    "number",
    "boolean",
    "object",
    "array",
    "dataframe",
    "series",
    "artifact",
]

OperationKind = Literal[
    "project1_bridge",
    "project2_native",
    "composed",
    "custom",
]

OperationStatus = Literal[
    "proposed",
    "validated",
    "implemented",
    "tested",
    "approved",
    "registered",
]


# ---------------------------------------------------------------------
# Input and output contracts
# ---------------------------------------------------------------------

class InputSpec(BaseModel):
    """Describes one named input consumed by an operation."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        ...,
        min_length=1,
        description="Input name used by the operation handler.",
    )
    value_type: ValueType = Field(
        ...,
        description="Expected type of the input value.",
    )
    description: str = Field(
        ...,
        min_length=1,
        description="Meaning of the input and how it is used.",
    )
    required: bool = Field(
        default=True,
        description="Whether this input must be supplied.",
    )
    source_operations: list[str] = Field(
        default_factory=list,
        description=(
            "Optional operation names that may provide this input."
        ),
    )


class OutputSpec(BaseModel):
    """Describes one named result produced by an operation."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        ...,
        min_length=1,
        description="Output key returned by the operation.",
    )
    value_type: ValueType = Field(
        ...,
        description="Type of the output value.",
    )
    description: str = Field(
        ...,
        min_length=1,
        description="Meaning of the output.",
    )


# ---------------------------------------------------------------------
# Parameter contracts
# ---------------------------------------------------------------------

class ParameterSpec(BaseModel):
    """Describes a configurable operation parameter."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    value_type: ValueType
    description: str = Field(..., min_length=1)

    required: bool = True
    default: Any = None

    minimum: float | None = None
    maximum: float | None = None

    allowed_values: list[Any] | None = None

    @model_validator(mode="after")
    def validate_constraints(self) -> "ParameterSpec":
        """Check that declared parameter constraints are consistent."""

        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError(
                "minimum cannot be greater than maximum."
            )

        if self.required and self.default is not None:
            raise ValueError(
                "A required parameter cannot declare a default value."
            )

        if (
            self.allowed_values is not None
            and len(self.allowed_values) == 0
        ):
            raise ValueError(
                "allowed_values must not be empty when specified."
            )

        return self


# ---------------------------------------------------------------------
# Implementation metadata
# ---------------------------------------------------------------------

class ImplementationSpec(BaseModel):
    """Describes the intended implementation route.

    This is metadata, not an executable instruction. In particular,
    a reference supplied by an LLM must never be imported or executed
    without resolving it against trusted application configuration.
    """

    model_config = ConfigDict(extra="forbid")

    kind: OperationKind = Field(
        ...,
        description="Intended implementation category.",
    )

    reference: str | None = Field(
        default=None,
        description=(
            "Optional trusted operation ID, bridge operation name, "
            "or composition reference."
        ),
    )

    rationale: str = Field(
        default="",
        description="Why this implementation route is appropriate.",
    )

    requires_new_code: bool = Field(
        default=False,
        description="Whether a new implementation must be developed.",
    )

    @model_validator(mode="after")
    def validate_implementation_route(self) -> "ImplementationSpec":
        """Prevent contradictory implementation declarations."""

        if self.kind == "custom" and not self.requires_new_code:
            raise ValueError(
                "A custom implementation must set requires_new_code=True."
            )

        if self.kind in ("project1_bridge", "project2_native"):
            if self.requires_new_code:
                raise ValueError(
                    "An existing registered implementation should not "
                    "require new code."
                )

        return self


# ---------------------------------------------------------------------
# Operation specification
# ---------------------------------------------------------------------

class OperationSpec(BaseModel):
    """Complete structured specification for a research operation.

    The specification describes an operation's contract and intent.
    It does not implement the operation or grant execution permission.
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    name: str = Field(
        ...,
        min_length=1,
        pattern=r"^[a-z][a-z0-9_.-]*$",
        description=(
            "Stable namespaced identifier, e.g. "
            "'project1.cross_sectional_ic'."
        ),
    )

    version: str = Field(
        default="1.0.0",
        pattern=r"^\d+\.\d+\.\d+$",
        description="Semantic version of this operation contract.",
    )

    description: str = Field(..., min_length=1)
    research_objective: str = Field(
        ...,
        min_length=1,
        description="Research question or objective this operation serves.",
    )

    kind: OperationKind
    status: OperationStatus = "proposed"

    inputs: list[InputSpec] = Field(default_factory=list)
    parameters: list[ParameterSpec] = Field(default_factory=list)
    outputs: list[OutputSpec] = Field(default_factory=list)

    dependencies: list[str] = Field(
        default_factory=list,
        description=(
            "Operation IDs that must run before this operation. "
            "These should be resolved against the operation registry "
            "or experiment DAG."
        ),
    )

    implementation: ImplementationSpec

    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    validation_notes: list[str] = Field(
        default_factory=list,
        description="Notes from the proposal-validation process.",
    )

    @model_validator(mode="after")
    def validate_operation_contract(self) -> "OperationSpec":
        """Validate internal consistency of the operation contract."""

        input_names = [item.name for item in self.inputs]
        parameter_names = [item.name for item in self.parameters]
        output_names = [item.name for item in self.outputs]

        if len(input_names) != len(set(input_names)):
            raise ValueError("Input names must be unique.")

        if len(parameter_names) != len(set(parameter_names)):
            raise ValueError("Parameter names must be unique.")

        if len(output_names) != len(set(output_names)):
            raise ValueError("Output names must be unique.")

        if not self.outputs:
            raise ValueError(
                "An operation must declare at least one output."
            )

        if self.name in self.dependencies:
            raise ValueError(
                "An operation cannot depend directly on itself."
            )

        if len(self.dependencies) != len(set(self.dependencies)):
            raise ValueError("Dependencies must be unique.")

        if self.kind != self.implementation.kind:
            raise ValueError(
                "Operation kind must match implementation kind."
            )

        return self


# ---------------------------------------------------------------------
# Explicit proposal type
# ---------------------------------------------------------------------

class OperationProposal(BaseModel):
    """An operation proposed by the LLM but not yet executable.

    Keeping this type separate makes the proposal boundary explicit.
    The proposal must be reviewed and resolved against trusted
    implementations before it can enter the executable registry.
    """

    model_config = ConfigDict(extra="forbid")

    spec: OperationSpec
    proposed_by: Literal["llm", "human"] = "llm"

    motivation: str = Field(
        ...,
        min_length=1,
        description="Why this operation is being proposed.",
    )

    expected_research_value: str = Field(
        ...,
        min_length=1,
        description="What the operation is expected to reveal.",
    )

    existing_operations_considered: list[str] = Field(
        default_factory=list,
        description=(
            "Existing operation IDs considered for reuse or composition."
        ),
    )

    @model_validator(mode="after")
    def enforce_proposal_status(self) -> "OperationProposal":
        """A proposal must not claim to be an approved executable."""

        if self.spec.status != "proposed":
            raise ValueError(
                "A new OperationProposal must have status='proposed'."
            )

        return self
