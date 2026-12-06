"""General-purpose experiment-plan and execution-result contracts.

Plans are graphs of allowlisted operations, not a fixed enum of experiment types.
Operation names are intentionally open-ended: the runtime registry decides which
operations are available in a given deployment.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class OperationStep(BaseModel):
    """One operation in an experiment DAG."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    step_id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    operation: str = Field(min_length=3, max_length=120)
    inputs: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            'Operation inputs. A prior step output must use an object exactly like '
            '{"$ref": "step_id.output_key"}; the referenced step must appear in depends_on.'
        ),
    )
    depends_on: list[str] = Field(
        default_factory=list,
        max_length=100,
        description=(
            "IDs of the steps referenced by this step's inputs. Use step_id only, "
            "never operation names or output keys."
        ),
    )
    condition: dict[str, Any] | None = Field(
        default=None,
        description="Optional safe predicate: {ref, operator, value}; no executable code.",
    )
    description: str = Field(default="", max_length=1000)

    @field_validator("depends_on")
    @classmethod
    def unique_dependencies(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("depends_on must not contain duplicates")
        if any(not item.strip() for item in value):
            raise ValueError("dependencies must be non-empty step IDs")
        return value


class ExperimentPlan(BaseModel):
    """Validated, composable experiment plan proposed by a researcher or LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    experiment_id: UUID = Field(default_factory=uuid4)
    name: str = Field(min_length=3, max_length=160)
    research_question: str = Field(min_length=10, max_length=2000)
    dataset_id: str = Field(min_length=2, max_length=120)
    steps: list[OperationStep] = Field(min_length=1, max_length=100)
    output_steps: list[str] = Field(
        default_factory=list,
        max_length=100,
        description="Step IDs whose complete results should be returned; step IDs only.",
    )
    required_capabilities: list[str] = Field(
        default_factory=list,
        max_length=100,
        description="Exact namespaced operation IDs the requested workflow requires.",
    )
    repeat_justification: str | None = Field(
        default=None,
        min_length=40,
        max_length=2000,
        description=(
            "Evidence-linked reason for repeating an equivalent prior workflow; required by "
            "the adaptive lifecycle when an equivalent plan has already run."
        ),
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at")
    @classmethod
    def timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @field_validator("required_capabilities")
    @classmethod
    def unique_required_capabilities(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("required_capabilities must not contain duplicates")
        if any(not item.strip() or "." not in item for item in value):
            raise ValueError("required_capabilities must be namespaced operation IDs")
        return value

    @model_validator(mode="after")
    def validate_graph(self) -> ExperimentPlan:
        ids = [step.step_id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step_id values must be unique")
        known = set(ids)
        for step in self.steps:
            missing = set(step.depends_on) - known
            if missing:
                raise ValueError(
                    f"Step {step.step_id!r} has unknown dependencies: {sorted(missing)}"
                )
            if step.step_id in step.depends_on:
                raise ValueError(f"Step {step.step_id!r} cannot depend on itself")
            references = _find_references(step.inputs)
            if step.condition is not None:
                if set(step.condition) - {"ref", "operator", "value"}:
                    raise ValueError("condition supports only ref, operator, and value")
                if not {"ref", "operator"}.issubset(step.condition):
                    raise ValueError("condition requires ref and operator")
                if step.condition["operator"] not in {
                    "eq",
                    "ne",
                    "gt",
                    "gte",
                    "lt",
                    "lte",
                    "truthy",
                    "falsy",
                }:
                    raise ValueError("condition uses an unsupported operator")
                if (
                    step.condition["operator"] not in {"truthy", "falsy"}
                    and "value" not in step.condition
                ):
                    raise ValueError("comparison conditions require a value")
                condition_ref = step.condition["ref"]
                if not isinstance(condition_ref, str) or not condition_ref.strip():
                    raise ValueError("condition ref must be a non-empty string")
                references.append(condition_ref)
            # A declared output reference uniquely determines its DAG edge. Canonicalize
            # omitted edges here, then run the same unknown/self/cycle checks below.
            inferred_dependencies = {
                ref.split(".", 1)[0]
                for ref in references
                if "." in ref and ref.split(".", 1)[0] in known
            }
            step.depends_on = list(
                dict.fromkeys([*step.depends_on, *sorted(inferred_dependencies)])
            )
            for ref in references:
                ref_step = ref.split(".", 1)[0]
                if ref_step not in known:
                    raise ValueError(f"Step {step.step_id!r} references unknown step {ref_step!r}")
                if ref_step == step.step_id:
                    raise ValueError(f"Step {step.step_id!r} cannot reference its own output")
                if ref_step not in step.depends_on:
                    raise ValueError(
                        f"Step {step.step_id!r} must declare referenced step "
                        f"{ref_step!r} in depends_on"
                    )
        unknown_outputs = set(self.output_steps) - known
        if unknown_outputs:
            raise ValueError(f"output_steps contain unknown IDs: {sorted(unknown_outputs)}")
        _topological_order(self.steps)  # raises on cycles
        return self


def _find_references(value: Any) -> list[str]:
    refs: list[str] = []
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            ref = value["$ref"]
            if not isinstance(ref, str) or not ref.strip():
                raise ValueError("$ref values must be non-empty strings")
            refs.append(ref)
        else:
            for child in value.values():
                refs.extend(_find_references(child))
    elif isinstance(value, list):
        for child in value:
            refs.extend(_find_references(child))
    return refs


def _topological_order(steps: list[OperationStep]) -> list[str]:
    remaining = {step.step_id: set(step.depends_on) for step in steps}
    order: list[str] = []
    while remaining:
        ready = [step_id for step_id, deps in remaining.items() if not deps]
        if not ready:
            raise ValueError("Experiment plan contains a dependency cycle")
        for step_id in ready:
            order.append(step_id)
            remaining.pop(step_id)
            for deps in remaining.values():
                deps.discard(step_id)
    return order
