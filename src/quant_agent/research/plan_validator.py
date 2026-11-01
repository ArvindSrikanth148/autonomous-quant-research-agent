"""Preflight validation for research plans before any operation is executed."""
from __future__ import annotations

from typing import Any

import pandas as pd

from quant_agent.adapters.project1_capabilities import report_capability_gaps
from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.schemas.execution import ExperimentPlan


class PlanValidationError(ValueError):
    """Raised when a syntactically valid plan violates runtime research constraints."""


def _feature_references(value: Any) -> set[str]:
    """Collect feature names from serialized SignalExpression-shaped dictionaries."""
    found: set[str] = set()
    if isinstance(value, dict):
        if value.get("kind") == "feature" and isinstance(value.get("feature"), str):
            found.add(value["feature"])
        for child in value.values():
            found.update(_feature_references(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_feature_references(child))
    return found


def _direct_ref(value: Any) -> str | None:
    if isinstance(value, dict) and set(value) == {"$ref"}:
        return value["$ref"]
    return None


def _iter_refs(value: Any, input_name: str):
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            yield input_name, value["$ref"]
        else:
            for child in value.values():
                yield from _iter_refs(child, input_name)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_refs(child, input_name)


def _iter_bare_step_output_strings(value: Any):
    """Yield strings that look exactly like references to a declared step output."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        if set(value) != {"$ref"}:
            for child in value.values():
                yield from _iter_bare_step_output_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_bare_step_output_strings(child)


def _validate_reference_contracts(plan: ExperimentPlan, registry: OperationRegistry) -> None:
    steps = {step.step_id: step for step in plan.steps}
    declared_outputs = {
        step.step_id: registry.get(step.operation).output_keys for step in plan.steps
    }
    for step in plan.steps:
        consumer = registry.get(step.operation)
        for input_name, value in step.inputs.items():
            expected_type = consumer.input_types.get(input_name)
            # Preserve dotted scalar parameters. Reject only an exact match for a known
            # producer output when the consumer contract says this input is structured.
            if expected_type in {"dataframe", "series", "mapping"}:
                for candidate in _iter_bare_step_output_strings(value):
                    producer_id, dot, output_key = candidate.partition(".")
                    if dot and output_key in declared_outputs.get(producer_id, ()):
                        raise PlanValidationError(
                            f"Step {step.step_id!r} input {input_name!r} contains bare output "
                            f"reference {candidate!r}; use {{'$ref': {candidate!r}}}"
                        )
            is_typed_literal = (
                expected_type == "dataframe" and isinstance(value, pd.DataFrame)
            ) or (expected_type == "series" and isinstance(value, pd.Series))
            if (
                expected_type in {"dataframe", "series"}
                and _direct_ref(value) is None
                and not is_typed_literal
            ):
                raise PlanValidationError(
                    f"Step {step.step_id!r} input {input_name!r} expects a {expected_type} "
                    "value or a declared step-output $ref; literal IDs and names are not data"
                )
            if (
                expected_type == "mapping"
                and _direct_ref(value) is None
                and not isinstance(value, dict)
            ):
                raise PlanValidationError(
                    f"Step {step.step_id!r} input {input_name!r} expects a mapping or a "
                    "declared step-output $ref"
                )
            for _, ref in _iter_refs(value, input_name):
                producer_id, dot, output_key = ref.partition(".")
                producer_step = steps[producer_id]
                producer = registry.get(producer_step.operation)
                if (dot and producer.output_keys and output_key not in producer.output_keys
                        and not producer.allow_dynamic_output_keys):
                    raise PlanValidationError(
                        f"Step {step.step_id!r} references undeclared output {output_key!r} "
                        f"from step {producer_id!r} ({producer_step.operation})"
                    )
                produced_type = producer.output_types.get(output_key) if dot else "mapping"
                if produced_type and expected_type and produced_type != expected_type:
                    raise PlanValidationError(
                        f"Step {step.step_id!r} input {input_name!r} expects {expected_type}, "
                        f"but reference {ref!r} produces {produced_type}"
                    )


def _validate_temporal_model_order(plan: ExperimentPlan) -> None:
    """Require model fitting/evaluation inputs to originate at chronological splits."""
    steps = {step.step_id: step for step in plan.steps}
    def feature_ancestors(step_id: str, seen: set[str] | None = None) -> set[str]:
        seen = set() if seen is None else seen
        if step_id in seen:
            return set()
        seen.add(step_id)
        current = steps[step_id]
        found = {current.operation} if current.operation.startswith(("p1.features.", "p1.signals.")) else set()
        for dependency in current.depends_on:
            found.update(feature_ancestors(dependency, seen))
        return found
    split_outputs = {
        "p1.validation.oos_split": {"result_1", "result_2"},
        "validation.temporal_split": {"discovery", "validation"},
    }
    for step in plan.steps:
        if step.operation == "model.fit_ridge":
            split_ids: set[str] = set()
            train_split_id: str | None = None
            validation_split_id: str | None = None
            validation_output_key: str | None = None
            for input_name, allowed in (
                ("train_df", {"result_1", "discovery"}),
                ("validation_df", {"result_1", "result_2", "validation"}),
            ):
                ref = _direct_ref(step.inputs.get(input_name))
                if not ref or "." not in ref:
                    raise PlanValidationError(
                        f"Step {step.step_id!r} ({step.operation}) requires {input_name} "
                        "to reference a chronological split output directly"
                    )
                producer_id, output_key = ref.split(".", 1)
                producer_step = steps[producer_id]
                if producer_step.operation not in split_outputs or output_key not in allowed:
                    raise PlanValidationError(
                        f"Step {step.step_id!r} {input_name} must come from the earlier "
                        "training or validation output of a chronological split"
                    )
                split_ids.add(producer_id)
                if input_name == "train_df":
                    train_split_id = producer_id
                else:
                    validation_split_id = producer_id
                    validation_output_key = output_key
            if len(split_ids) > 2 or train_split_id is None or validation_split_id is None:
                raise PlanValidationError(
                    f"Step {step.step_id!r} train_df and validation_df must come from one chronological split chain"
                )
            for split_id in split_ids:
                split_input_ref = _direct_ref(steps[split_id].inputs.get("panel"))
                if split_input_ref:
                    upstream_id = split_input_ref.split(".", 1)[0]
                    known_features = feature_ancestors(upstream_id)
                    if known_features:
                        raise PlanValidationError(
                            f"Step {step.step_id!r} cannot fit after planned feature operations "
                            f"ran before split {split_id!r}: {sorted(known_features)}"
                        )
            if train_split_id != validation_split_id:
                validation_split = steps[validation_split_id]
                parent_ref = _direct_ref(validation_split.inputs.get("panel"))
                expected_parent_key = (
                    "result_2"
                    if steps[train_split_id].operation == "p1.validation.oos_split"
                    else "validation"
                )
                if (parent_ref != f"{train_split_id}.{expected_parent_key}"
                        or validation_output_key not in {"result_1", "validation"}):
                    raise PlanValidationError(
                        f"Step {step.step_id!r} training and validation partitions must come from "
                        "the same split or consecutive nested chronological splits"
                    )
            elif validation_output_key not in {"result_2", "validation"}:
                raise PlanValidationError(
                    f"Step {step.step_id!r} validation_df must use the validation partition"
                )
        elif step.operation == "model.predict_ridge":
            ref = _direct_ref(step.inputs.get("panel"))
            if not ref or "." not in ref:
                raise PlanValidationError(
                    f"Step {step.step_id!r} ({step.operation}) requires panel to reference "
                    "a chronological split output directly"
                )
            producer_id, output_key = ref.split(".", 1)
            producer_step = steps[producer_id]
            if producer_step.operation not in split_outputs or output_key not in split_outputs[producer_step.operation]:
                raise PlanValidationError(
                    f"Step {step.step_id!r} prediction panel must come from a chronological split"
                )


def validate_plan(
    plan: ExperimentPlan,
    registry: OperationRegistry,
    *,
    dataset: pd.DataFrame,
    feature_columns: list[str],
    max_steps: int = 30,
) -> None:
    """Validate operations, dataset features, and execution bounds without running them.

    References are checked against declared output keys and known type metadata.
    Types not described by a contract remain runtime-validated by the handler.
    """
    if not isinstance(plan, ExperimentPlan):
        raise TypeError("plan must be an ExperimentPlan")
    if not isinstance(registry, OperationRegistry):
        raise TypeError("registry must be an OperationRegistry")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if not isinstance(dataset, pd.DataFrame) or dataset.empty:
        raise PlanValidationError("dataset must be a non-empty pandas DataFrame")
    if not dataset.columns.is_unique:
        raise PlanValidationError("dataset must not contain duplicate columns")
    if len(plan.steps) > max_steps:
        raise PlanValidationError(
            f"plan has {len(plan.steps)} steps; maximum is {max_steps}"
        )

    used_operations = {step.operation for step in plan.steps}
    unused_requirements = set(plan.required_capabilities) - used_operations
    if unused_requirements:
        raise PlanValidationError(
            f"Required capabilities are declared but absent from the workflow: {sorted(unused_requirements)}"
        )
    gaps = report_capability_gaps(
        [*plan.required_capabilities, *(step.operation for step in plan.steps)],
        list(registry.names()),
    )
    if gaps:
        step_by_operation = {step.operation: step.step_id for step in plan.steps}
        formatted = "; ".join(
            f"Step {step_by_operation[gap['capability']]!r}: {gap['capability']}: {gap['reason']}"
            if gap["capability"] in step_by_operation
            else f"{gap['capability']}: {gap['reason']}"
            for gap in gaps
        )
        raise PlanValidationError(f"Unsupported required capabilities: {formatted}")

    available = set(feature_columns)
    missing_features = available - set(dataset.columns)
    if missing_features:
        raise PlanValidationError(
            f"Declared features missing from dataset: {sorted(missing_features)}"
        )

    for step in plan.steps:
        try:
            definition = registry.get(step.operation)
            # Input keys are known at preflight, even if $ref values resolve later.
            registry.validate_inputs(step.operation, step.inputs)
        except (ValueError, TypeError) as exc:
            raise PlanValidationError(f"Step {step.step_id!r}: {exc}") from exc

        refs = _feature_references(step.inputs)
        undeclared = refs - available
        if undeclared:
            raise PlanValidationError(
                f"Step {step.step_id!r} references features outside "
                f"feature_columns: {sorted(undeclared)}"
            )

        # Every executable operation must declare its output contract.
        if not definition.output_keys:
            raise PlanValidationError(
                f"Operation {step.operation!r} declares no output contract"
            )

    _validate_reference_contracts(plan, registry)
    _validate_temporal_model_order(plan)
