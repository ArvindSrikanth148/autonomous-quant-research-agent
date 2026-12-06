"""Preflight validation for research plans before any operation is executed."""
from __future__ import annotations

from typing import Any
from collections.abc import Mapping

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


def _direct_context_ref(value: Any) -> str | None:
    if isinstance(value, dict) and set(value) == {"$context"} and isinstance(value["$context"], str):
        return value["$context"]
    return None


def _iter_refs(value: Any, input_name: str):
    if isinstance(value, dict):
        if set(value) == {"$ref"}:
            yield input_name, value["$ref"]
        elif set(value) == {"$context"}:
            return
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


def _context_bindings(value: Any, step_id: str, input_name: str):
    if isinstance(value, dict):
        if "$context" in value:
            if set(value) != {"$context"} or not isinstance(value["$context"], str):
                raise PlanValidationError(
                    f"Step {step_id!r} input {input_name!r} context binding must contain only '$context'"
                )
            resource = value["$context"]
            yield resource, "dataframe" if resource == "research_dataset" else "unknown"
            return
        for child in value.values():
            yield from _context_bindings(child, step_id, input_name)
    elif isinstance(value, list):
        for child in value:
            yield from _context_bindings(child, step_id, input_name)


def _has_invalid_reserved_key(value: Any) -> bool:
    if isinstance(value, dict):
        reserved = [key for key in value if isinstance(key, str) and key.startswith("$")]
        if reserved:
            return not (len(value) == 1 and reserved[0] in {"$ref", "$context"})
        return any(_has_invalid_reserved_key(child) for child in value.values())
    if isinstance(value, list):
        return any(_has_invalid_reserved_key(child) for child in value)
    return False


def _validate_reference_contracts(
    plan: ExperimentPlan,
    registry: OperationRegistry,
    context_resource_types: Mapping[str, str] | None = None,
) -> None:
    context_resource_types = context_resource_types or {"research_dataset": "dataframe"}
    steps = {step.step_id: step for step in plan.steps}
    declared_outputs = {
        step.step_id: registry.get(step.operation).output_keys for step in plan.steps
    }
    for step in plan.steps:
        consumer = registry.get(step.operation)
        for input_name, value in step.inputs.items():
            expected_type = consumer.input_types.get(input_name)
            for resource_name, resource_type in _context_bindings(value, step.step_id, input_name):
                if resource_name not in context_resource_types:
                    raise PlanValidationError(
                        f"Step {step.step_id!r} references unknown context resource {resource_name!r}"
                    )
                actual_type = context_resource_types[resource_name]
                if expected_type and expected_type != actual_type:
                    raise PlanValidationError(
                        f"Step {step.step_id!r} input {input_name!r} expects {expected_type}, "
                        f"but context resource {resource_name!r} is {actual_type}"
                    )
            if _has_invalid_reserved_key(value):
                raise PlanValidationError(
                    f"Step {step.step_id!r} input {input_name!r} contains an invalid or "
                    "untrusted reserved binding"
                )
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
                and _direct_context_ref(value) is None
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


def _validate_temporal_split_dates(
    plan: ExperimentPlan,
    dataset: pd.DataFrame,
    default_timestamp_column: str,
) -> None:
    """Reject temporal split boundaries that produce an empty partition at preflight."""
    for step in plan.steps:
        if step.operation != "validation.temporal_split":
            continue
        column = step.inputs.get("timestamp_column", default_timestamp_column)
        if not isinstance(column, str) or column not in dataset.columns:
            raise PlanValidationError(
                f"Step {step.step_id!r} temporal split timestamp column {column!r} "
                "is not present in the dataset"
            )
        try:
            timestamps = pd.to_datetime(dataset[column], errors="raise")
            split_date = pd.Timestamp(step.inputs["split_date"])
        except (TypeError, ValueError, KeyError) as exc:
            raise PlanValidationError(
                f"Step {step.step_id!r} temporal split requires a valid split_date and "
                f"parseable {column!r} values"
            ) from exc
        if timestamps.isna().any():
            raise PlanValidationError(
                f"Step {step.step_id!r} temporal split column {column!r} contains missing dates"
            )
        discovery_rows = int((timestamps < split_date).sum())
        validation_rows = int((timestamps >= split_date).sum())
        if not discovery_rows or not validation_rows:
            minimum = timestamps.min().isoformat()
            maximum = timestamps.max().isoformat()
            raise PlanValidationError(
                f"Step {step.step_id!r} split_date {split_date.isoformat()} must leave rows "
                f"on both sides of the boundary in {column!r}; observed range is "
                f"[{minimum}, {maximum}] (discovery_rows={discovery_rows}, "
                f"validation_rows={validation_rows})"
            )


def validate_plan(
    plan: ExperimentPlan,
    registry: OperationRegistry,
    *,
    dataset: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: str = "timestamp",
    target_column: str | None = None,
    max_steps: int = 30,
    context_resource_types: Mapping[str, str] | None = None,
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
        # A named feature may be produced by a trusted dynamic panel transform earlier
        # in this plan. In that case the handler still verifies existence and numeric
        # type against the actual transformed DataFrame at execution time.
        dataset_ref = _direct_ref(step.inputs.get("dataset"))
        generated_panel = False
        if dataset_ref:
            producer_id, dot, output_key = dataset_ref.partition(".")
            producer_step = next((item for item in plan.steps if item.step_id == producer_id), None)
            if producer_step and dot and output_key == "data":
                producer_def = registry.get(producer_step.operation)
                generated_panel = producer_def.output_roles.get("data") == "panel"
        generated = refs if generated_panel else set()
        if generated_panel and target_column:
            generated.discard(target_column)
        undeclared -= generated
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

    _validate_reference_contracts(plan, registry, context_resource_types)
    _validate_temporal_split_dates(plan, dataset, timestamp_column)
    _validate_temporal_model_order(plan)
