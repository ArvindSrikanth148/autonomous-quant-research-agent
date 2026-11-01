"""Execute composable experiment DAGs using explicitly registered operations.

No LLM-generated Python is executed. Plans name operations, provide validated
inputs, and reference outputs from earlier steps. The runtime controls all calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd

from quant_agent.adapters.project1_capabilities import report_capability_gaps
from quant_agent.schemas.execution import ExperimentPlan, _topological_order
from quant_agent.research.operation_registry import (
    OperationDefinition,
    OperationRegistry,
)
from quant_agent.research.plan_validator import validate_plan


LegacyHandler = Callable[[Mapping[str, Any]], Mapping[str, Any]]
OperationHandler = Callable[["ExecutionContext", Mapping[str, Any]], Mapping[str, Any]]


class ExperimentExecutionError(RuntimeError):
    """Raised when a plan or one of its operations fails."""


@dataclass
class ExecutionContext:
    """Shared immutable-ish inputs and run-local artifact store for one plan."""

    dataset: pd.DataFrame
    dataset_id: str
    feature_columns: list[str]
    target_column: str
    timestamp_column: str = "timestamp"
    entity_column: str | None = "entity"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, pd.DataFrame):
            raise TypeError("dataset must be a pandas DataFrame")
        if self.dataset.empty:
            raise ValueError("dataset must not be empty")
        if not self.dataset.columns.is_unique:
            raise ValueError("dataset must not contain duplicate column names")
        if not self.dataset_id.strip():
            raise ValueError("dataset_id must be non-empty")
        if not self.feature_columns or len(self.feature_columns) != len(set(self.feature_columns)):
            raise ValueError("feature_columns must be non-empty and unique")
        missing = (set(self.feature_columns) | {self.target_column, self.timestamp_column}) - set(self.dataset.columns)
        if self.entity_column is not None and self.entity_column not in self.dataset.columns:
            missing.add(self.entity_column)
        if missing:
            raise ValueError(f"Execution dataset is missing columns: {sorted(missing)}")


@dataclass
class ExperimentRunResult:
    """Structured result from an experiment-plan execution."""

    experiment_id: str
    status: str
    step_results: dict[str, dict[str, Any]]
    outputs: dict[str, Any]
    started_at: datetime
    completed_at: datetime
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return run metadata and step summaries without serializing raw artifacts."""
        return {
            "experiment_id": self.experiment_id,
            "status": self.status,
            "step_results": self.step_results,
            "output_step_ids": list(self.outputs),
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "error": self.error,
        }


class ExperimentExecutor:
    """Registry and DAG runtime for reusable and custom research operations."""

    def __init__(self, registry: OperationRegistry | None = None) -> None:
        self._handlers: dict[str, LegacyHandler] = {}
        self._operations: dict[str, OperationHandler] = {}
        self._operation_registry = registry

    def register(self, experiment_type: str, handler: LegacyHandler) -> None:
        """Register a backward-compatible one-request handler."""
        key = self._validate_name(experiment_type)
        if not callable(handler):
            raise TypeError("handler must be callable")
        if key in self._handlers:
            raise ValueError(f"Handler already registered: {key!r}")
        self._handlers[key] = handler

    def register_operation(
        self,
        operation: str,
        handler: OperationHandler,
        *,
        required_inputs: frozenset[str] | set[str] | None = None,
        optional_inputs: frozenset[str] | set[str] | None = None,
        output_keys: frozenset[str] | set[str] = frozenset(),
        input_types: Mapping[str, str] | None = None,
        output_types: Mapping[str, str] | None = None,
        description: str = "",
    ) -> None:
        """Register an operation and optionally declare its preflight input contract.

        Existing custom handlers may omit the contract for backward compatibility.
        Built-ins and custom operations requiring strict input validation should declare it.
        """
        key = self._validate_name(operation)
        if not callable(handler):
            raise TypeError("handler must be callable")
        if key in self._operations:
            raise ValueError(f"Operation already registered: {key!r}")
        self._operations[key] = handler

        if self._operation_registry is not None and key not in self._operation_registry.names():
            # Keep legacy custom handlers working, but persist any explicitly
            # declared contract so the preflight validator can enforce it.
            if required_inputs is not None or optional_inputs is not None:
                self._operation_registry.register(
                    OperationDefinition(
                        name=key,
                        handler=handler,
                        required_inputs=frozenset(required_inputs or ()),
                        optional_inputs=frozenset(optional_inputs or ()),
                        description=description,
                        output_keys=frozenset(output_keys),
                        input_types=dict(input_types or {}),
                        output_types=dict(output_types or {}),
                    )
                )

    def execute(self, experiment_type: str, request: Mapping[str, Any]) -> dict[str, Any]:
        """Run a legacy single-step handler (kept for existing callers)."""
        key = self._validate_name(experiment_type)
        if not isinstance(request, Mapping):
            raise TypeError("request must be a mapping")
        handler = self._handlers.get(key)
        if handler is None:
            raise ValueError(f"No handler registered for {key!r}")
        try:
            result = handler(request)
        except Exception as exc:
            raise ExperimentExecutionError(f"Experiment {key!r} failed: {exc}") from exc
        return self._normalize_result(result, key)

    def execute_plan(self, plan: ExperimentPlan, context: ExecutionContext) -> ExperimentRunResult:
        """Execute a validated operation DAG and preserve intermediate artifacts."""
        if not isinstance(plan, ExperimentPlan):
            raise TypeError("plan must be an ExperimentPlan")
        if not isinstance(context, ExecutionContext):
            raise TypeError("context must be an ExecutionContext")
        if context.dataset_id != plan.dataset_id:
            raise ValueError("ExecutionContext dataset_id does not match ExperimentPlan dataset_id")

        by_id = {step.step_id: step for step in plan.steps}
        order = _topological_order(plan.steps)

        gaps = report_capability_gaps(
            [*plan.required_capabilities, *(step.operation for step in plan.steps)],
            list(self._operations),
        )
        if gaps:
            details = "; ".join(f"{item['capability']}: {item['reason']}" for item in gaps)
            raise ExperimentExecutionError(f"Unsupported required capabilities: {details}")

        # Validate the entire plan before executing any handler. Trusted operation
        # contracts are copied into a per-run registry. Legacy custom operations
        # without contracts are admitted using their planned input keys, preserving
        # backwards compatibility while still preflighting all registered handlers.
        if self._operation_registry is not None:
            preflight_registry = OperationRegistry()
            for registered_name in self._operation_registry.names():
                preflight_registry.register(self._operation_registry.get(registered_name))

            planned_input_keys: dict[str, set[str]] = {}
            for step in plan.steps:
                planned_input_keys.setdefault(step.operation, set()).update(step.inputs)

            for operation_name, handler in self._operations.items():
                if operation_name not in preflight_registry.names():
                    preflight_registry.register(
                        OperationDefinition(
                            name=operation_name,
                            handler=handler,
                            optional_inputs=frozenset(planned_input_keys.get(operation_name, set())),
                            description="Legacy custom operation without a declared input contract.",
                        )
                    )

            validate_plan(
                plan,
                preflight_registry,
                dataset=context.dataset,
                feature_columns=context.feature_columns,
            )
        else:
            # Compatibility for directly constructed executors without a registry.
            for step_id in order:
                step = by_id[step_id]
                if step.operation not in self._operations:
                    raise ExperimentExecutionError(
                        f"Unsupported required capability {step.operation!r}: no operation "
                        f"with this ID is registered in the current executor (step {step.step_id!r})"
                    )

        started = datetime.now(timezone.utc)
        artifacts: dict[str, dict[str, Any]] = {}
        summaries: dict[str, dict[str, Any]] = {}
        try:
            for step_id in order:
                step = by_id[step_id]
                handler = self._operations.get(step.operation)
                if handler is None:
                    raise ExperimentExecutionError(
                        f"No operation registered for {step.operation!r} (step {step.step_id!r})"
                    )
                if step.condition is not None and not self._condition_passes(step.condition, artifacts):
                    skipped = {"ok": True, "skipped": True, "reason": "condition evaluated false"}
                    artifacts[step_id] = skipped
                    summaries[step_id] = dict(skipped)
                    continue
                resolved_inputs = self._resolve_references(step.inputs, artifacts)
                try:
                    result = handler(context, resolved_inputs)
                except Exception as exc:
                    raise ExperimentExecutionError(
                        f"Step {step.step_id!r} ({step.operation}) failed: {exc}"
                    ) from exc
                normalized = self._normalize_result(result, step.operation)
                artifacts[step_id] = normalized
                summaries[step_id] = self._summarize_result(normalized)
            selected = plan.output_steps or [order[-1]]
            return ExperimentRunResult(
                experiment_id=str(plan.experiment_id), status="succeeded",
                step_results=summaries, outputs={step_id: artifacts[step_id] for step_id in selected},
                started_at=started, completed_at=datetime.now(timezone.utc),
            )
        except Exception as exc:
            raise ExperimentExecutionError(
                f"Experiment plan {plan.experiment_id} failed: {exc}"
            ) from exc

    @staticmethod
    def _validate_name(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("operation/experiment type must be a non-empty string")
        return name.strip()

    @staticmethod
    def _normalize_result(result: Any, label: str) -> dict[str, Any]:
        if not isinstance(result, Mapping):
            raise ExperimentExecutionError(f"Handler for {label!r} must return a mapping")
        output = dict(result)
        output.setdefault("experiment_type", label)
        output.setdefault("ok", True)
        if output["ok"] is not True:
            raise ExperimentExecutionError(f"Handler for {label!r} returned an unsuccessful result")
        return output

    @classmethod
    def _resolve_references(cls, value: Any, artifacts: Mapping[str, Mapping[str, Any]]) -> Any:
        if isinstance(value, dict):
            if set(value) == {"$ref"}:
                ref = value["$ref"]
                step_id, dot, output_key = ref.partition(".")
                if step_id not in artifacts:
                    raise ExperimentExecutionError(f"Referenced step {step_id!r} has not executed")
                if not dot:
                    return artifacts[step_id]
                if output_key not in artifacts[step_id]:
                    raise ExperimentExecutionError(
                        f"Step {step_id!r} has no output {output_key!r}"
                    )
                return artifacts[step_id][output_key]
            return {key: cls._resolve_references(child, artifacts) for key, child in value.items()}
        if isinstance(value, list):
            return [cls._resolve_references(child, artifacts) for child in value]
        return value

    @classmethod
    def _condition_passes(
        cls, condition: Mapping[str, Any], artifacts: Mapping[str, Mapping[str, Any]]
    ) -> bool:
        """Evaluate a declarative scalar predicate without evaluating code."""
        resolved = cls._resolve_references({"$ref": condition["ref"]}, artifacts)
        operator = condition["operator"]
        expected = condition.get("value")
        if operator == "truthy":
            return bool(resolved)
        if operator == "falsy":
            return not bool(resolved)
        try:
            if operator == "eq": return resolved == expected
            if operator == "ne": return resolved != expected
            if operator == "gt": return resolved > expected
            if operator == "gte": return resolved >= expected
            if operator == "lt": return resolved < expected
            if operator == "lte": return resolved <= expected
        except TypeError as exc:
            raise ExperimentExecutionError(
                f"Condition comparison failed for operator {operator!r}: {exc}"
            ) from exc
        raise ExperimentExecutionError(f"Unsupported condition operator: {operator!r}")

    @staticmethod
    def _summarize_result(result: Mapping[str, Any]) -> dict[str, Any]:
        summary: dict[str, Any] = {"ok": result.get("ok", True)}
        for key, value in result.items():
            if key == "ok":
                continue
            if isinstance(value, pd.DataFrame):
                summary[key] = {"type": "DataFrame", "rows": len(value), "columns": list(value.columns)}
            elif isinstance(value, pd.Series):
                summary[key] = {"type": "Series", "rows": len(value), "name": value.name}
            elif isinstance(value, (str, int, float, bool)) or value is None:
                summary[key] = value
            elif isinstance(value, list):
                summary[key] = value
            elif isinstance(value, dict):
                summary[key] = value
            else:
                summary[key] = {"type": type(value).__name__}
        return summary


def make_project1_ic_handler(
    adapter: Any,
    *,
    normalized_df: pd.DataFrame,
    dataset_id: str,
    expression: dict[str, Any],
    signal_name: str,
    target_column: str,
    feature_columns: list[str],
    timestamp_column: str = "timestamp",
    entity_column: str | None = "entity",
) -> LegacyHandler:
    """Build a legacy single-step handler for Project 1's existing IC bridge."""
    if not isinstance(normalized_df, pd.DataFrame):
        raise TypeError("normalized_df must be a pandas DataFrame")
    if not isinstance(expression, dict):
        raise TypeError("expression must be a dictionary")
    if not isinstance(signal_name, str) or not signal_name.strip():
        raise ValueError("signal_name must be a non-empty string")

    def handle(request: Mapping[str, Any]) -> Mapping[str, Any]:
        result = adapter.evaluate_normalized_dataset_ic(
            normalized_df=normalized_df, dataset_id=dataset_id, expression=expression,
            signal_name=signal_name, target_column=target_column,
            feature_columns=feature_columns, timestamp_column=timestamp_column,
            entity_column=entity_column,
        )
        if not isinstance(result, Mapping):
            raise TypeError("Project 1 adapter must return a mapping")
        output = dict(result)
        if request.get("experiment_id") is not None:
            output["experiment_id"] = request["experiment_id"]
        output["experiment_type"] = "ic_evaluation"
        output.setdefault("ok", True)
        return output
    return handle


def register_project1_ic_operation(executor: ExperimentExecutor, adapter: Any) -> None:
    """Register Project 1 IC as one operation in the general plan runtime."""
    def handle(context: ExecutionContext, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        expression = inputs.get("expression")
        if hasattr(expression, "model_dump"):
            expression = expression.model_dump(mode="json")
        if not isinstance(expression, dict):
            raise TypeError("expression must be a validated expression dictionary")
        signal_name = inputs.get("signal_name", "candidate_signal")
        target_column = inputs.get("target_column", context.target_column)
        feature_columns = inputs.get("feature_columns", context.feature_columns)
        evaluate = getattr(adapter, "evaluate_signal_metrics", None)
        if evaluate is None:
            evaluate = adapter.evaluate_normalized_dataset_ic
        result = evaluate(
            context.dataset, dataset_id=context.dataset_id, expression=expression,
            signal_name=signal_name, target_column=target_column,
            feature_columns=list(feature_columns), timestamp_column=context.timestamp_column,
            entity_column=context.entity_column,
        )
        return result
    executor.register_operation(
        "project1.cross_sectional_ic",
        handle,
        required_inputs=frozenset({"expression"}),
        optional_inputs=frozenset({"signal_name", "target_column", "feature_columns"}),
        output_keys=frozenset({"mean_ic", "mean_rank_ic", "rows_evaluated", "ok"}),
        description="Evaluate a signal through the Project 1 adapter.",
    )


def build_default_executor(project1_adapter: Any | None = None) -> ExperimentExecutor:
    """Create the standard operation library with automatic plan preflight."""
    from quant_agent.adapters.project1_operations import build_composable_registry

    registry = build_composable_registry(include_builtin=True)
    executor = ExperimentExecutor(registry=registry)
    registry.install_on(executor)

    if project1_adapter is not None:
        register_project1_ic_operation(executor, project1_adapter)

    return executor
