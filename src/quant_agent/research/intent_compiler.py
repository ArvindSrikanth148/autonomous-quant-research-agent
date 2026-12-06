"""Deterministically lower scientific research intent into the trusted DAG schema.

The compiler performs no operation calls. Successful plans still pass the existing
PlanValidator and executor runtime checks.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pandas as pd

from quant_agent.research.intent_validator import validate_research_intent
from quant_agent.research.operation_contracts import (
    CompatibilityStatus, PortContract, RuntimeConnectionEvidence,
    evaluate_compatibility,
)
from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.research.plan_validator import PlanValidationError, validate_plan
from quant_agent.schemas.execution import ExperimentPlan, OperationStep
from quant_agent.schemas.research_intent import (
    IntentOperation,
    IntentSource,
    ResearchPlanIntent,
    find_intent_dependency_cycle,
)


class CompilationStatus(StrEnum):
    INTENT_VALID = "INTENT_VALID"
    COMPILABLE = "COMPILABLE"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    INVALID_INTENT = "INVALID_INTENT"
    INVALID_DAG = "INVALID_DAG"
    VALIDATION_FAILED = "VALIDATION_FAILED"


@dataclass(frozen=True)
class CompilerContext:
    """Owner-trusted declarations and dataset used for deterministic preflight."""

    dataset: pd.DataFrame
    dataset_id: str
    feature_columns: tuple[str, ...]
    target_column: str
    timestamp_column: str = "timestamp"
    entity_column: str | None = "entity"
    context_resources: Mapping[str, Any] = field(default_factory=dict)
    context_resource_types: Mapping[str, str] = field(default_factory=dict)
    resource_roles: Mapping[str, str] = field(default_factory=dict)
    column_roles: Mapping[str, str] = field(default_factory=dict)
    resource_column_roles: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    verified_dynamic_output_keys: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    verified_runtime_connections: Mapping[str, RuntimeConnectionEvidence] = field(default_factory=dict)
    max_steps: int = 30
    plan_name: str | None = None
    plan_created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, pd.DataFrame) or self.dataset.empty:
            raise ValueError("CompilerContext.dataset must be a non-empty DataFrame")
        if not self.dataset_id or not self.dataset_id.strip():
            raise ValueError("CompilerContext.dataset_id must be non-empty")
        if self.max_steps < 1:
            raise ValueError("CompilerContext.max_steps must be positive")
        object.__setattr__(self, "feature_columns", tuple(self.feature_columns))
        object.__setattr__(self, "context_resources", MappingProxyType(dict(self.context_resources)))
        types = {"research_dataset": "dataframe", **dict(self.context_resource_types)}
        if "research_dataset" in self.context_resources:
            raise ValueError("research_dataset is reserved")
        for name, resource in self.context_resources.items():
            actual = ("dataframe" if isinstance(resource, pd.DataFrame) else
                      "series" if isinstance(resource, pd.Series) else
                      "mapping" if isinstance(resource, Mapping) else "scalar")
            if name in types and types[name] != actual:
                raise ValueError(f"context resource {name!r} type declaration {types[name]!r} conflicts with actual {actual!r}")
            types[name] = actual
        object.__setattr__(self, "context_resource_types", MappingProxyType(types))
        object.__setattr__(self, "resource_roles", MappingProxyType(dict(self.resource_roles)))
        object.__setattr__(self, "column_roles", MappingProxyType(dict(self.column_roles)))
        object.__setattr__(self, "resource_column_roles", MappingProxyType({
            name: MappingProxyType(dict(roles)) for name, roles in self.resource_column_roles.items()
        }))
        object.__setattr__(self, "verified_runtime_connections", MappingProxyType(dict(self.verified_runtime_connections)))
        object.__setattr__(self, "verified_dynamic_output_keys", MappingProxyType({
            key: tuple(value) for key, value in self.verified_dynamic_output_keys.items()
        }))

    @classmethod
    def from_execution_context(cls, execution_context: Any, **kwargs: Any) -> CompilerContext:
        """Build trusted declarations from the existing owner-supplied runtime context."""
        resource_types = execution_context.context_resource_types()
        roles = {"research_dataset": "execution_dataset"}
        roles.update(kwargs.pop("resource_roles", {}))
        columns = dict(kwargs.pop("column_roles", {}))
        columns.setdefault(execution_context.timestamp_column, "date")
        columns.setdefault(execution_context.target_column, "target")
        for name in execution_context.feature_columns:
            columns.setdefault(name, "feature")
        if execution_context.entity_column:
            columns.setdefault(execution_context.entity_column, "entity")
        resource_column_roles = dict(kwargs.pop("resource_column_roles", {}))
        resource_column_roles.setdefault("research_dataset", columns)
        return cls(
            dataset=execution_context.dataset,
            dataset_id=execution_context.dataset_id,
            feature_columns=tuple(execution_context.feature_columns),
            target_column=execution_context.target_column,
            timestamp_column=execution_context.timestamp_column,
            entity_column=execution_context.entity_column,
            context_resources=execution_context.context_resources,
            context_resource_types=resource_types,
            resource_roles=roles,
            column_roles=columns,
            resource_column_roles=resource_column_roles,
            **kwargs,
        )

    def resource_names(self) -> tuple[str, ...]:
        return tuple(sorted({"research_dataset", *self.context_resources.keys()}))


@dataclass(frozen=True)
class CompilationDiagnostic:
    code: str
    severity: str
    reason: str
    next_action: str
    operation_alias: str | None = None
    operation_id: str | None = None
    port: str | None = None
    candidate_sources: tuple[str, ...] = ()

    def model_dump(self) -> dict[str, Any]:
        return {
            "code": self.code, "severity": self.severity, "reason": self.reason,
            "next_action": self.next_action, "operation_alias": self.operation_alias,
            "operation_id": self.operation_id, "port": self.port,
            "candidate_sources": list(self.candidate_sources),
        }


@dataclass
class CompilationResult:
    status: CompilationStatus
    plan: ExperimentPlan | None = None
    alias_to_step: dict[str, str] = field(default_factory=dict)
    resolved_sources: dict[str, str] = field(default_factory=dict)
    dependencies: dict[str, list[str]] = field(default_factory=dict)
    output_steps: list[str] = field(default_factory=list)
    compatibility_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    runtime_obligations: list[dict[str, Any]] = field(default_factory=list)
    missing_prerequisites: list[CompilationDiagnostic] = field(default_factory=list)
    ambiguities: list[CompilationDiagnostic] = field(default_factory=list)
    errors: list[CompilationDiagnostic] = field(default_factory=list)
    intent_metadata: dict[str, Any] = field(default_factory=dict)

    def model_dump(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "plan": self.plan.model_dump(mode="json") if self.plan else None,
            "alias_to_step": dict(self.alias_to_step),
            "resolved_sources": dict(self.resolved_sources),
            "dependencies": {key: list(value) for key, value in self.dependencies.items()},
            "output_steps": list(self.output_steps),
            "compatibility_diagnostics": self.compatibility_diagnostics,
            "runtime_obligations": self.runtime_obligations,
            "missing_prerequisites": [item.model_dump() for item in self.missing_prerequisites],
            "ambiguities": [item.model_dump() for item in self.ambiguities],
            "errors": [item.model_dump() for item in self.errors],
            "intent_metadata": self.intent_metadata,
        }


def compile_research_intent(
    intent: ResearchPlanIntent,
    registry: OperationRegistry,
    context: CompilerContext,
) -> CompilationResult:
    """Compile only resolved, selected scientific choices and validate the DAG."""
    validation = validate_research_intent(intent, registry)
    if not validation.valid:
        diagnostics = [CompilationDiagnostic(
            code=item["code"], severity=item["severity"], reason=item["message"],
            next_action="Correct the intent or select a registered operation.",
            operation_alias=item.get("operation_alias"), operation_id=item.get("operation_id"),
            port=item.get("input_name") or item.get("output_key"),
        ) for item in validation.diagnostics if item["severity"] == "error"]
        return CompilationResult(CompilationStatus.INVALID_INTENT, errors=diagnostics)

    operations = {item.alias: item for item in intent.operations}
    cycle = _dependency_cycle(operations)
    if cycle:
        return CompilationResult(CompilationStatus.INVALID_DAG, errors=[CompilationDiagnostic(
            "DEPENDENCY_CYCLE", "error", " -> ".join(cycle),
            "Revise explicit source choices; no scientific operation was removed.",
        )])
    unresolved_selection = [item for item in intent.operations if item.selection == "unresolved"]
    if unresolved_selection:
        return CompilationResult(CompilationStatus.NEEDS_CLARIFICATION, ambiguities=[
            CompilationDiagnostic(
                "UNRESOLVED_METHOD_SELECTION", "warning",
                f"operation alias {item.alias!r} has unresolved execution selection",
                "Select the method for execution or mark it as informational consideration.",
                item.alias, item.operation_id,
            ) for item in unresolved_selection
        ])
    selected = [item for item in intent.operations if item.selection == "execute"]
    if not selected:
        return CompilationResult(CompilationStatus.NEEDS_CLARIFICATION, ambiguities=[CompilationDiagnostic(
            "NO_SELECTED_OPERATIONS", "warning", "intent has no operation selected for execution",
            "Select one or more methods; consideration alternatives are not executed.",
        )])
    selected_aliases = {item.alias for item in selected}
    for alternative in intent.alternatives:
        if alternative.selection == "unresolved":
            return CompilationResult(CompilationStatus.NEEDS_CLARIFICATION, ambiguities=[CompilationDiagnostic(
                "UNRESOLVED_ALTERNATIVE", "warning", alternative.description,
                "Resolve whether the alternative is informational or selected for comparison.",
            )])
        if alternative.selection == "compare_selected" and not set(alternative.operation_aliases).issubset(selected_aliases):
            return CompilationResult(CompilationStatus.NEEDS_CLARIFICATION, ambiguities=[CompilationDiagnostic(
                "ALTERNATIVE_NOT_SELECTED", "warning", alternative.description,
                "Mark every comparison operation as selected; alternatives are never silently executed.",
                candidate_sources=tuple(alternative.operation_aliases),
            )])

    if len(selected) > context.max_steps:
        return _error(CompilationStatus.INVALID_DAG, "STEP_LIMIT", f"{len(selected)} selected operations exceed max_steps={context.max_steps}", "Reduce selected operations without dropping a required method.")

    alias_to_step = {item.alias: _step_id(item.alias) for item in selected}
    selected_by_alias = {item.alias: item for item in selected}
    inputs_by_alias: dict[str, dict[str, Any]] = {}
    dependencies: dict[str, set[str]] = {item.alias: set() for item in selected}
    resolved_sources: dict[str, str] = {}
    compatibility: list[dict[str, Any]] = []
    obligations: list[dict[str, Any]] = []
    missing: list[CompilationDiagnostic] = []
    ambiguities: list[CompilationDiagnostic] = []

    for operation in selected:
        definition = registry.get(operation.operation_id)
        inputs = dict(operation.parameters)
        if operation.feature_choices:
            unknown_features = set(operation.feature_choices) - set(context.feature_columns)
            if unknown_features:
                missing.append(CompilationDiagnostic(
                    "UNKNOWN_FEATURE", "error", f"features are absent from context: {sorted(unknown_features)}",
                    "Choose declared dataset features.", operation.alias, operation.operation_id,
                ))
            if "feature_columns" in definition.required_inputs | definition.optional_inputs:
                inputs.setdefault("feature_columns", list(operation.feature_choices))
            elif not set(operation.feature_choices).issubset(_parameter_feature_names(operation.parameters)):
                missing.append(CompilationDiagnostic(
                    "UNREPRESENTABLE_FEATURE_CHOICE", "error",
                    "feature_choices do not map to a declared feature_columns input or supplied expression",
                    "Represent the chosen feature in a declared operation input; no transform is invented.",
                    operation.alias, operation.operation_id,
                ))
        missing_source_decisions: set[str] = set()
        for required_input in sorted(definition.required_inputs):
            if required_input not in inputs and required_input not in operation.sources:
                missing_source_decisions.add(required_input)
                missing.append(CompilationDiagnostic(
                    "SOURCE_DECISION_REQUIRED", "error",
                    f"required input {required_input!r} has no value or explicit source decision",
                    "Select a source or explicitly request mode='infer'; omission does not authorize source inference.",
                    operation.alias, operation.operation_id, required_input,
                ))
        for input_name, source in operation.sources.items():
            if source.mode == "unresolved":
                missing.append(CompilationDiagnostic(
                    "UNRESOLVED_SOURCE", "error", source.clarification or "source is unresolved",
                    "Select a source or provide enough contract evidence for unique inference.",
                    operation.alias, operation.operation_id, input_name,
                ))
                continue
            if source.mode == "selected":
                resolved, producer_alias = _resolve_selected_source(
                    operation, input_name, source, registry, context, selected_by_alias,
                    compatibility, obligations, ambiguities, missing,
                )
                if resolved is not None:
                    inputs[input_name] = resolved
                    resolved_sources[f"{operation.alias}.{input_name}"] = _source_label(source, producer_alias)
                    if producer_alias:
                        dependencies[operation.alias].add(producer_alias)
                continue
            resolved, producer_alias = _infer_source(
                operation, input_name, registry, context, selected_by_alias,
                compatibility, obligations, ambiguities, missing,
            )
            if resolved is not None:
                inputs[input_name] = resolved
                resolved_sources[f"{operation.alias}.{input_name}"] = f"inferred:{_source_label(source, producer_alias)}"
                if producer_alias:
                    dependencies[operation.alias].add(producer_alias)
        for required_input in definition.required_inputs:
            if required_input not in inputs:
                if required_input not in missing_source_decisions:
                    missing.append(CompilationDiagnostic(
                    "MISSING_REQUIRED_INPUT", "error",
                    f"required input {required_input!r} has no supplied parameter or selected source",
                    "Provide a scientific value/source or resolve a trusted context binding.",
                    operation.alias, operation.operation_id, required_input,
                    ))
            elif (definition.input_types.get(required_input) in {"dataframe", "series"}
                  and required_input not in operation.sources):
                missing.append(CompilationDiagnostic(
                    "MISSING_TYPED_SOURCE", "error",
                    f"{definition.input_types[required_input]} input {required_input!r} cannot be supplied as a JSON parameter",
                    "Select a compatible operation output or allowlisted context resource; no conversion is inserted.",
                    operation.alias, operation.operation_id, required_input,
                ))
        inputs_by_alias[operation.alias] = inputs

    if ambiguities:
        return CompilationResult(CompilationStatus.NEEDS_CLARIFICATION,
                                 alias_to_step=alias_to_step, resolved_sources=resolved_sources,
                                 compatibility_diagnostics=compatibility, runtime_obligations=obligations,
                                 missing_prerequisites=missing, ambiguities=ambiguities)
    if missing:
        invalid_dag_codes = {"INCOMPATIBLE_SOURCE", "UNKNOWN_OR_UNVERIFIED_OUTPUT",
                             "SOURCE_TYPE_MISMATCH", "UNREPRESENTABLE_FEATURE_CHOICE"}
        status = (CompilationStatus.INVALID_DAG
                  if any(item.code in invalid_dag_codes for item in missing)
                  else CompilationStatus.INSUFFICIENT_EVIDENCE)
        return CompilationResult(status,
                                 alias_to_step=alias_to_step, resolved_sources=resolved_sources,
                                 compatibility_diagnostics=compatibility, runtime_obligations=obligations,
                                 missing_prerequisites=missing)

    topo, topo_cycle = _topological_aliases(selected, dependencies)
    if topo_cycle:
        return CompilationResult(CompilationStatus.INVALID_DAG, alias_to_step=alias_to_step,
                                 errors=[CompilationDiagnostic("DEPENDENCY_CYCLE", "error", " -> ".join(topo_cycle),
                                                               "Revise source selections.")])
    steps: list[OperationStep] = []
    try:
        for alias in topo:
            operation = selected_by_alias[alias]
            description = operation.rationale or registry.get(operation.operation_id).description or operation.operation_id
            if len(description) > 1000:
                raise ValueError(f"description for alias {alias!r} exceeds OperationStep limit")
            steps.append(OperationStep(
                step_id=alias_to_step[alias], operation=operation.operation_id,
                inputs=inputs_by_alias[alias],
                depends_on=sorted(alias_to_step[parent] for parent in dependencies[alias]),
                description=description,
            ))
        output_steps, output_errors = _resolve_outputs(
            intent, selected_by_alias, alias_to_step, dependencies, registry, context
        )
        if output_errors:
            return CompilationResult(CompilationStatus.NEEDS_CLARIFICATION,
                                     alias_to_step=alias_to_step, resolved_sources=resolved_sources,
                                     dependencies={alias_to_step[k]: sorted(alias_to_step[x] for x in v) for k, v in dependencies.items()},
                                     compatibility_diagnostics=compatibility, runtime_obligations=obligations,
                                     ambiguities=output_errors)
        plan = ExperimentPlan(
            experiment_id=uuid5(NAMESPACE_URL, _intent_fingerprint(intent, context)),
            created_at=context.plan_created_at,
            name=context.plan_name or _plan_name(intent.research_question),
            research_question=intent.research_question,
            dataset_id=context.dataset_id,
            steps=steps,
            output_steps=output_steps,
            required_capabilities=sorted({item.operation_id for item in selected}),
        )
    except (TypeError, ValueError) as exc:
        return _error(CompilationStatus.INVALID_DAG, "PLAN_CONSTRUCTION_FAILED", str(exc), "Correct intent values without changing the scientific method.", alias_to_step=alias_to_step)

    try:
        validate_plan(
            plan, registry, dataset=context.dataset,
            feature_columns=list(context.feature_columns),
            timestamp_column=context.timestamp_column,
            max_steps=context.max_steps,
            context_resource_types=context.context_resource_types,
        )
    except (PlanValidationError, ValueError, TypeError) as exc:
        return CompilationResult(
            CompilationStatus.VALIDATION_FAILED, alias_to_step=alias_to_step,
            resolved_sources=resolved_sources,
            dependencies={alias_to_step[k]: sorted(alias_to_step[x] for x in v) for k, v in dependencies.items()},
            output_steps=list(output_steps), compatibility_diagnostics=compatibility,
            runtime_obligations=obligations,
            errors=[CompilationDiagnostic("PLAN_VALIDATION_FAILED", "error", str(exc),
                                          "Revise the intent or context; the compiler did not alter parameters.")],
        )
    return CompilationResult(
        CompilationStatus.COMPILABLE, plan, alias_to_step, resolved_sources,
        {alias_to_step[k]: sorted(alias_to_step[x] for x in v) for k, v in dependencies.items()},
        list(output_steps), compatibility, obligations,
        intent_metadata=_intent_metadata(intent),
    )


def _resolve_selected_source(
    consumer_op: IntentOperation, input_name: str, source: IntentSource,
    registry: OperationRegistry, context: CompilerContext,
    selected: Mapping[str, IntentOperation], compatibility: list[dict[str, Any]],
    obligations: list[dict[str, Any]], ambiguities: list[CompilationDiagnostic],
    missing: list[CompilationDiagnostic],
) -> tuple[Any | None, str | None]:
    consumer = registry.get(consumer_op.operation_id)
    expected = consumer.contract_for_input(input_name)
    if source.source_kind == "operation_output":
        alias = source.operation_alias
        producer_op = selected.get(alias or "")
        if producer_op is None:
            missing.append(CompilationDiagnostic(
                "SOURCE_NOT_SELECTED", "error", "selected producer is not selected for execution",
                "Select the producer operation or choose an available trusted context source.",
                consumer_op.alias, consumer_op.operation_id, input_name, (str(alias),),
            ))
            return None, None
        producer = registry.get(producer_op.operation_id)
        keys = _known_output_keys(producer_op, producer, context)
        if source.output_key:
            if source.output_key not in keys:
                missing.append(CompilationDiagnostic(
                    "UNKNOWN_OR_UNVERIFIED_OUTPUT", "error", f"output {source.output_key!r} is not statically declared or verified",
                    "Select a declared output; dynamic output keys require trusted verification.",
                    consumer_op.alias, consumer_op.operation_id, input_name,
                    (f"{alias}.{source.output_key}",),
                ))
                return None, None
            candidate_keys = [source.output_key]
        else:
            confirmed_keys: list[str] = []
            potential_keys: list[str] = []
            for key in keys:
                result = _evaluate_edge(producer_op, key, consumer_op, input_name,
                                        registry, context)
                if result.status is CompatibilityStatus.CONFIRMED:
                    confirmed_keys.append(key)
                elif result.status is CompatibilityStatus.POTENTIAL:
                    potential_keys.append(key)
            if len(confirmed_keys) == 1:
                candidate_keys = confirmed_keys
            elif len(confirmed_keys) > 1:
                ambiguities.append(CompilationDiagnostic(
                    "AMBIGUOUS_SOURCE_PORT", "warning",
                    "selected producer has multiple statically compatible output ports",
                    "Specify output_key or clarify the scientific source.", consumer_op.alias,
                    consumer_op.operation_id, input_name,
                    tuple(f"{alias}.{key}" for key in confirmed_keys),
                ))
                return None, None
            elif potential_keys:
                missing.append(CompilationDiagnostic(
                    "INSUFFICIENT_OUTPUT_PORT_EVIDENCE", "error",
                    "no output port is proven suitable without runtime evidence",
                    "Name an explicit output_key or provide trusted evidence that uniquely identifies the port.",
                    consumer_op.alias, consumer_op.operation_id, input_name,
                    tuple(f"{alias}.{key}" for key in potential_keys),
                ))
                return None, None
            else:
                missing.append(CompilationDiagnostic(
                    "NO_COMPATIBLE_OUTPUT_PORT", "error",
                    "the selected producer has no compatible declared output for this input",
                    "Select a producer with a compatible registered output or add a needed transformation.",
                    consumer_op.alias, consumer_op.operation_id, input_name,
                ))
                return None, None
        key = candidate_keys[0]
        result = _evaluate_edge(producer_op, key, consumer_op, input_name,
                                registry, context)
        item = _compatibility_record(producer_op, key, consumer_op, input_name, result)
        compatibility.append(item)
        if result.status is CompatibilityStatus.INCOMPATIBLE:
            missing.append(CompilationDiagnostic(
                "INCOMPATIBLE_SOURCE", "error", "; ".join(result.incompatibilities),
                "Choose a scientifically valid source or add the required registered transformation.",
                consumer_op.alias, consumer_op.operation_id, input_name,
                (f"{alias}.{key}",),
            ))
            return None, None
        if result.status is CompatibilityStatus.POTENTIAL:
            obligations.append(_runtime_obligation(
                producer_op, key, consumer_op, input_name, result,
                registry.get(consumer_op.operation_id).contract_for_input(input_name).require_runtime_confirmation,
            ))
        return {"$ref": f"{_step_id(alias)}.{key}"}, alias

    if source.source_kind == "dataset":
        binding = _context_binding("research_dataset", expected, context, consumer_op, input_name,
                                   missing, obligations)
        return binding, None
    if source.source_kind == "context_resource":
        resource_name = source.field_name or ""
        if resource_name not in context.resource_names():
            missing.append(CompilationDiagnostic("UNKNOWN_CONTEXT_RESOURCE", "error",
                f"resource {resource_name!r} is not allowlisted", "Choose an owner-allowlisted context resource.",
                consumer_op.alias, consumer_op.operation_id, input_name))
            return None, None
        binding = _context_binding(resource_name, expected, context, consumer_op, input_name,
                                   missing, obligations)
        return binding, None
    if source.source_kind in {"dataset_feature", "dataset_target", "dataset_column"}:
        column = source.field_name or ""
        if column not in context.dataset.columns:
            missing.append(CompilationDiagnostic("UNKNOWN_DATASET_FIELD", "error",
                f"dataset column {column!r} is unavailable", "Choose a declared dataset field.",
                consumer_op.alias, consumer_op.operation_id, input_name))
            return None, None
        if source.source_kind == "dataset_feature" and column not in context.feature_columns:
            missing.append(CompilationDiagnostic("NOT_A_DECLARED_FEATURE", "error",
                f"column {column!r} is not in feature_columns", "Choose a declared feature.",
                consumer_op.alias, consumer_op.operation_id, input_name))
            return None, None
        if source.source_kind == "dataset_target" and column != context.target_column:
            missing.append(CompilationDiagnostic("NOT_THE_DECLARED_TARGET", "error",
                f"column {column!r} is not the declared target", "Choose the declared target or update trusted context.",
                consumer_op.alias, consumer_op.operation_id, input_name))
            return None, None
        if expected.structural_type not in {None, "scalar"}:
            missing.append(CompilationDiagnostic("MISSING_PREREQUISITE", "error",
                f"dataset column name cannot satisfy a {expected.structural_type} input",
                "Add a registered transformation that produces the required value type.",
                consumer_op.alias, consumer_op.operation_id, input_name, (column,)))
            return None, None
        return column, None
    return None, None


def _context_binding(resource: str, expected: PortContract, context: CompilerContext,
                     operation: IntentOperation, input_name: str,
                     missing: list[CompilationDiagnostic],
                     obligations: list[dict[str, Any]]) -> Any | None:
    actual_type = context.context_resource_types.get(resource)
    if actual_type is None:
        missing.append(CompilationDiagnostic("UNKNOWN_CONTEXT_RESOURCE", "error",
            f"resource {resource!r} has no trusted structural type", "Declare its actual resource type.",
            operation.alias, operation.operation_id, input_name))
        return None
    if expected.structural_type and expected.structural_type != actual_type:
        missing.append(CompilationDiagnostic("SOURCE_TYPE_MISMATCH", "error",
            f"resource type {actual_type!r} does not satisfy {expected.structural_type!r}",
            "Select a matching resource; no conversion is inserted.", operation.alias,
            operation.operation_id, input_name, (resource,)))
        return None
    frame = context.dataset if resource == "research_dataset" else context.context_resources.get(resource)
    schema = expected.dataframe_schema
    if schema is not None:
        if not isinstance(frame, pd.DataFrame):
            missing.append(CompilationDiagnostic("CONTEXT_SCHEMA_UNAVAILABLE", "error",
                "DataFrame schema contract cannot be checked for this resource",
                "Select a DataFrame resource with inspectable schema.", operation.alias,
                operation.operation_id, input_name, (resource,)))
            return None
        missing_columns = set(schema.required_columns) - set(frame.columns)
        if missing_columns:
            missing.append(CompilationDiagnostic("CONTEXT_SCHEMA_MISMATCH", "error",
                f"resource is missing required columns {sorted(missing_columns)}",
                "Select a context resource satisfying the operation's declared schema.",
                operation.alias, operation.operation_id, input_name, (resource,)))
            return None
        roles = context.resource_column_roles.get(resource, {})
        required_roles = set(schema.required_column_roles)
        absent_roles = required_roles - set(roles.values())
        if absent_roles:
            missing.append(CompilationDiagnostic("INSUFFICIENT_CONTEXT_SCHEMA_EVIDENCE", "error",
                f"resource column roles do not establish {sorted(absent_roles)}",
                "Supply trusted column-role metadata; column names alone are not semantic proof.",
                operation.alias, operation.operation_id, input_name, (resource,)))
            return None
        for column, expected_type in schema.required_column_types.items():
            if column not in frame.columns or not _dtype_matches(frame[column].dtype, expected_type):
                missing.append(CompilationDiagnostic("CONTEXT_COLUMN_TYPE_MISMATCH", "error",
                    f"column {column!r} does not satisfy declared type {expected_type!r}",
                    "Choose a context resource with the required column type.", operation.alias,
                    operation.operation_id, input_name, (resource, column)))
                return None
    lineage = expected.lineage
    if lineage.requires_split_provenance or lineage.partition_role:
        missing.append(CompilationDiagnostic("INSUFFICIENT_CONTEXT_LINEAGE", "error",
            "a raw context resource cannot establish required split provenance/partition role",
            "Select a verified chronological split output; the compiler will not label the raw dataset as a partition.",
            operation.alias, operation.operation_id, input_name, (resource,)))
        return None
    obligations.append({
        "kind": "TRUSTED_CONTEXT_BINDING_PREFLIGHT",
        "resource": resource, "operation_alias": operation.alias,
        "input_name": input_name,
        "enforced_by": "PlanValidator resource allowlist/type checks and registered handler input validation",
        "note": "context resource is owner-supplied; no general source-lineage compatibility is claimed",
    })
    return {"$context": resource}


def _dtype_matches(dtype: Any, expected: str) -> bool:
    if expected in {"numeric", "number"}:
        return pd.api.types.is_numeric_dtype(dtype)
    if expected in {"datetime", "date", "timestamp"}:
        return pd.api.types.is_datetime64_any_dtype(dtype)
    if expected in {"string", "text"}:
        return pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype)
    return str(dtype) == expected


def _infer_source(
    consumer_op: IntentOperation, input_name: str, registry: OperationRegistry,
    context: CompilerContext, selected: Mapping[str, IntentOperation],
    compatibility: list[dict[str, Any]], obligations: list[dict[str, Any]],
    ambiguities: list[CompilationDiagnostic], missing: list[CompilationDiagnostic],
) -> tuple[Any | None, str | None]:
    consumer = registry.get(consumer_op.operation_id)
    consumer_contract = consumer.contract_for_input(input_name)
    candidates: list[tuple[str, str | None, str | None, CompatibilityStatus, Any, Any]] = []
    for producer_op in selected.values():
        if producer_op.alias == consumer_op.alias:
            continue
        producer = registry.get(producer_op.operation_id)
        for key in _known_output_keys(producer_op, producer, context):
            result = _evaluate_edge(producer_op, key, consumer_op, input_name,
                                    registry, context)
            if result.status is not CompatibilityStatus.INCOMPATIBLE:
                candidates.append((f"{producer_op.alias}.{key}", producer_op.alias, key,
                                   result.status, {"$ref": f"{_step_id(producer_op.alias)}.{key}"}, result))
    for name in context.resource_names():
        typ = context.context_resource_types.get(name)
        role = context.resource_roles.get(name)
        if not typ:
            continue
        result = _compare_contracts(PortContract(typ, role), consumer_contract)
        if result.status is not CompatibilityStatus.INCOMPATIBLE:
            candidates.append((f"$context:{name}", None, None, result.status,
                               {"$context": name}, result))
    # Dataset columns are candidates only as names, never as Series/DataFrame values.
    if consumer_contract.structural_type in {None, "scalar"} and consumer_contract.semantic_role:
        for column, role in sorted(context.column_roles.items()):
            if column in context.dataset.columns:
                result = _compare_contracts(PortContract("scalar", role), consumer_contract)
                if result.status is not CompatibilityStatus.INCOMPATIBLE:
                    candidates.append((f"dataset-column:{column}", None, None, result.status,
                                       column, result))
    confirmed = [item for item in candidates if item[3] is CompatibilityStatus.CONFIRMED]
    if len(confirmed) == 1:
        chosen = confirmed[0]
        compatibility.append(_candidate_record(consumer_op, input_name, chosen))
        return chosen[4], chosen[1]
    if len(confirmed) > 1:
        ambiguities.append(CompilationDiagnostic("AMBIGUOUS_SOURCE", "warning",
            "multiple sources satisfy the declared static contracts", "Select a source explicitly.",
            consumer_op.alias, consumer_op.operation_id, input_name,
            tuple(sorted(item[0] for item in confirmed))))
        return None, None
    potentials = [item for item in candidates if item[3] is CompatibilityStatus.POTENTIAL]
    if len(potentials) > 1:
        ambiguities.append(CompilationDiagnostic("AMBIGUOUS_POTENTIAL_SOURCES", "warning",
            "multiple candidates may fit, but mandatory evidence is missing",
            "Resolve the source explicitly and preserve runtime verification obligations.",
            consumer_op.alias, consumer_op.operation_id, input_name,
            tuple(sorted(item[0] for item in potentials))))
    elif len(potentials) == 1:
        missing.append(CompilationDiagnostic("INSUFFICIENT_SOURCE_EVIDENCE", "error",
            "only a potentially compatible source exists; inference cannot safely select it",
            "Supply trusted contract/lineage evidence or explicitly select the source.",
            consumer_op.alias, consumer_op.operation_id, input_name,
            (potentials[0][0],)))
    else:
        dynamic = [f"{item.alias}.*" for item in selected.values()
                   if registry.get(item.operation_id).allow_dynamic_output_keys
                   and not context.verified_dynamic_output_keys.get(item.alias)]
        if dynamic:
            missing.append(CompilationDiagnostic("DYNAMIC_OUTPUT_UNVERIFIED", "error",
                "dynamic producer output keys are unknown and cannot be treated as available ports",
                "Provide trusted output-key metadata or register a static output contract.",
                consumer_op.alias, consumer_op.operation_id, input_name, tuple(sorted(dynamic))))
        else:
            missing.append(CompilationDiagnostic("NO_SOURCE_CANDIDATE", "error",
                "no registered output or allowlisted resource is compatible with this input",
                "Add a compatible registered producer or choose an explicit valid source.",
                consumer_op.alias, consumer_op.operation_id, input_name))
    return None, None


def _compare_contracts(producer: PortContract, consumer: PortContract):
    from quant_agent.research.operation_contracts import evaluate_compatibility
    return evaluate_compatibility(producer, consumer)


def _evaluate_edge(producer_op: IntentOperation, output_key: str,
                   consumer_op: IntentOperation, input_name: str,
                   registry: OperationRegistry, context: CompilerContext):
    producer = registry.get(producer_op.operation_id)
    consumer = registry.get(consumer_op.operation_id)
    evidence_key = f"{producer_op.alias}.{output_key}->{consumer_op.alias}.{input_name}"
    runtime = context.verified_runtime_connections.get(evidence_key)
    return evaluate_compatibility(
        producer.contract_for_output(output_key),
        consumer.contract_for_input(input_name),
        runtime,
        require_trusted=True,
    )


def _known_output_keys(operation: IntentOperation, definition: Any,
                       context: CompilerContext) -> tuple[str, ...]:
    statically_guaranteed = definition.compiler_output_keys()
    if definition.allow_dynamic_output_keys:
        # Only guaranteed outputs and trusted per-run declarations may be wired.
        verified = set(statically_guaranteed) | set(context.verified_dynamic_output_keys.get(operation.alias, ()))
        return tuple(sorted(verified))
    return tuple(sorted(statically_guaranteed))


def _compatibility_record(producer: IntentOperation, output_key: str,
                          consumer: IntentOperation, input_name: str, result: Any) -> dict[str, Any]:
    return {
        "producer_alias": producer.alias, "producer_operation": producer.operation_id,
        "output_key": output_key, "consumer_alias": consumer.alias,
        "consumer_operation": consumer.operation_id, "input_name": input_name,
        "status": result.status.value, "matched_constraints": list(result.matched_constraints),
        "missing_evidence": list(result.missing_evidence),
        "incompatibilities": list(result.incompatibilities),
    }


def _candidate_record(consumer: IntentOperation, input_name: str, candidate: tuple[Any, ...]) -> dict[str, Any]:
    return {"candidate": candidate[0], "consumer_alias": consumer.alias,
            "input_name": input_name, "status": candidate[3].value,
            "missing_evidence": list(candidate[5].missing_evidence)}


def _runtime_obligation(producer: IntentOperation, output_key: str,
                        consumer: IntentOperation, input_name: str, result: Any,
                        require_confirmation: bool = False) -> dict[str, Any]:
    return {
        "kind": "TRUSTED_RUNTIME_EDGE_COMPATIBILITY",
        "producer_alias": producer.alias, "output_key": output_key,
        "consumer_alias": consumer.alias, "input_name": input_name,
        "missing_evidence": list(result.missing_evidence),
        "enforced_by": "ExperimentExecutor._validate_runtime_edges before consumer invocation",
        "require_confirmation": require_confirmation,
        "failure_behavior": (
            "execution rejects INCOMPATIBLE or POTENTIAL until all required evidence is confirmed"
            if require_confirmation else
            "INCOMPATIBLE rejects execution; unavailable evidence remains POTENTIAL"
        ),
    }


def _source_label(source: IntentSource, producer_alias: str | None) -> str:
    if producer_alias:
        return f"operation:{producer_alias}" + (f".{source.output_key}" if source.output_key else "")
    if source.source_kind == "dataset":
        return "context:research_dataset"
    if source.source_kind == "context_resource":
        return f"context:{source.field_name}"
    return f"dataset-column:{source.field_name}"


def _resolve_outputs(intent: ResearchPlanIntent, selected: Mapping[str, IntentOperation],
                     alias_to_step: Mapping[str, str], dependencies: Mapping[str, set[str]],
                     registry: OperationRegistry, context: CompilerContext) -> tuple[list[str], list[CompilationDiagnostic]]:
    if not intent.requested_outputs:
        parents = {parent for values in dependencies.values() for parent in values}
        # A node is a sink when no other node depends on it.
        sinks = sorted(alias for alias in selected if alias not in parents)
        return [alias_to_step[alias] for alias in sinks], []
    outputs: set[str] = set()
    errors: list[CompilationDiagnostic] = []
    for requested in intent.requested_outputs:
        alias = requested.operation_alias
        if alias is None:
            if len(selected) == 1:
                alias = next(iter(selected))
            else:
                errors.append(CompilationDiagnostic("AMBIGUOUS_REQUESTED_OUTPUT", "error",
                    "requested output does not identify an operation alias", "Select the output's scientific producer."))
                continue
        if alias not in selected:
            errors.append(CompilationDiagnostic("OUTPUT_FROM_UNSELECTED_OPERATION", "error",
                "requested result belongs to an operation not selected for execution",
                "Select that operation or revise the requested output.", alias,
                next((item.operation_id for item in intent.operations if item.alias == alias), None)))
            continue
        definition = registry.get(selected[alias].operation_id)
        keys = definition.output_keys
        if requested.output_key:
            if requested.output_key not in keys and requested.output_key not in context.verified_dynamic_output_keys.get(alias, ()):
                code = "DYNAMIC_OUTPUT_UNVERIFIED" if definition.allow_dynamic_output_keys else "UNKNOWN_OUTPUT"
                errors.append(CompilationDiagnostic(code, "error",
                    f"output {requested.output_key!r} is not declared or verified", "Choose a declared, verified output.",
                    alias, selected[alias].operation_id, requested.output_key))
                continue
        elif len(keys) != 1:
            errors.append(CompilationDiagnostic("AMBIGUOUS_REQUESTED_OUTPUT", "error",
                "operation exposes multiple outputs and no output port was selected",
                "Select an output key; output_steps will still return the complete step mapping.",
                alias, selected[alias].operation_id, candidate_sources=tuple(sorted(keys))))
            continue
        outputs.add(alias_to_step[alias])
    return sorted(outputs), errors


def _dependency_cycle(operations: Mapping[str, IntentOperation]) -> list[str] | None:
    graph: dict[str, set[str]] = defaultdict(set)
    for item in operations.values():
        for source in item.sources.values():
            if source.mode == "selected" and source.source_kind == "operation_output" and source.operation_alias:
                graph[item.alias].add(source.operation_alias)
    return find_intent_dependency_cycle(list(operations), graph)


def _topological_aliases(selected: list[IntentOperation], dependencies: Mapping[str, set[str]]) -> tuple[list[str], list[str] | None]:
    original = {item.alias: index for index, item in enumerate(selected)}
    indegree = {item.alias: len(dependencies[item.alias]) for item in selected}
    children: dict[str, set[str]] = defaultdict(set)
    for alias, deps in dependencies.items():
        for dep in deps:
            children[dep].add(alias)
    ready = sorted((alias for alias, count in indegree.items() if count == 0),
                   key=lambda alias: (original[alias], alias))
    order: list[str] = []
    while ready:
        alias = ready.pop(0)
        order.append(alias)
        for child in sorted(children.get(alias, ())):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
                ready.sort(key=lambda item: (original[item], item))
    if len(order) == len(selected):
        return order, None
    cycle = find_intent_dependency_cycle(list(dependencies), dict(dependencies)) or []
    return [], cycle


def _step_id(alias: str) -> str:
    digest = hashlib.sha256(alias.encode("utf-8")).hexdigest()[:8]
    safe = "".join(char if char.isalnum() or char in "_-" else "_" for char in alias)
    return f"step_{safe[:48]}_{digest}"


def _plan_name(question: str) -> str:
    name = "Research: " + question
    return name[:160]


def _intent_fingerprint(intent: ResearchPlanIntent, context: CompilerContext) -> str:
    payload = {
        "intent": intent.model_dump(mode="json"),
        "dataset_id": context.dataset_id,
        "dataset_columns": list(map(str, context.dataset.columns)),
        "feature_columns": list(context.feature_columns),
        "target_column": context.target_column,
        "timestamp_column": context.timestamp_column,
        "entity_column": context.entity_column,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _intent_metadata(intent: ResearchPlanIntent) -> dict[str, Any]:
    """Keep scientific annotations visible when the executable plan has no such fields."""
    return {
        "hypotheses": list(intent.hypotheses),
        "prior_evidence_ids": list(intent.prior_evidence_ids),
        "relationships": [item.model_dump(mode="json") for item in intent.relationships],
        "alternatives": [item.model_dump(mode="json") for item in intent.alternatives],
        "requested_outputs": [item.model_dump(mode="json") for item in intent.requested_outputs],
        "rationale": intent.rationale,
    }


def _parameter_feature_names(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        if value.get("kind") == "feature" and isinstance(value.get("feature"), str):
            found.add(value["feature"])
        for child in value.values():
            found.update(_parameter_feature_names(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_parameter_feature_names(child))
    return found


def _error(status: CompilationStatus, code: str, reason: str, next_action: str,
           alias_to_step: dict[str, str] | None = None) -> CompilationResult:
    return CompilationResult(status, alias_to_step=alias_to_step or {}, errors=[
        CompilationDiagnostic(code, "error", reason, next_action)
    ])


def registry_compiler_readiness(registry: OperationRegistry) -> list[dict[str, Any]]:
    """Classify every registered contract using conservative metadata checks."""
    report: list[dict[str, Any]] = []
    for operation_id in registry.names():
        definition = registry.get(operation_id)
        reasons: list[str] = []
        missing_inputs = [
            name for name in sorted(definition.required_inputs)
            if definition.contract_for_input(name).structural_type is None
            and name not in definition.input_models
        ]
        structured_required = [
            name for name in sorted(definition.required_inputs)
            if definition.contract_for_input(name).structural_type in {"dataframe", "series", "mapping"}
        ]
        for name in structured_required:
            if not definition.contract_for_input(name).semantic_role:
                missing_inputs.append(f"semantic role for {name}")
        structured_inputs = [
            name for name in sorted(definition.required_inputs)
            if definition.input_types.get(name) in {"dataframe", "series", "mapping"}
        ]
        if len(structured_inputs) > 1:
            declares_joint_lineage = any(
                contract.lineage.same_dataset or contract.lineage.same_row_alignment
                or contract.lineage.same_date_index or contract.lineage.same_split_as
                or contract.lineage.chronologically_before
                for name, contract in definition.input_contracts.items()
                if name in structured_inputs
            )
            if not declares_joint_lineage:
                missing_inputs.append("joint relationship/alignment for " + ", ".join(structured_inputs))
        stable_outputs = definition.compiler_output_keys()
        scientific_stable_outputs = stable_outputs - {"operation", "project1_function", "row_count", "columns"}
        missing_outputs = [name for name in sorted(scientific_stable_outputs)
                           if definition.contract_for_output(name).structural_type is None]
        missing_output_roles = [name for name in sorted(scientific_stable_outputs)
                                if definition.contract_for_output(name).structural_type in {"dataframe", "series", "mapping"}
                                and not definition.contract_for_output(name).semantic_role]
        if missing_output_roles:
            missing_outputs.extend(f"semantic role for {name}" for name in missing_output_roles)
        conditional_outputs = sorted(definition.conditional_output_keys)
        if definition.allow_dynamic_output_keys or conditional_outputs:
            category = "dynamic_or_ambiguous_outputs"
            if definition.allow_dynamic_output_keys:
                reasons.append("operation permits dynamic output keys; use trusted per-run key evidence")
            if conditional_outputs:
                reasons.append("conditional outputs are not compiler-guaranteed: " + ", ".join(conditional_outputs))
            if missing_inputs:
                reasons.append(f"required inputs lack structural/parameter-role metadata: {missing_inputs}")
            if missing_outputs:
                reasons.append(f"outputs lack structural types: {missing_outputs}")
        else:
            if missing_inputs or missing_outputs:
                category = "requires_contract_enrichment"
                if missing_inputs:
                    reasons.append(f"required inputs lack structural/parameter-role metadata: {missing_inputs}")
                if missing_outputs:
                    reasons.append(f"outputs lack structural types: {sorted(missing_outputs)}")
            else:
                constrained = any(
                    contract.lineage != type(contract.lineage)()
                    or contract.temporal != type(contract.temporal)()
                    or contract.dataframe_schema is not None
                    for contract in [*definition.input_contracts.values(), *definition.output_contracts.values()]
                )
                if constrained:
                    category = "runtime_verification_obligations"
                    reasons.append("declared lineage/schema/temporal constraints require runtime verification")
                else:
                    category = "sufficient_declared_metadata"
                    if any(not definition.contract_for_input(name).semantic_role
                           for name in definition.required_inputs if name in definition.input_types):
                        reasons.append("some typed ports have no semantic role; only structural compatibility is statically expressible")
        if not reasons:
            reasons.append("declared static input/output metadata is sufficient for basic deterministic wiring")
        report.append({"operation_id": operation_id, "category": category,
                       "required_inputs": sorted(definition.required_inputs),
                       "optional_inputs": sorted(definition.optional_inputs),
                       "input_types": dict(definition.input_types),
                       "output_keys": sorted(definition.output_keys),
                       "output_types": dict(definition.output_types),
                       "stable_output_keys": sorted(stable_outputs),
                       "conditional_output_keys": dict(definition.conditional_output_keys),
                       "missing_required_input_metadata": missing_inputs,
                       "missing_output_types": missing_outputs,
                       "missing_output_semantic_roles": missing_output_roles,
                       "dynamic_outputs": definition.allow_dynamic_output_keys,
                       "reasons": reasons})
    return report


__all__ = [
    "CompilationDiagnostic", "CompilationResult", "CompilationStatus", "CompilerContext",
    "compile_research_intent", "registry_compiler_readiness",
]
