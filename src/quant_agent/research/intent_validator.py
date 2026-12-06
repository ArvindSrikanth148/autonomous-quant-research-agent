"""Read-only registry-aware validation for scientific research intents."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import ValidationError

from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.schemas.research_intent import ResearchPlanIntent


DiagnosticCode = Literal[
    "INVALID_SCIENTIFIC_INTENT", "UNKNOWN_OPERATION", "INVALID_PARAMETER",
    "UNRESOLVED_SOURCE", "DEPENDENCY_REQUIRING_COMPILATION",
    "INSUFFICIENT_CONTRACT_INFORMATION", "UNKNOWN_OUTPUT",
]


class IntentDiagnostic(dict[str, Any]):
    """JSON-safe diagnostic mapping with stable code/severity/message fields."""


class IntentValidationReport:
    """Immutable-by-convention result; validity excludes unresolved compiler work."""

    def __init__(self, intent: ResearchPlanIntent | None, diagnostics: list[IntentDiagnostic]):
        self.intent = intent
        self.diagnostics = tuple(diagnostics)

    @property
    def valid(self) -> bool:
        return self.intent is not None and not any(d["severity"] == "error" for d in self.diagnostics)

    @property
    def status(self) -> str:
        """Intent validity only; compilation readiness is a separate compiler result."""
        return "INTENT_VALID" if self.valid else "INVALID_INTENT"

    def model_dump(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "status": self.status,
            "intent": self.intent.model_dump(mode="json") if self.intent else None,
            "diagnostics": [dict(d) for d in self.diagnostics],
        }


def validate_research_intent(
    value: ResearchPlanIntent | Mapping[str, Any], registry: OperationRegistry
) -> IntentValidationReport:
    """Validate schema and declared registry metadata without execution or wiring."""
    diagnostics: list[IntentDiagnostic] = []
    if isinstance(value, ResearchPlanIntent):
        intent = value
    else:
        if value.get("schema_version", "1.0") != "1.0":
            diagnostics.append(_diag("INVALID_SCIENTIFIC_INTENT", "error", "unsupported schema_version"))
            return IntentValidationReport(None, diagnostics)
        try:
            intent = ResearchPlanIntent.model_validate(value)
        except ValidationError as exc:
            diagnostics.append(_diag(
                "INVALID_SCIENTIFIC_INTENT", "error", "intent does not satisfy ResearchPlanIntent schema",
                details=[
                    {"loc": list(error.get("loc", ())), "msg": error.get("msg", "invalid value"),
                     "type": error.get("type", "validation_error")}
                    for error in exc.errors(include_url=False)
                ],
            ))
            return IntentValidationReport(None, diagnostics)

    for item in intent.operations:
        try:
            definition = registry.get(item.operation_id)
        except ValueError:
            diagnostics.append(_diag(
                "UNKNOWN_OPERATION", "error", f"operation {item.operation_id!r} is not registered",
                operation_alias=item.alias, operation_id=item.operation_id,
            ))
            continue
        declared_inputs = definition.required_inputs | definition.optional_inputs
        supplied_names = set(item.parameters) | set(item.sources)
        for name in sorted(supplied_names - declared_inputs):
            diagnostics.append(_diag(
                "INVALID_PARAMETER", "error", f"{name!r} is not a declared input or parameter",
                operation_alias=item.alias, operation_id=item.operation_id, input_name=name,
            ))
        for name, parameter in item.parameters.items():
            model = definition.input_models.get(name)
            if model is not None:
                try:
                    model.model_validate(parameter)
                except (ValidationError, TypeError, ValueError) as exc:
                    diagnostics.append(_diag(
                        "INVALID_PARAMETER", "error", f"parameter {name!r} fails {model.__name__} validation: {exc}",
                        operation_alias=item.alias, operation_id=item.operation_id, input_name=name,
                    ))
        for name, source in item.sources.items():
            if source.mode == "unresolved":
                diagnostics.append(_diag(
                    "UNRESOLVED_SOURCE", "warning", source.clarification or "source requires clarification",
                    operation_alias=item.alias, input_name=name,
                ))
            elif source.mode == "infer":
                diagnostics.append(_diag(
                    "DEPENDENCY_REQUIRING_COMPILATION", "info", "source selection is delegated to a future compiler",
                    operation_alias=item.alias, input_name=name,
                ))
            elif source.source_kind == "operation_output":
                producer = next((op for op in intent.operations if op.alias == source.operation_alias), None)
                if producer is not None:
                    producer_definition = registry.get(producer.operation_id)
                    if source.output_key is not None:
                        if source.output_key not in producer_definition.output_keys and not producer_definition.allow_dynamic_output_keys:
                            diagnostics.append(_diag(
                                "UNKNOWN_OUTPUT", "error", f"output {source.output_key!r} is not declared",
                                operation_alias=source.operation_alias, output_key=source.output_key,
                            ))
                        else:
                            diagnostics.append(_diag(
                                "DEPENDENCY_REQUIRING_COMPILATION", "info",
                                "selected scientific source requires a mechanical dependency/reference",
                                operation_alias=item.alias, input_name=name,
                                source_alias=source.operation_alias, output_key=source.output_key,
                            ))
                        continue
                    if not producer_definition.output_keys and not producer_definition.allow_dynamic_output_keys:
                        diagnostics.append(_diag(
                            "INSUFFICIENT_CONTRACT_INFORMATION", "warning",
                            "producer declares no output keys; source port cannot be checked",
                            operation_alias=item.alias, input_name=name,
                        ))
                    elif producer_definition.allow_dynamic_output_keys:
                        diagnostics.append(_diag(
                            "INSUFFICIENT_CONTRACT_INFORMATION", "warning",
                            "producer output keys are dynamic; source port requires compilation/runtime validation",
                            operation_alias=item.alias, input_name=name,
                        ))
                    elif len(producer_definition.output_keys) > 1:
                        diagnostics.append(_diag(
                            "INSUFFICIENT_CONTRACT_INFORMATION", "warning",
                            "source operation has multiple outputs; intent must select a port or leave source unresolved",
                            operation_alias=item.alias, input_name=name, source_alias=source.operation_alias,
                        ))
                    else:
                        diagnostics.append(_diag(
                            "DEPENDENCY_REQUIRING_COMPILATION", "info",
                            "selected scientific source requires a mechanical dependency/reference",
                            operation_alias=item.alias, input_name=name,
                            source_alias=source.operation_alias,
                        ))
        for name in sorted(definition.required_inputs):
            requires_source = (
                name not in item.sources
                and definition.input_types.get(name) in {"dataframe", "series", "mapping"}
                and name not in definition.input_models
            )
            if name not in supplied_names or requires_source:
                diagnostics.append(_diag(
                    "UNRESOLVED_SOURCE", "warning",
                    "required input has no scientific source selection; compiler may bind context or request clarification",
                    operation_alias=item.alias, operation_id=item.operation_id, input_name=name,
                ))
    for output in intent.requested_outputs:
        if output.operation_alias is None:
            diagnostics.append(_diag(
                "DEPENDENCY_REQUIRING_COMPILATION", "info",
                "requested output has no operation assignment; compiler must determine its producer",
            ))
            continue
        operation = next((item for item in intent.operations if item.alias == output.operation_alias), None)
        if operation is None:
            continue  # schema validation normally rejects this
        definition = registry.get(operation.operation_id)
        if output.output_key:
            if output.output_key not in definition.output_keys and not definition.allow_dynamic_output_keys:
                diagnostics.append(_diag(
                    "UNKNOWN_OUTPUT", "error", f"output {output.output_key!r} is not declared",
                    operation_alias=output.operation_alias, output_key=output.output_key,
                ))
        elif not definition.output_keys:
            diagnostics.append(_diag(
                "INSUFFICIENT_CONTRACT_INFORMATION", "warning",
                "operation declares no output keys; requested result cannot be mapped from metadata",
                operation_alias=output.operation_alias,
            ))
        elif len(definition.output_keys) > 1:
            diagnostics.append(_diag(
                "INSUFFICIENT_CONTRACT_INFORMATION", "warning",
                "operation has multiple output keys; requested output port is ambiguous",
                operation_alias=output.operation_alias,
            ))
    return IntentValidationReport(intent, diagnostics)


def _diag(code: DiagnosticCode, severity: str, message: str, **extra: Any) -> IntentDiagnostic:
    return IntentDiagnostic(code=code, severity=severity, message=message, **extra)


__all__ = ["IntentDiagnostic", "IntentValidationReport", "validate_research_intent"]
