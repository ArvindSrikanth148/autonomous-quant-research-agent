"""Read-only registry, source-contract and compiler verification for research intent."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from pydantic import ValidationError
import pandas as pd

from quant_agent.research.intent_compiler import (
    CompilationResult, CompilationStatus, CompilerContext, compile_research_intent,
)
from quant_agent.research.intent_validator import validate_research_intent
from quant_agent.research.operation_contracts import CompatibilityStatus
from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.schemas.llm_research_intent import normalize_llm_intent
from quant_agent.schemas.research_intent import ResearchPlanIntent


VerificationStatus = Literal["VALID", "INVALID", "INCOMPLETE", "INSUFFICIENT_EVIDENCE"]


@dataclass(frozen=True)
class VerificationResult:
    status: VerificationStatus
    diagnostics: tuple[dict[str, Any], ...] = ()
    compilation: CompilationResult | None = None

    def model_dump(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "diagnostics": [dict(item) for item in self.diagnostics],
            "compilation": self.compilation.model_dump() if self.compilation else None,
        }


def verify_research_operations(
    proposal: Mapping[str, Any] | ResearchPlanIntent,
    registry: OperationRegistry,
    context: CompilerContext | None = None,
) -> VerificationResult:
    """Check a partial operation list or a complete canonical/compact intent, read-only.

    This function never calls operation handlers, changes a registry, or persists state.
    Compilation is preflight only and remains followed by PlanValidator/executor checks.
    """
    if isinstance(proposal, ResearchPlanIntent):
        intent = proposal
    elif isinstance(proposal, Mapping) and "operations" in proposal and "research_question" in proposal:
        try:
            intent = normalize_llm_intent(proposal)
        except Exception:
            try:
                intent = ResearchPlanIntent.model_validate(proposal)
            except ValidationError as exc:
                return VerificationResult("INVALID", tuple(_schema_diags(exc)))
    else:
        return _verify_partial(proposal, registry, context)

    validation = validate_research_intent(intent, registry)
    errors = [dict(item) for item in validation.diagnostics if item["severity"] == "error"]
    if errors:
        return VerificationResult("INVALID", tuple(errors))
    if context is None:
        return VerificationResult("INSUFFICIENT_EVIDENCE", ({
            "code": "COMPILER_CONTEXT_UNAVAILABLE", "severity": "warning",
            "field": "context", "message": "Registry declarations were checked, but dataset and runtime source compatibility were not.",
            "corrective_action": "Supply trusted CompilerContext for complete feasibility verification.",
        },))
    compilation = compile_research_intent(intent, registry, context)
    if compilation.status is CompilationStatus.COMPILABLE:
        status: VerificationStatus = (
            "INSUFFICIENT_EVIDENCE" if compilation.runtime_obligations else "VALID"
        )
        diagnostics = tuple(
            [{"code": "RUNTIME_EVIDENCE_REQUIRED", "severity": "warning", **item}
             for item in compilation.runtime_obligations]
        )
        return VerificationResult(status, diagnostics, compilation)
    mapped_status: VerificationStatus = (
        "INCOMPLETE" if compilation.status is CompilationStatus.NEEDS_CLARIFICATION
        else "INSUFFICIENT_EVIDENCE" if compilation.status is CompilationStatus.INSUFFICIENT_EVIDENCE
        else "INVALID"
    )
    return VerificationResult(mapped_status, tuple(
        [{"code": item.code, "severity": item.severity, "field": item.port,
          "operation_alias": item.operation_alias, "provided": None,
          "message": item.reason, "expected_contract": item.operation_id,
          "corrective_action": item.next_action}
         for item in [*compilation.errors, *compilation.missing_prerequisites, *compilation.ambiguities]]
    ), compilation)


def _verify_partial(
    proposal: Mapping[str, Any], registry: OperationRegistry, context: CompilerContext | None
) -> VerificationResult:
    operations = proposal.get("operations")
    if not isinstance(operations, list) or not operations:
        return VerificationResult("INCOMPLETE", ({
            "code": "OPERATIONS_REQUIRED", "severity": "warning", "field": "operations",
            "message": "Provide one or more proposed operations to verify.",
            "corrective_action": "Search registered capabilities, then provide operation aliases and exact IDs.",
        },))
    diagnostics: list[dict[str, Any]] = []
    incomplete = False
    insufficient = False
    aliases: dict[str, Mapping[str, Any]] = {
        str(item.get("alias")): item for item in operations if isinstance(item, Mapping)
        and isinstance(item.get("alias"), str)
    }
    seen_aliases: set[str] = set()
    for index, item in enumerate(operations):
        if not isinstance(item, Mapping):
            diagnostics.append(_diag("INVALID_OPERATION", "error", f"operations[{index}] must be an object", field=f"operations[{index}]"))
            continue
        alias, operation_id = item.get("alias"), item.get("operation_id")
        parameters, sources = item.get("parameters", {}), item.get("sources", {})
        if not isinstance(alias, str) or not alias:
            diagnostics.append(_diag("ALIAS_REQUIRED", "error", "Each operation requires an alias.", field=f"operations[{index}].alias"))
        elif alias in seen_aliases:
            diagnostics.append(_diag("DUPLICATE_ALIAS", "error", f"Alias {alias!r} is duplicated.", alias, "alias"))
        else:
            seen_aliases.add(alias)
        if not isinstance(operation_id, str) or operation_id not in set(registry.names()):
            diagnostics.append(_diag("UNKNOWN_OPERATION", "error", "Operation ID is not registered.", alias, "operation_id", operation_id,
                                     "Search registered capabilities and select an exact operation ID."))
            continue
        definition = registry.get(operation_id)
        if not isinstance(parameters, Mapping) or not isinstance(sources, Mapping):
            diagnostics.append(_diag("INVALID_FIELDS", "error", "parameters and sources must be objects.", alias))
            continue
        overlap = set(parameters) & set(sources)
        for name in sorted(overlap):
            diagnostics.append(_diag("SOURCE_PARAMETER_CONFLICT", "error", f"Input {name!r} is supplied as both source and parameter.", alias, name))
        allowed = definition.required_inputs | definition.optional_inputs
        for name in sorted((set(parameters) | set(sources)) - allowed):
            diagnostics.append(_diag("UNKNOWN_INPUT", "error", f"Input {name!r} is not declared.", alias, name, name,
                                     "Inspect the operation contract and use only declared input names."))
        for name, value in parameters.items():
            model = definition.input_models.get(name)
            if model is not None:
                try:
                    model.model_validate(value)
                except (ValidationError, TypeError, ValueError) as exc:
                    diagnostics.append(_diag("INVALID_PARAMETER", "error", str(exc)[:1000], alias, name, value,
                                             f"Expected the declared {model.__name__} schema."))
            expected_type = definition.input_types.get(name)
            if expected_type and not _matches_type(value, expected_type):
                diagnostics.append(_diag("WRONG_PARAMETER_TYPE", "error", f"Expected {expected_type}.", alias, name, value,
                                         f"Supply a {expected_type} value or select a source for this input."))
        supplied = set(parameters) | set(sources)
        for name in sorted(definition.required_inputs - supplied):
            incomplete = True
            diagnostics.append(_diag("MISSING_REQUIRED_INPUT", "warning", f"Required input {name!r} is not supplied.", alias, name,
                                     expected_contract=definition.contract_for_input(name).structural_type,
                                     corrective_action="Supply a declared parameter or explicit compatible source."))
        for name, source in sources.items():
            if isinstance(source, str) and source in {"dataset", "infer"}:
                continue
            if not isinstance(source, Mapping):
                diagnostics.append(_diag("INVALID_SOURCE", "error", "Source must use a declared compact source object.", alias, name, source))
                continue
            if source.get("kind") == "operation_output":
                producer_alias = source.get("operation")
                producer = aliases.get(producer_alias)
                if producer is None:
                    incomplete = True
                    diagnostics.append(_diag("UNKNOWN_SOURCE_ALIAS", "warning", f"Producer alias {producer_alias!r} is not in this proposal.", alias, name, producer_alias))
                    continue
                try:
                    producer_def = registry.get(producer.get("operation_id", ""))
                    output = source.get("output")
                    if output and output not in producer_def.compiler_output_keys():
                        diagnostics.append(_diag("UNKNOWN_OUTPUT", "error", "Output port is not a compiler-guaranteed declared output.", alias, name, output,
                                                 "Inspect the producer contract and select a stable output port."))
                        continue
                    if output:
                        compatibility = registry.evaluate_connection(
                            producer["operation_id"], output, operation_id, name,
                        )
                        if compatibility.status is CompatibilityStatus.INCOMPATIBLE:
                            diagnostics.append(_diag("INCOMPATIBLE_SOURCE", "error", "; ".join(compatibility.incompatibilities), alias, name, source))
                        elif compatibility.status is CompatibilityStatus.POTENTIAL:
                            insufficient = True
                            diagnostics.append(_diag("SOURCE_COMPATIBILITY_UNCONFIRMED", "warning", "; ".join(compatibility.missing_evidence), alias, name, source))
                except (ValueError, KeyError):
                    diagnostics.append(_diag("UNKNOWN_OUTPUT", "error", "Producer or output port is not registered.", alias, name, source))
            elif source.get("kind") in {"dataset_feature", "dataset_target", "dataset_column"} and context is not None:
                column = source.get("name")
                available = set(context.dataset.columns)
                if column not in available:
                    diagnostics.append(_diag("MISSING_DATASET_COLUMN", "error", f"Dataset column {column!r} is unavailable.", alias, name, column,
                                             "Inspect the dataset and select an available feature or target."))
                elif source.get("kind") == "dataset_feature" and column not in context.feature_columns:
                    diagnostics.append(_diag("INVALID_FEATURE_ROLE", "error", "Selected dataset column is not a declared predictor feature.", alias, name, column))
                elif source.get("kind") == "dataset_target" and column != context.target_column:
                    diagnostics.append(_diag("INVALID_TARGET_ROLE", "error", "Selected dataset column is not the declared target.", alias, name, column))
            elif source.get("kind") == "context_resource" and context is not None:
                if source.get("name") not in context.resource_names():
                    diagnostics.append(_diag("MISSING_CONTEXT_RESOURCE", "error", "Named resource is not owner-allowlisted.", alias, name, source.get("name")))
    if any(item["severity"] == "error" for item in diagnostics):
        return VerificationResult("INVALID", tuple(diagnostics))
    if insufficient:
        return VerificationResult("INSUFFICIENT_EVIDENCE", tuple(diagnostics))
    if incomplete:
        return VerificationResult("INCOMPLETE", tuple(diagnostics))
    return VerificationResult("VALID", tuple(diagnostics))


def _matches_type(value: Any, expected: str) -> bool:
    checks = {
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "mapping": lambda item: isinstance(item, Mapping),
        "array": lambda item: isinstance(item, list),
        "dataframe": lambda item: isinstance(item, pd.DataFrame),
        "series": lambda item: isinstance(item, pd.Series),
        "scalar": lambda item: not isinstance(item, (Mapping, list, tuple, pd.DataFrame, pd.Series)),
    }
    return checks.get(expected, lambda _: True)(value)


def _diag(code: str, severity: str, message: str, alias: str | None = None,
          field: str | None = None, provided: Any = None,
          corrective_action: str | None = None, **extra: Any) -> dict[str, Any]:
    return {"code": code, "severity": severity, "operation_alias": alias,
            "field": field, "provided": provided, "message": message,
            "corrective_action": corrective_action, **extra}


def _schema_diags(error: ValidationError) -> list[dict[str, Any]]:
    return [{"code": "INVALID_INTENT", "severity": "error", "field": ".".join(map(str, item["loc"])),
             "message": item["msg"], "corrective_action": "Correct the reported field to match the declared intent schema."}
            for item in error.errors(include_url=False)]


__all__ = ["VerificationResult", "verify_research_operations"]
