"""Compact, deterministic capability discovery for compiler-oriented planning.

This module only projects registered declarations. Its lexical score is a retrieval
hint, never a compatibility judgment or permission to substitute an operation.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from quant_agent.research.intent_compiler import CompilerContext, registry_compiler_readiness
from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.research.operation_contracts import (
    CompatibilityStatus, DataFrameSchemaContract, PortContract, evaluate_compatibility,
)

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by for from has have in into is it of on or the to with what whether which how investigate evaluate test calculate assess run build construct".split())

class CapabilityCatalogError(RuntimeError):
    """The registered Project 1 operations could not be described reliably."""


@dataclass(frozen=True)
class CapabilityDiscoveryResult:
    operations: tuple[dict[str, Any], ...]
    surfaced_operations: tuple[dict[str, Any], ...]
    all_operation_ids: tuple[str, ...]
    omitted_operation_ids: tuple[str, ...]
    objective: str | None
    ranking_method: str
    full_metadata_bytes: int
    surfaced_payload_bytes: int

    def model_dump(self) -> dict[str, Any]:
        return {
            "operations": list(self.operations),
            "surfaced_operations": list(self.surfaced_operations),
            "all_operation_ids": list(self.all_operation_ids),
            "omitted_operation_ids": list(self.omitted_operation_ids),
            "objective": self.objective,
            "ranking_method": self.ranking_method,
            "full_metadata_bytes": self.full_metadata_bytes,
            "surfaced_payload_bytes": self.surfaced_payload_bytes,
        }


def discover_research_capabilities(
    registry: OperationRegistry,
    objective: str | None = None,
    available_context: CompilerContext | None = None,
    limit: int | None = None,
) -> CapabilityDiscoveryResult:
    """Return every registered operation and an optional ranked compact projection.

    ``limit`` controls only ``surfaced_operations``. The complete catalog remains
    available in ``operations`` and IDs omitted from the surface are explicit.
    """
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        raise ValueError("limit must be a positive integer or None")
    if objective is not None and not isinstance(objective, str):
        raise TypeError("objective must be a string or None")

    readiness = {item["operation_id"]: item for item in registry_compiler_readiness(registry)}
    project1: dict[str, dict[str, Any]] = {}
    project1_ids = {name for name in registry.names() if name.startswith("p1.")}
    try:
        from quant_agent.adapters.project1_operations import project1_operation_catalog
    except ImportError as exc:
        if project1_ids:
            raise CapabilityCatalogError(
                "Project 1 operations are registered but their catalog adapter is unavailable"
            ) from exc
        project1 = {}
    else:
        try:
            catalog_items = project1_operation_catalog()
            project1 = {item["name"]: item for item in catalog_items}
            if len(project1) != len(catalog_items):
                raise ValueError("catalog contains duplicate operation names")
            missing = project1_ids - set(project1)
            if missing:
                raise ValueError(f"catalog is missing registered operations: {sorted(missing)}")
        except Exception as exc:
            raise CapabilityCatalogError(f"failed to build Project 1 operation catalog: {exc}") from exc

    descriptors: list[dict[str, Any]] = []
    for operation_id in registry.names():
        definition = registry.get(operation_id)
        audit = readiness[operation_id]
        catalog = project1.get(operation_id, {})
        input_contracts = definition.input_contracts
        output_contracts = definition.output_contracts
        inputs = []
        for name in sorted(definition.required_inputs | definition.optional_inputs):
            contract = definition.contract_for_input(name)
            schema = contract.dataframe_schema
            inputs.append({
                "name": name,
                "required": name in definition.required_inputs,
                "type": contract.structural_type,
                "role": contract.semantic_role,
                "accepted_roles": list(contract.accepted_semantic_roles),
                "parameter_schema": (definition.input_models[name].model_json_schema()
                                     if name in definition.input_models else None),
                "required_columns": list(schema.required_columns) if schema else [],
                "required_column_roles": list(schema.required_column_roles) if schema else [],
                "required_column_types": dict(schema.required_column_types) if schema else {},
                "lineage": _lineage(contract.lineage),
                "temporal": _temporal(contract.temporal),
                "description": _input_description(name, catalog),
            })

        outputs = []
        for name in sorted(definition.compiler_output_keys()):
            contract = definition.contract_for_output(name)
            outputs.append({
                "name": name,
                "type": contract.structural_type,
                "role": contract.semantic_role,
                "scientific": name not in definition.wrapper_output_keys,
                "classification": "wrapper_metadata" if name in definition.wrapper_output_keys else "scientific",
                "schema": _schema(contract),
                "lineage": _lineage(contract.lineage),
                "temporal": _temporal(contract.temporal),
                "condition": None,
            })
        conditional = [
            {"name": name, "condition": condition}
            for name, condition in sorted(definition.conditional_output_keys.items())
        ]
        if definition.allow_dynamic_output_keys:
            conditional.append({
                "name": "<runtime-declared-key>",
                "condition": "operation permits dynamic keys; only trusted per-run keys are compiler-usable",
            })

        prerequisite_details = []
        for name in sorted(input_contracts):
            contract = input_contracts[name]
            if contract.dataframe_schema or contract.lineage != type(contract.lineage)() or contract.temporal != type(contract.temporal)():
                prerequisite_details.append({
                    "input": name, "schema": _schema(contract),
                    "lineage": _lineage(contract.lineage), "temporal": _temporal(contract.temporal),
                })
        if catalog:
            prerequisite_details.extend({"caveat": caveat} for caveat in catalog.get("caveats", []))

        score = _relevance_score(objective, operation_id, definition.description, inputs, outputs)
        required_structured = [item for item in inputs if item["required"] and item["type"] in {"dataframe", "series", "mapping"}]
        descriptors.append({
            "operation_id": operation_id,
            "purpose": definition.description,
            "inputs": inputs,
            "required_scientific_parameters": [
                item["name"] for item in inputs
                if item["required"] and item["type"] not in {"dataframe", "series", "mapping"}
            ],
            "outputs": outputs,
            "conditional_outputs": conditional,
            "dataset_requirements": prerequisite_details,
            "known_prerequisites": [item["name"] for item in required_structured],
            "contract_completeness": audit["category"],
            "missing_contract_metadata": {
                "inputs": audit["missing_required_input_metadata"],
                "outputs": audit["missing_output_types"],
            },
            "input_contract_completeness": "complete" if all(
                item["type"] is not None and (item["role"] is not None or item["type"] in {"scalar", "mapping"})
                for item in inputs if item["required"]
            ) else "partial",
            # Discovery has no selected intent/edge yet. It must not claim that a
            # source is unique or executable merely from structural type matches.
            "candidate_source_availability": "not_evaluated",
            "candidate_compatibility": "not_evaluated",
            "unique_source_resolvability": "not_evaluated",
            "source_selection": "scientific_choice_may_be_required" if required_structured else "not_applicable",
            "explicit_source_selection_required": None,
            "source_inference_supported": None,
            "runtime_verification_required": bool(definition.input_contracts and any(
                contract.require_runtime_confirmation for contract in definition.input_contracts.values()
            )),
            "advisory_lineage_or_temporal_diagnostics": any(
                contract.lineage != type(contract.lineage)() or contract.temporal != type(contract.temporal)()
                for contract in definition.input_contracts.values()
            ),
            "mandatory_runtime_confirmation_inputs": [
                name for name, contract in sorted(input_contracts.items())
                if contract.require_runtime_confirmation
            ],
            "runtime_input_validation": catalog.get("has_runtime_input_validator", False),
            "limitations": [*audit["reasons"], *catalog.get("caveats", [])],
            "callable_signature": catalog.get("callable_signature"),
            "parameter_details": catalog.get("parameters", []),
            "relevance_score": score,
        })

    # Rank is a convenience only. Name is the stable tie-breaker; no ranking
    # outcome is used by the compiler to accept or reject a connection.
    descriptors.sort(key=lambda item: (-item["relevance_score"], item["operation_id"]))
    surfaced = descriptors if limit is None else descriptors[:limit]
    all_ids = tuple(sorted(item["operation_id"] for item in descriptors))
    surfaced_ids = {item["operation_id"] for item in surfaced}
    full_bytes = len(json.dumps(descriptors, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))
    surfaced_bytes = len(json.dumps(surfaced, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))
    return CapabilityDiscoveryResult(
        operations=tuple(descriptors), surfaced_operations=tuple(surfaced),
        all_operation_ids=all_ids,
        omitted_operation_ids=tuple(item for item in all_ids if item not in surfaced_ids),
        objective=objective,
        ranking_method="deterministic lexical overlap; not compatibility proof or method substitution",
        full_metadata_bytes=full_bytes, surfaced_payload_bytes=surfaced_bytes,
    )


def _terms(text: str) -> set[str]:
    return {word for word in _WORD.findall(text.lower()) if len(word) > 2 and word not in _STOP}


def _relevance_score(objective: str | None, operation_id: str, description: str,
                     inputs: list[dict[str, Any]], outputs: list[dict[str, Any]]) -> int:
    if not objective:
        return 0
    query = _terms(objective)
    vocabulary = _terms(" ".join([operation_id.replace(".", " "), description,
        *(item["name"].replace("_", " ") for item in inputs),
        *(str(item["role"] or "") for item in inputs),
        *(item["name"].replace("_", " ") for item in outputs),
        *(str(item["role"] or "") for item in outputs)]))
    return len(query & vocabulary)


def _lineage(value: Any) -> dict[str, Any]:
    result = {name: getattr(value, name) for name in value.__dataclass_fields__
              if getattr(value, name) not in (None, False, (), "")}
    return result


def _temporal(value: Any) -> dict[str, Any]:
    return _lineage(value)


def _schema(contract: Any) -> dict[str, Any] | None:
    schema = contract.dataframe_schema
    if schema is None:
        return None
    return {
        "required_columns": list(schema.required_columns),
        "produced_columns": list(schema.produced_columns),
        "column_roles": dict(schema.column_roles),
        "required_column_roles": list(schema.required_column_roles),
        "required_column_types": dict(schema.required_column_types),
        "dynamic_columns": schema.dynamic_columns,
    }


def _input_description(name: str, catalog: dict[str, Any]) -> str | None:
    parameter = next((item for item in catalog.get("parameters", []) if item["name"] == name), None)
    return parameter.get("description") if parameter else None


def analyze_input_sources(
    registry: OperationRegistry, consumer_id: str, input_name: str,
    context: CompilerContext | None = None,
) -> dict[str, Any]:
    """Describe registered/context candidates using the compiler compatibility evaluator.

    No selected intent exists during search, so this reports candidates and statuses;
    it never resolves a scientific choice or claims runtime confirmation.
    """
    consumer = registry.get(consumer_id)
    expected = consumer.contract_for_input(input_name)
    candidates: list[dict[str, Any]] = []
    for producer_id in registry.names():
        producer = registry.get(producer_id)
        for output_name in sorted(producer.compiler_output_keys() - producer.wrapper_output_keys):
            compatibility = registry.evaluate_connection(
                producer_id, output_name, consumer_id, input_name
            )
            candidates.append({
                "source": f"{producer_id}.{output_name}",
                "status": compatibility.status.value,
                "missing_evidence": list(compatibility.missing_evidence),
                "incompatibilities": list(compatibility.incompatibilities),
                "mandatory_runtime_confirmation": expected.require_runtime_confirmation,
            })
    context_candidates: list[dict[str, Any]] = []
    if context:
        resources = {"research_dataset": "dataframe", **dict(context.context_resource_types)}
        roles = dict(context.resource_roles)
        for name, structural_type in resources.items():
            actual_roles = context.resource_column_roles.get(name, {})
            # A resource-level semantic role is separate from column roles.
            actual_role = roles.get(name)
            actual = PortContract(
                structural_type=structural_type,
                semantic_role=actual_role,
                dataframe_schema=(
                    DataFrameSchemaContract(
                        produced_columns=tuple(
                            context.dataset.columns if name == "research_dataset" else
                            getattr(context.context_resources.get(name), "columns", ())
                        ),
                        column_roles=actual_roles,
                        dynamic_columns=False,
                    ) if structural_type == "dataframe" else None
                ),
            )
            compatible = evaluate_compatibility(actual, expected)
            context_candidates.append({
                "source": name, "status": compatible.status.value,
                "missing_evidence": list(compatible.missing_evidence),
                "incompatibilities": list(compatible.incompatibilities),
            })
    incompatible_candidates = [item for item in candidates + context_candidates
                               if item["status"] == "INCOMPATIBLE"]
    candidates = [item for item in candidates if item["status"] != "INCOMPATIBLE"]
    context_candidates = [item for item in context_candidates if item["status"] != "INCOMPATIBLE"]
    all_candidates = candidates + context_candidates
    confirmed = [item for item in all_candidates if item["status"] == "CONFIRMED"]
    potential = [item for item in all_candidates if item["status"] == "POTENTIAL"]
    if not candidates and not context_candidates:
        availability = "incompatible_candidates_only" if incompatible_candidates else "none_found"
    elif confirmed:
        availability = "compatible_candidates_found"
    elif potential:
        availability = "potential_candidates_only"
    else:
        availability = "incompatible_candidates_only"
    unique = "true" if len(confirmed) == 1 and not potential else (
        "ambiguous" if len(confirmed) > 1 else "unknown")
    return {
        "candidate_availability": availability,
        "candidate_count": len(all_candidates),
        "candidates": candidates[:12],
        "context_candidates": context_candidates[:8],
        "incompatible_candidate_count": len(incompatible_candidates),
        "incompatible_candidates": incompatible_candidates[:8],
        "unique_source_resolvability": unique,
        "explicit_selection": (
            "scientifically_required" if len(confirmed) > 1 else
            "not_required_by_candidate_count" if unique == "true" else
            "availability_or_compatibility_unknown"
        ),
        "runtime_confirmation_required": expected.require_runtime_confirmation,
    }


def search_capabilities(
    registry: OperationRegistry, query: str, *, limit: int = 6,
) -> dict[str, Any]:
    """Return compact, lexically relevant summaries; all operations remain searchable.

    Weak/zero-overlap results are omitted rather than presented as relevant. The
    caller can broaden the query or inspect the full registry through another
    search; this surface never restricts the compiler's available operations.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
        raise ValueError("limit must be an integer from 1 through 20")
    ranked = discover_research_capabilities(registry, query, limit=limit)
    matches = [item for item in ranked.surfaced_operations if item["relevance_score"] > 0]
    summaries = []
    for item in matches:
        definition = registry.get(item["operation_id"])
        summaries.append({
            "id": item["operation_id"],
            "purpose": definition.description[:90],
            "required_inputs": [
                {
                    "name": name,
                    "kind": (
                        "parameter" if name in definition.input_models
                        or definition.contract_for_input(name).structural_type not in {"dataframe", "series", "mapping"}
                        else "source"
                    ),
                    "type": definition.contract_for_input(name).structural_type,
                    **({"role": definition.contract_for_input(name).semantic_role}
                       if definition.contract_for_input(name).semantic_role else {}),
                }
                for name in sorted(definition.required_inputs)
            ],
            "key_parameters": sorted(
                name for name in definition.optional_inputs
                if name not in {"panel", "dataset", "signal", "left", "right", "weights"}
            )[:3],
            "scientific_outputs": {
                key: {
                    "type": definition.contract_for_output(key).structural_type,
                    **({"role": definition.contract_for_output(key).semantic_role}
                       if definition.contract_for_output(key).semantic_role else {}),
                }
                for key in sorted(definition.compiler_output_keys() - definition.wrapper_output_keys)[:3]
            },
            "inspect_details_when_uncertain": True,
        })
    payload = {
        "operations": summaries,
        "total_registry_operations": len(registry.names()),
        "relevant_operation_count": len(matches),
        "more_available": len(ranked.omitted_operation_ids) > 0 or len(matches) < len(registry.names()),
        "omitted_count": max(0, len(registry.names()) - len(matches)),
        "no_relevant_match": not summaries,
        "ranking_note": "retrieval hint only; inspect contracts and validate source compatibility",
    }
    payload["response_bytes"] = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    return payload


def get_operation_details(registry: OperationRegistry, operation_ids: list[str],
                          context: CompilerContext | None = None) -> dict[str, Any]:
    """Inspect a bounded list of registered operation contracts on demand."""
    if not isinstance(operation_ids, list) or not 1 <= len(operation_ids) <= 12:
        raise ValueError("operation_ids must contain 1 to 12 IDs")
    details = []
    for operation_id in dict.fromkeys(operation_ids):
        definition = registry.get(operation_id)
        details.append({
            "id": operation_id,
            "purpose": definition.description,
            "required_inputs": sorted(definition.required_inputs),
            "optional_inputs": sorted(definition.optional_inputs),
            "input_contracts": {
                name: {
                    **_port_summary(definition.contract_for_input(name)),
                    "source_analysis": (
                        analyze_input_sources(registry, operation_id, name, context)
                        if definition.contract_for_input(name).structural_type in {"dataframe", "series", "mapping"}
                        else {"candidate_availability": "not_applicable_to_scalar_parameter"}
                    ),
                }
                for name in sorted(definition.required_inputs | definition.optional_inputs)
            },
            "parameter_schemas": {
                name: model.model_json_schema() for name, model in definition.input_models.items()
            },
            "scientific_outputs": {
                name: _port_summary(definition.contract_for_output(name))
                for name in sorted(definition.compiler_output_keys() - definition.wrapper_output_keys)
            },
            "conditional_outputs": dict(definition.conditional_output_keys),
            "dynamic_outputs": definition.allow_dynamic_output_keys,
            "mandatory_runtime_confirmation_inputs": sorted(
                name for name, contract in definition.input_contracts.items()
                if contract.require_runtime_confirmation
            ),
            "limitations": ["static contract metadata does not prove runtime compatibility"],
        })
    return {"operations": details}


def _port_summary(contract: Any) -> dict[str, Any]:
    schema = contract.dataframe_schema
    return {
        "type": contract.structural_type,
        "role": contract.semantic_role,
        "accepted_roles": list(contract.accepted_semantic_roles),
        "required_columns": list(schema.required_columns) if schema else [],
        "required_column_roles": list(schema.required_column_roles) if schema else [],
        "lineage": _lineage(contract.lineage),
        "temporal": _temporal(contract.temporal),
        "mandatory_runtime_confirmation": contract.require_runtime_confirmation,
    }


def inspect_dataset(context: Any, *, detail_level: str = "summary") -> dict[str, Any]:
    """Return trusted dataset schema and bounded missingness metadata, never values."""
    if detail_level not in {"summary", "columns"}:
        raise ValueError("detail_level must be 'summary' or 'columns'")
    execution = getattr(context, "execution_context", context)
    dataset = getattr(execution, "dataset", None)
    if dataset is None or not hasattr(dataset, "columns") or not hasattr(dataset, "dtypes"):
        raise TypeError("context must provide an execution or compiler dataset")
    timestamp = getattr(execution, "timestamp_column", None)
    entity = getattr(execution, "entity_column", None)
    target = getattr(execution, "target_column", None)
    features = list(getattr(execution, "feature_columns", ()))
    result: dict[str, Any] = {
        "dataset_id": getattr(execution, "dataset_id", None),
        "rows": int(len(dataset)),
        "column_count": int(len(dataset.columns)),
        "date_column": timestamp,
        "entity_column": entity,
        "target_column": target,
        "features": features,
        "date_range": None,
        "limitations": ["No data values or sample rows are returned."],
    }
    if timestamp in dataset.columns:
        parsed = __import__("pandas").to_datetime(dataset[timestamp], errors="coerce")
        valid = parsed.dropna()
        if len(valid):
            result["date_range"] = {"start": valid.min().isoformat(), "end": valid.max().isoformat()}
    if detail_level == "columns":
        result["columns"] = [
            {"name": str(name), "dtype": str(dtype), "missing": int(dataset[name].isna().sum()),
             "role": ("date" if name == timestamp else "entity" if name == entity else
                      "target" if name == target else "feature" if name in features else None)}
            for name, dtype in dataset.dtypes.items()
        ]
    return result


def registry_capability_metrics(registry: OperationRegistry) -> dict[str, Any]:
    """Orthogonal coverage counts; none is a claim of full executable readiness."""
    rows = registry_compiler_readiness(registry)
    stable_scientific = conditional = dynamic = producers = consumers = root_bindable = strict_inputs = 0
    for operation_id in registry.names():
        definition = registry.get(operation_id)
        stable_scientific += len(definition.compiler_output_keys() - definition.wrapper_output_keys)
        conditional += len(definition.conditional_output_keys)
        dynamic += int(definition.allow_dynamic_output_keys)
        producers += int(bool(definition.compiler_output_keys() - definition.wrapper_output_keys))
        consumers += int(any(
            definition.contract_for_input(name).structural_type in {"dataframe", "series", "mapping"}
            for name in definition.required_inputs
        ))
        root_bindable += int(any(
            definition.contract_for_input(name).structural_type == "dataframe"
            for name in definition.required_inputs
        ))
        strict_inputs += sum(
            contract.require_runtime_confirmation
            for contract in definition.input_contracts.values()
        )
    categories: dict[str, int] = {}
    for row in rows:
        categories[row["category"]] = categories.get(row["category"], 0) + 1
    return {
        "operation_count": len(registry.names()),
        "legacy_readiness_categories": categories,
        "stable_scientific_output_ports": stable_scientific,
        "operations_with_stable_scientific_outputs": producers,
        "conditional_output_count": conditional,
        "operations_with_dynamic_output_keys": dynamic,
        "operations_usable_as_structured_consumers": consumers,
        "required_dataframe_context_input_count": root_bindable,
        "root_context_bindability": "structural_type_only; schemas and runtime compatibility are separate",
        "mandatory_runtime_confirmation_input_count": strict_inputs,
        "unique_source_resolvability": "not_evaluated_without_selected_intent_and_runtime_context",
    }


__all__ = ["CapabilityCatalogError", "CapabilityDiscoveryResult", "discover_research_capabilities",
           "get_operation_details", "inspect_dataset", "registry_capability_metrics",
           "search_capabilities", "analyze_input_sources"]
