"""Lower compact scientific designs into the existing trusted ExperimentPlan DAG."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Mapping

import pandas as pd

from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.research.plan_validator import validate_plan
from quant_agent.research.scientific_templates import ScientificTemplateRegistry
from quant_agent.schemas.scientific_artifacts import ScientificGraphBinding, ScientificPortContract
from quant_agent.schemas.execution import ExperimentPlan, OperationStep
from quant_agent.schemas.research_design import ResearchDesign
from quant_agent.schemas.signal import ExpressionKind, SignalExpression


@dataclass(frozen=True)
class ResearchDesignCompilation:
    plan: ExperimentPlan
    selected_templates: tuple[str, ...]
    required_operations: tuple[str, ...]
    assumptions: tuple[str, ...]
    graph_order: tuple[str, ...] = ()


class ScientificGraphError(ValueError):
    """Structured design/port validation failure before executor submission."""

    def __init__(self, code: str, message: str, *, node: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.node = node


_TRANSFORMS = {
    "returns": ("p1.features.returns", {"price_column", "periods", "date_column", "group_column"}),
    "volume": ("p1.features.volume", {"volume_column", "window", "date_column", "group_column",
                                         "volume_threshold", "exclude_current_from_average"}),
    "volatility": ("p1.features.volatility", {"return_column", "windows", "annualize",
                                                "periods_per_year", "date_column", "group_column", "lag_state"}),
}


def _features(node: SignalExpression) -> set[str]:
    if isinstance(node, dict):
        node = SignalExpression.model_validate(node)
    result = {node.feature} if node.kind == ExpressionKind.FEATURE and node.feature else set()
    for child in node.children:
        result.update(_features(child))
    return result


def _step_id(prefix: str, value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_-]", "_", value)
    return f"{prefix}_{normalized}"[:64]


def compile_research_design(
    design: ResearchDesign,
    registry: OperationRegistry,
    *,
    dataset: Any,
    dataset_id: str,
    feature_columns: list[str],
    target_column: str,
    timestamp_column: str,
    entity_column: str | None,
    max_steps: int = 30,
    template_registry: ScientificTemplateRegistry | None = None,
    artifact_bindings: Mapping[str, Mapping[str, Any]] | None = None,
    dataset_fingerprint: str | None = None,
    prediction_horizon: str | None = None,
    dataset_row_domain_identity: str | None = None,
) -> ResearchDesignCompilation:
    """Resolve packet-scoped scientific nodes and lower them through template-owned expanders."""
    catalog = template_registry or ScientificTemplateRegistry()
    artifact_bindings = artifact_bindings or {}
    labels = [item.label or f"analysis_{index}" for index, item in enumerate(design.analyses)]
    if len(set(labels)) != len(labels):
        raise ScientificGraphError("AMBIGUOUS_REFERENCE", "analysis labels must be unique")
    by_label = dict(zip(labels, design.analyses, strict=True))
    templates = {label: catalog.get(item.template) for label, item in zip(labels, design.analyses, strict=True)}
    for label, template in templates.items():
        if template.expander is None:
            raise ScientificGraphError("UNSUPPORTED_TEMPLATE", f"Template {template.key!r} has no generic expansion", node=label)
        absent = set(template.operation_ids) - set(registry.names())
        if absent:
            raise ScientificGraphError("MISSING_CAPABILITY", f"Template {template.key!r} lacks trusted operations: {sorted(absent)}", node=label)

    signal_expressions = {"@signal": design.signal}
    signal_expressions.update({f"@signal:{name}": expression
                               for name, expression in design.signal_definitions.items()})
    expression_features = set().union(*(
        _features(expression) for expression in signal_expressions.values() if expression is not None
    )) if any(expression is not None for expression in signal_expressions.values()) else set()
    reserved = {target_column, timestamp_column} | ({entity_column} if entity_column else set())
    if reserved & expression_features:
        raise ScientificGraphError("INCOMPATIBLE_ROLE", f"Signal expression cannot reference outcome or identity columns: {sorted(reserved & expression_features)}")
    requested_signals = {
        analysis.inputs.get("signal", "@signal")
        for label, analysis in by_label.items() if "signal" in templates[label].input_ports
    }
    missing_signals = sorted(reference for reference in requested_signals
                             if reference.startswith("@signal") and signal_expressions.get(reference) is None)
    if missing_signals:
        raise ScientificGraphError("MISSING_ARTIFACT", f"Signal definitions are missing for {missing_signals}")

    steps: list[OperationStep] = []
    retained_output_steps: list[str] = []
    required: set[str] = set()
    assumptions: list[str] = []
    transformed_panel_contract = ScientificPortContract(
        structural_type="dataframe", semantic_role="feature_panel", accepted_semantic_roles=("dataset_panel",),
        same_dataset=True, row_alignment="dataset")
    base_panel_ref: Any = {"$context": "research_dataset"}
    for index, transform in enumerate(design.feature_transforms):
        operation_id, allowed = _TRANSFORMS[transform.template]
        unknown = set(transform.parameters) - allowed
        if unknown:
            raise ScientificGraphError("INVALID_PARAMETER", f"Unsupported {transform.template!r} parameters: {sorted(unknown)}")
        for name in {"price_column", "volume_column", "return_column", "date_column", "group_column"} & set(transform.parameters):
            value = transform.parameters[name]
            if not isinstance(value, str) or value not in dataset.columns:
                raise ScientificGraphError("MISSING_ARTIFACT", f"Feature input {name!r} must bind to an exact existing dataset column")
            if name in {"price_column", "volume_column", "return_column"} and (value in reserved or not pd.api.types.is_numeric_dtype(dataset[value])):
                raise ScientificGraphError("INCOMPATIBLE_ROLE", f"Feature input {name!r} must be a numeric non-target data column")
        for name in {"periods", "windows"} & set(transform.parameters):
            values = transform.parameters[name]
            if not isinstance(values, list) or not values or any(type(v) is not int or not 1 <= v <= 252 for v in values):
                raise ScientificGraphError("INVALID_PARAMETER", f"Feature parameter {name!r} must be a non-empty list of integers in [1, 252]")
        step_id = _step_id("feature", f"{index}_{transform.template}")
        inputs = dict(transform.parameters)
        inputs["panel"] = base_panel_ref
        if "date_column" in allowed:
            inputs.setdefault("date_column", timestamp_column)
        if "group_column" in allowed and entity_column:
            inputs.setdefault("group_column", entity_column)
        steps.append(OperationStep(step_id=step_id, operation=operation_id, inputs=inputs,
                                   description=f"Trusted {transform.template} feature transformation"))
        retained_output_steps.append(step_id)
        base_panel_ref = {"$ref": f"{step_id}.data"}
        transformed_panel_contract = ScientificPortContract(
            structural_type="dataframe", semantic_role="feature_panel", accepted_semantic_roles=("dataset_panel",),
            same_dataset=True, row_alignment="dataset")
        required.add(operation_id)

    # Resolve graph dependencies before expansion. References are logical labels and roles,
    # never executor step IDs or output dictionary keys.
    dependencies: dict[str, set[str]] = {label: set() for label in labels}
    normalized_inputs: dict[str, dict[str, str]] = {}
    temporal_labels = [label for label, template in templates.items() if template.key == "temporal_partition"]
    if any(item.source != "dataset" for item in design.analyses) and not temporal_labels:
        raise ScientificGraphError("MISSING_ARTIFACT", "Partition sources require an explicit temporal_partition template")
    for label, analysis in by_label.items():
        template = templates[label]
        unknown_ports = set(analysis.inputs) - set(template.input_ports)
        if unknown_ports:
            raise ScientificGraphError("MISSING_ARTIFACT", f"Unknown input ports for {template.key}: {sorted(unknown_ports)}", node=label)
        refs = dict(analysis.inputs)
        if "panel" in template.input_ports and "panel" not in refs:
            if analysis.source == "dataset":
                refs["panel"] = "@features" if design.feature_transforms else "@dataset"
            else:
                if len(temporal_labels) != 1:
                    raise ScientificGraphError("AMBIGUOUS_REFERENCE", "partition source requires exactly one temporal_partition node", node=label)
                role = "discovery_partition" if analysis.source == "discovery_partition" else "validation_partition"
                refs["panel"] = f"{temporal_labels[0]}.{role}"
        if "signal" in template.input_ports and "signal" not in refs:
            refs["signal"] = "@signal"
        missing = set(template.input_ports) - set(refs)
        if missing:
            raise ScientificGraphError("MISSING_ARTIFACT", f"Required scientific input ports are unbound: {sorted(missing)}", node=label)
        for ref in refs.values():
            if ref.startswith("@"):
                if ref.startswith("@artifact:") and ref.removeprefix("@artifact:") not in artifact_bindings:
                    raise ScientificGraphError("UNKNOWN_ARTIFACT_REFERENCE", f"Unknown or unavailable scientific artifact reference {ref!r}", node=label)
                continue
            source_label, role = ref.split(".", 1)
            if source_label not in by_label:
                raise ScientificGraphError("MISSING_ARTIFACT", f"Unknown scientific node reference {source_label!r}", node=label)
            dependencies[label].add(source_label)
        normalized_inputs[label] = refs
    graph_order = _topological_order(labels, dependencies)
    uses_partition = any(
        ref.startswith(tuple(f"{label}." for label in temporal_labels))
        for refs in normalized_inputs.values() for ref in refs.values()
    ) or any(analysis.source != "dataset" for analysis in design.analyses)
    if uses_partition and design.feature_transforms:
        raise ScientificGraphError("INVALID_TEMPORAL_COMPOSITION", "Feature transforms after a temporal split remain blocked until split-aware warmup is supported")

    outputs_by_node: dict[str, dict[str, tuple[Any, ScientificGraphBinding]]] = {}
    signal_cache: dict[tuple[str, str], tuple[Any, ScientificGraphBinding]] = {}
    output_steps: list[str] = list(retained_output_steps)
    for label in graph_order:
        analysis, template = by_label[label], templates[label]
        bound: dict[str, Any] = {}
        resolved: dict[str, ScientificGraphBinding] = {}
        # Resolve ports in the template's declared order so panel/artifact context
        # is available before a dependent @signal binding, regardless of JSON key order.
        for port_name in template.input_ports:
            reference = normalized_inputs[label][port_name]
            expected = template.input_ports[port_name]
            if reference == "@dataset":
                dates = pd.to_datetime(dataset[timestamp_column], errors="coerce").dropna()
                actual = ScientificGraphBinding(reference=reference, structural_type="dataframe",
                    semantic_role="dataset_panel", dataset_id=dataset_id,
                    alignment_key=dataset_row_domain_identity or "dataset",
                    row_alignment="dataset",
                    observation_start=dates.min().isoformat() if not dates.empty else None,
                    observation_end=dates.max().isoformat() if not dates.empty else None)
                executor_binding: Any = {"$context": "research_dataset"}
            elif reference == "@features":
                if not design.feature_transforms:
                    raise ScientificGraphError("MISSING_ARTIFACT", "@features requires a trusted feature transform", node=label)
                actual = ScientificGraphBinding(reference=reference, structural_type="dataframe",
                    semantic_role="feature_panel", dataset_id=dataset_id,
                    alignment_key=dataset_row_domain_identity or "dataset",
                    row_alignment="dataset")
                executor_binding = base_panel_ref
            elif reference == "@signal" or reference.startswith("@signal:"):
                signal_expression = signal_expressions.get(reference)
                if signal_expression is None:
                    raise ScientificGraphError("MISSING_ARTIFACT", f"{reference} requires a SignalExpression", node=label)
                expression_identity = __import__("hashlib").sha256(
                    signal_expression.model_dump_json().encode("utf-8")
                ).hexdigest()
                panel_binding = resolved.get("panel")
                if panel_binding is None:
                    panel_reference = normalized_inputs[label].get("panel", "@dataset")
                    panel_value, panel_binding = _resolve_reference(panel_reference, outputs_by_node, dataset_id,
                        base_panel_ref, transformed_panel_contract, dataset_id, label)
                else:
                    panel_value = bound["panel"]
                cache_key = (expression_identity, panel_binding.reference)
                if cache_key not in signal_cache:
                    if reference == "@signal" and panel_binding.semantic_role in {"dataset_panel", "feature_panel"}:
                        signal_step = "signal_dataset"
                    elif reference == "@signal" and panel_binding.semantic_role == "chronological_validation_partition":
                        signal_step = "signal_validation_partition"
                    elif reference == "@signal" and panel_binding.semantic_role == "chronological_discovery_partition":
                        signal_step = "signal_discovery_partition"
                    else:
                        signal_name = "legacy" if reference == "@signal" else reference.split(":", 1)[1]
                        signal_step = _step_id("signal", f"{signal_name}_{panel_binding.reference}_{expression_identity[:8]}")
                    signal_inputs = {"expression": signal_expression.model_dump(mode="json"),
                        "feature_columns": sorted(_features(signal_expression)), "timestamp_column": timestamp_column,
                        "entity_column": entity_column, "dataset": panel_value}
                    steps.append(OperationStep(step_id=signal_step, operation="signal.evaluate", inputs=signal_inputs,
                                               description=f"Evaluate research signal on {cache_key}"))
                    output_steps.append(signal_step)
                    signal_cache[cache_key] = ({"$ref": f"{signal_step}.signal"}, ScientificGraphBinding(
                        reference=f"{label}.signal", structural_type="series", semantic_role="predictive_signal",
                        dataset_id=dataset_id, alignment_key=panel_binding.alignment_key,
                        row_alignment="exact", target_identity=target_column,
                        prediction_horizon=str((dataset.attrs or {}).get("prediction_horizon", "declared")),
                        partition_provenance=panel_binding.partition_provenance,
                        signal_identity=expression_identity))
                    required.add("signal.evaluate")
                executor_binding, actual = signal_cache[cache_key]
            elif reference.startswith("@artifact:"):
                alias = reference.removeprefix("@artifact:")
                artifact = artifact_bindings.get(alias)
                if artifact is None:
                    raise ScientificGraphError("UNKNOWN_ARTIFACT_REFERENCE", f"Unknown scientific artifact reference {reference!r}", node=label)
                if artifact.get("status") != "available":
                    raise ScientificGraphError("ARTIFACT_UNAVAILABLE", f"Scientific artifact {reference!r} is {artifact.get('status', 'unavailable')}", node=label)
                actual = artifact["binding"]
                if actual.dataset_fingerprint != dataset_fingerprint:
                    raise ScientificGraphError("INCOMPATIBLE_DATASET", f"Scientific artifact {reference!r} has a different or unknown dataset fingerprint", node=label)
                executor_binding = {"$context": artifact["resource_name"]}
            elif "." in reference:
                executor_binding, actual = _resolve_reference(reference, outputs_by_node, dataset_id,
                    base_panel_ref, transformed_panel_contract, dataset_id, label)
            else:
                raise ScientificGraphError("MISSING_ARTIFACT", f"Malformed scientific reference {reference!r}", node=label)
            _check_port_compatibility(expected, actual, label, port_name, dataset_id=dataset_id,
                                      target_column=target_column, prediction_horizon=prediction_horizon)
            bound[port_name] = executor_binding
            resolved[port_name] = actual
        alignment_keys = {resolved[name].alignment_key for name, contract in template.input_ports.items()
                          if contract.row_alignment != "none" and resolved[name].alignment_key}
        if len(alignment_keys) > 1:
            raise ScientificGraphError("INCOMPATIBLE_ALIGNMENT",
                                       f"Exact-alignment inputs refer to different row domains: {sorted(alignment_keys)}",
                                       node=label)
        if template.key == "compare_ic_evaluations":
            left, right = resolved["left"], resolved["right"]
            if (
                left.observation_start and left.observation_end
                and right.observation_start and right.observation_end
            ):
                left_end = pd.Timestamp(left.observation_end)
                right_start = pd.Timestamp(right.observation_start)
                right_end = pd.Timestamp(right.observation_end)
                left_start = pd.Timestamp(left.observation_start)
                if left_end < right_start or right_end < left_start:
                    raise ScientificGraphError(
                        "SCIENTIFIC_RESOURCE_INCOMPATIBILITY",
                        "Template: compare_ic_evaluations. "
                        f"Input A: {left.reference} (partition={left.partition_provenance}, "
                        f"dates={left.observation_start}..{left.observation_end}). "
                        f"Input B: {right.reference} (partition={right.partition_provenance}, "
                        f"dates={right.observation_start}..{right.observation_end}). "
                        "These intervals are provably disjoint and cannot supply the common-date "
                        "paired sample required by this methodology. Select compatible evaluations "
                        "or identify a supported methodology that does not require paired dates.",
                        node=label,
                    )
        context = {"dataset": dataset, "dataset_id": dataset_id, "target_column": target_column,
                   "timestamp_column": timestamp_column, "entity_column": entity_column}
        try:
            expansion = template.expander(label, analysis.parameters, bound, context)
        except ScientificGraphError:
            raise
        except Exception as exc:
            raise ScientificGraphError("INVALID_PARAMETER", f"Template {template.key!r}: {exc}", node=label) from exc
        if set(expansion.outputs) != set(template.output_ports):
            raise ScientificGraphError("MISSING_OUTPUT_PORT", f"Template {template.key!r} expansion did not produce declared ports", node=label)
        generated_ids = [step.step_id for step in expansion.steps]
        existing_ids = {step.step_id for step in steps}
        if len(generated_ids) != len(set(generated_ids)) or existing_ids.intersection(generated_ids):
            raise ScientificGraphError("AMBIGUOUS_REFERENCE", "Template expansion produced duplicate executor step identities", node=label)
        operation_ids = {step.operation for step in expansion.steps}
        if not operation_ids <= set(template.operation_ids):
            raise ScientificGraphError("MISSING_CAPABILITY", f"Template {template.key!r} expansion used undeclared trusted operations", node=label)
        for step in expansion.steps:
            if step.operation not in registry.names():
                raise ScientificGraphError("MISSING_CAPABILITY", f"Trusted operation {step.operation!r} is not registered", node=label)
            definition = registry.get(step.operation)
            for value in step.inputs.values():
                if isinstance(value, dict) and "$ref" in value:
                    source_step, source_output = value["$ref"].split(".", 1)
                    source = next((x for x in steps if x.step_id == source_step), None)
                    if source is None or source_output not in registry.get(source.operation).compiler_output_keys():
                        raise ScientificGraphError("MISSING_OUTPUT_PORT", f"Referenced operation output {source_output!r} is not guaranteed", node=label)
            required.add(step.operation)
            steps.append(step)
        node_outputs: dict[str, tuple[Any, ScientificGraphBinding]] = {}
        for role, (step_id, output_key) in expansion.outputs.items():
            op_step = next((x for x in expansion.steps if x.step_id == step_id), None)
            if op_step is None:
                raise ScientificGraphError("MISSING_OUTPUT_PORT", f"Template output {role!r} references an undeclared step", node=label)
            definition = registry.get(op_step.operation)
            if output_key not in definition.compiler_output_keys():
                raise ScientificGraphError("MISSING_OUTPUT_PORT", f"Output {output_key!r} from {op_step.operation!r} is not compiler-guaranteed", node=label)
            port = template.output_ports[role]
            inherited_partition = next((x.partition_provenance for x in resolved.values()
                                         if x.partition_provenance != "any"), "any")
            inherited_alignment = next((x.alignment_key for x in resolved.values() if x.alignment_key), None)
            scoped = [x for x in resolved.values() if x.observation_start and x.observation_end]
            observation_start = max((x.observation_start for x in scoped), default=None)
            observation_end = min((x.observation_end for x in scoped), default=None)
            if template.key == "temporal_partition":
                date_values = pd.to_datetime(dataset[timestamp_column], errors="coerce").dropna()
                split = pd.Timestamp(analysis.parameters["split_date"])
                if role == "discovery_partition":
                    partition_dates = date_values[date_values < split]
                elif role == "validation_partition":
                    partition_dates = date_values[date_values >= split]
                else:
                    partition_dates = date_values
                observation_start = partition_dates.min().isoformat() if not partition_dates.empty else None
                observation_end = partition_dates.max().isoformat() if not partition_dates.empty else None
            node_outputs[role] = ({"$ref": f"{step_id}.{output_key}"}, ScientificGraphBinding(
                reference=f"{label}.{role}", structural_type=port.structural_type,
                semantic_role=port.semantic_role, dataset_id=dataset_id,
                alignment_key=(inherited_alignment if port.row_alignment != "none" else None),
                row_alignment=port.row_alignment, target_identity=target_column if port.requires_target_identity else None,
                prediction_horizon=str((dataset.attrs or {}).get("prediction_horizon", "declared")) if port.requires_target_identity else None,
                partition_provenance=(port.partition_provenance if port.partition_provenance != "any" else inherited_partition),
                observation_start=observation_start,
                observation_end=observation_end))
        outputs_by_node[label] = node_outputs
        output_steps.extend(step.step_id for step in expansion.steps)
        assumptions.extend(template.assumptions)

    if len(steps) > max_steps:
        raise ScientificGraphError("INVALID_COMPOSITION", f"Scientific graph expands to {len(steps)} steps; limit is {max_steps}")
    plan = ExperimentPlan(experiment_id=_deterministic_uuid(dataset_id, design, catalog), name=design.name,
        research_question=design.question, dataset_id=dataset_id, steps=steps,
        output_steps=output_steps, required_capabilities=sorted(required))
    validate_plan(plan, registry, dataset=dataset, feature_columns=feature_columns,
                  timestamp_column=timestamp_column, target_column=target_column, max_steps=max_steps,
                  context_resource_types={"research_dataset": "dataframe", **{
                      item["resource_name"]: item["binding"].structural_type
                      for item in artifact_bindings.values() if item.get("status") == "available"
                  }})
    return ResearchDesignCompilation(plan, tuple(templates[label].key for label in graph_order),
                                     tuple(sorted(required)), tuple(dict.fromkeys(assumptions)), tuple(graph_order))


def _topological_order(labels: list[str], dependencies: Mapping[str, set[str]]) -> list[str]:
    remaining = {key: set(value) for key, value in dependencies.items()}
    ordered: list[str] = []
    while remaining:
        ready = [label for label in labels if label in remaining and not remaining[label]]
        if not ready:
            raise ScientificGraphError("CYCLIC_DEPENDENCY", "Scientific composition contains a cycle")
        for label in ready:
            ordered.append(label)
            del remaining[label]
        for values in remaining.values():
            values.difference_update(ready)
    return ordered


def _resolve_reference(reference: str, outputs: Mapping[str, dict[str, tuple[Any, ScientificGraphBinding]]],
                       dataset_id: str, base_panel_ref: Any, transformed_panel: Any,
                       current_dataset_id: str, node: str) -> tuple[Any, ScientificGraphBinding]:
    if reference == "@dataset":
        return {"$context": "research_dataset"}, ScientificGraphBinding(reference=reference,
            structural_type="dataframe", semantic_role="dataset_panel", dataset_id=dataset_id,
            alignment_key="dataset", row_alignment="dataset")
    label, role = reference.split(".", 1)
    if label not in outputs:
        raise ScientificGraphError("MISSING_ARTIFACT", f"Scientific reference {reference!r} is not available yet", node=node)
    if role not in outputs[label]:
        raise ScientificGraphError("MISSING_OUTPUT_PORT", f"Node {label!r} has no output role {role!r}", node=node)
    return outputs[label][role]


def _check_port_compatibility(expected: ScientificPortContract, actual: ScientificGraphBinding,
                              node: str, port: str, *, dataset_id: str, target_column: str,
                              prediction_horizon: str | None = None) -> None:
    if expected.structural_type != actual.structural_type:
        raise ScientificGraphError("INCOMPATIBLE_ROLE", f"Input {port!r} expects {expected.structural_type}, got {actual.structural_type}", node=node)
    if actual.semantic_role != expected.semantic_role and actual.semantic_role not in expected.accepted_semantic_roles:
        raise ScientificGraphError("INCOMPATIBLE_ROLE", f"Input {port!r} expects role {expected.semantic_role!r}, got {actual.semantic_role!r}", node=node)
    if expected.same_dataset and actual.dataset_id != dataset_id:
        raise ScientificGraphError("INCOMPATIBLE_DATASET", f"Input {port!r} is not bound to the active dataset", node=node)
    if expected.requires_target_identity and actual.target_identity != target_column:
        raise ScientificGraphError("INCOMPATIBLE_TARGET", f"Input {port!r} has a different or unknown target", node=node)
    required_horizon = prediction_horizon
    if required_horizon is None and not actual.reference.startswith("@artifact:"):
        required_horizon = "declared"
    if expected.requires_prediction_horizon and (
        not actual.prediction_horizon or not required_horizon
        or actual.prediction_horizon != required_horizon
    ):
        raise ScientificGraphError("INCOMPATIBLE_HORIZON", f"Input {port!r} has a different or unknown prediction horizon", node=node)
    if expected.row_alignment == "exact" and not actual.alignment_key:
        raise ScientificGraphError("INCOMPATIBLE_ALIGNMENT", f"Input {port!r} has no verified row alignment", node=node)
    if expected.partition_provenance != "any" and actual.partition_provenance != expected.partition_provenance:
        raise ScientificGraphError("INVALID_TEMPORAL_COMPOSITION", f"Input {port!r} requires {expected.partition_provenance} partition", node=node)


def _deterministic_uuid(dataset_id: str, design: ResearchDesign,
                        catalog: ScientificTemplateRegistry | None = None) -> Any:
    """Stable plan UUID from canonical scientific design and dataset identity."""
    import uuid
    from quant_agent.research.research_memory import design_fingerprint

    digest = design_fingerprint(design, dataset_id=dataset_id, template_registry=catalog)
    return uuid.UUID(digest[:32])
