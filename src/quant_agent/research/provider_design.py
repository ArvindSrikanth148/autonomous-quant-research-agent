"""Provider-facing ResearchDesign schema and lossless canonical conversion.

The canonical Pydantic models remain the validation authority. This adapter only
changes the wire representation required by strict chat-completion schemas.
"""

from __future__ import annotations

import copy
import re
from typing import Any

import pandas as pd
from pydantic import ValidationError

from quant_agent.research.scientific_templates import ScientificTemplateRegistry
from quant_agent.schemas.research_design import ResearchDesign
from quant_agent.schemas.signal import BinaryOperator, RollingOperator, UnaryOperator


class ProviderDesignError(ValueError):
    """A provider wire design cannot be represented canonically without guessing."""


def normalize_provider_design_payload(
    payload: dict[str, Any],
    *,
    dataset: Any,
    feature_columns: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply only lossless, uniquely determined wire-shape and reference fixes."""
    data = copy.deepcopy(payload)
    events: list[dict[str, Any]] = []

    def record(path: str, original: Any, canonical: Any, reason: str) -> None:
        events.append({
            "path": path,
            "original": original,
            "canonical": canonical,
            "reason": reason,
        })

    def named_rows(value: Any, key: str, value_key: str, path: str) -> Any:
        if not isinstance(value, dict):
            return value
        rows = [{key: name, value_key: item} for name, item in value.items()]
        record(path, value, rows, "lossless mapping-to-named-entry conversion")
        return rows

    if isinstance(data.get("signal_definitions"), dict):
        data["signal_definitions"] = named_rows(
            data["signal_definitions"], "name", "expression", "signal_definitions"
        )
    for index, transform in enumerate(data.get("feature_transforms", [])):
        if isinstance(transform, dict) and isinstance(transform.get("parameters"), dict):
            transform["parameters"] = named_rows(
                transform["parameters"], "name", "value", f"feature_transforms[{index}].parameters"
            )
    for index, analysis in enumerate(data.get("analyses", [])):
        if not isinstance(analysis, dict):
            continue
        if isinstance(analysis.get("parameters"), dict):
            analysis["parameters"] = named_rows(
                analysis["parameters"], "name", "value", f"analyses[{index}].parameters"
            )
        if isinstance(analysis.get("inputs"), dict):
            analysis["inputs"] = named_rows(
                analysis["inputs"], "port", "reference", f"analyses[{index}].inputs"
            )

    signal_defs = data.get("signal_definitions", [])
    if isinstance(signal_defs, list):
        definitions = {
            item.get("name"): item.get("expression")
            for item in signal_defs
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
    else:
        definitions = {}
    analysis_rows = data.get("analyses", [])
    labels = {
        str(item.get("label")): item
        for item in analysis_rows
        if isinstance(item, dict) and item.get("label")
    } if isinstance(analysis_rows, list) else {}
    templates = ScientificTemplateRegistry()
    valid_refs = re.compile(
        r"^(?:@dataset|@features|@signal|@signal:[A-Za-z][A-Za-z0-9_-]{0,63}|"
        r"@artifact:A[1-9][0-9]*|[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z][A-Za-z0-9_-]*)$"
    )

    def pure_feature(expression: Any, feature: str) -> bool:
        if not isinstance(expression, dict):
            return False
        return (
            expression.get("kind") == "feature"
            and expression.get("feature") == feature
            and expression.get("operator") is None
            and expression.get("value") is None
            and expression.get("children", []) == []
        )

    def named_signal_for_feature(feature: str) -> str | None | bool:
        matches: list[str | None] = []
        if pure_feature(data.get("signal"), feature):
            matches.append(None)
        matches.extend(
            str(name) for name, expression in definitions.items()
            if pure_feature(expression, feature)
        )
        if len(matches) == 1:
            return matches[0]
        if not matches and data.get("signal") is None and not definitions:
            if (
                feature in feature_columns
                and feature in getattr(dataset, "columns", [])
                and pd.api.types.is_numeric_dtype(dataset[feature])
            ):
                data["signal"] = {
                    "kind": "feature", "feature": feature, "operator": None,
                    "value": None, "children": [], "window": None,
                }
                record("signal", None, data["signal"],
                       "the signal port explicitly named one available numeric feature")
                return None
        return False

    if isinstance(analysis_rows, list):
        for index, analysis in enumerate(analysis_rows):
            if not isinstance(analysis, dict) or not isinstance(analysis.get("inputs"), list):
                continue
            input_rows = analysis["inputs"]
            explicit_panel = next((
                row.get("reference") for row in input_rows
                if isinstance(row, dict) and row.get("port") == "panel"
            ), None)
            for row in input_rows:
                if not isinstance(row, dict) or not isinstance(row.get("reference"), str):
                    continue
                port = row.get("port")
                reference = row["reference"]
                path = f"analyses[{index}].inputs[{port}]"
                replacement = None
                reason = ""
                if port == "signal" and reference.startswith("signal:"):
                    name = reference.removeprefix("signal:")
                    if name in definitions:
                        replacement = f"@signal:{name}"
                        reason = "missing canonical @ prefix for an exactly named signal"
                elif port == "signal" and reference.startswith("@features."):
                    feature = reference.removeprefix("@features.")
                    if (
                        explicit_panel is not None
                        and feature in feature_columns
                        and feature in getattr(dataset, "columns", [])
                        and pd.api.types.is_numeric_dtype(dataset[feature])
                    ):
                        signal_name = named_signal_for_feature(feature)
                        if signal_name is not False:
                            replacement = "@signal" if signal_name is None else f"@signal:{signal_name}"
                            reason = "feature-column signal reference maps to its unique explicit signal expression"
                else:
                    match = re.fullmatch(
                        r"([A-Za-z][A-Za-z0-9_-]*):([A-Za-z][A-Za-z0-9_-]*)",
                        reference,
                    )
                    if match and match.group(1) in labels:
                        producer = labels[match.group(1)]
                        try:
                            output_exists = match.group(2) in templates.get(
                                producer["template"]
                            ).output_ports
                        except (KeyError, TypeError):
                            output_exists = False
                        if output_exists:
                            replacement = f"{match.group(1)}.{match.group(2)}"
                            reason = "producer and declared output role uniquely identify the canonical node reference"
                if replacement is not None and replacement != reference and valid_refs.fullmatch(replacement):
                    row["reference"] = replacement
                    record(path, reference, replacement, reason)

    # Malformed artifact aliases are not rewritten: availability is checked against
    # the exact invocation-local offer by the compiler after canonical validation.
    return data, events


def research_design_provider_schema() -> dict[str, Any]:
    schema = copy.deepcopy(ResearchDesign.model_json_schema())
    operator_values = sorted(
        {op.value for enum in (UnaryOperator, BinaryOperator, RollingOperator) for op in enum}
    )
    schema["$defs"]["SignalExpression"]["properties"]["operator"] = {
        "type": ["string", "null"],
        "enum": [*operator_values, None],
    }

    def named_value(value_schema: dict[str, Any]) -> None:
        value_schema["$defs"]["NamedValue"] = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "value": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "number"},
                        {"type": "boolean"},
                        {"type": "array", "items": {"type": "integer"}},
                    ]
                },
            },
            "required": ["name", "value"],
            "additionalProperties": False,
        }

    named_value(schema)
    defs = schema["$defs"]
    defs["InputBinding"] = {
        "type": "object",
        "properties": {"port": {"type": "string"}, "reference": {"type": "string"}},
        "required": ["port", "reference"],
        "additionalProperties": False,
    }
    defs["SignalDefinition"] = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "expression": {"$ref": "#/$defs/SignalExpression"},
        },
        "required": ["name", "expression"],
        "additionalProperties": False,
    }
    defs["ResearchAnalysis"]["properties"]["parameters"] = {
        "type": "array",
        "items": {"$ref": "#/$defs/NamedValue"},
    }
    defs["ResearchAnalysis"]["properties"]["inputs"] = {
        "type": "array",
        "items": {"$ref": "#/$defs/InputBinding"},
    }
    defs["ResearchAnalysis"]["properties"].pop("source", None)
    defs["ResearchAnalysis"]["required"] = [
        name for name in defs["ResearchAnalysis"]["required"] if name != "source"
    ]
    defs["ResearchFeatureTransform"]["properties"]["parameters"] = {
        "type": "array",
        "items": {"$ref": "#/$defs/NamedValue"},
    }
    schema["properties"]["signal_definitions"] = {
        "type": "array",
        "items": {"$ref": "#/$defs/SignalDefinition"},
    }
    drop = {
        "title",
        "default",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
        "pattern",
        "format",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "description",
        "ge",
        "le",
    }

    def visit(node: Any, property_map: bool = False) -> None:
        if isinstance(node, dict):
            if property_map:
                for child in node.values():
                    visit(child)
                return
            if "const" in node:
                node["enum"] = [node.pop("const")]
            for key in list(node):
                if key in drop:
                    node.pop(key)
            if node.get("type") == "object" and isinstance(node.get("properties"), dict):
                props = node["properties"]
                node["additionalProperties"] = False
                node["required"] = list(props)
                visit(props, property_map=True)
            for key, child in list(node.items()):
                if key != "properties":
                    visit(child)
            variants = node.get("anyOf")
            if isinstance(variants, list):
                types = {v.get("type") for v in variants if isinstance(v, dict)}
                if "integer" in types and "number" in types:
                    node["anyOf"] = [
                        v
                        for v in variants
                        if not (isinstance(v, dict) and v.get("type") == "integer")
                    ]
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(schema)
    return schema


def provider_to_canonical(payload: dict[str, Any]) -> ResearchDesign:
    """Convert lossless named-entry arrays and apply full canonical validation."""
    data = copy.deepcopy(payload)
    templates = ScientificTemplateRegistry()

    def to_map(rows: Any, key: str, value: str) -> dict[str, Any]:
        if not isinstance(rows, list):
            raise ProviderDesignError(f"{key}/{value} must be represented as an array")
        out: dict[str, Any] = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) != {key, value}:
                raise ProviderDesignError("named entries have invalid fields")
            if not isinstance(row[key], str) or row[key] in out:
                raise ProviderDesignError("named-entry keys must be unique strings")
            out[row[key]] = row[value]
        return out

    try:
        data["signal_definitions"] = to_map(data["signal_definitions"], "name", "expression")
        # The compact interface exposes a generic @signal alias alongside named
        # definitions. When there is exactly one definition and no legacy primary
        # expression, that alias has one deterministic target. Preserve explicit
        # @signal:<name> references and reject ambiguity later in the compiler.
        if data.get("signal") is None and len(data["signal_definitions"]) == 1:
            signal_name = next(iter(data["signal_definitions"]))
            for analysis in data["analyses"]:
                for binding in analysis.get("inputs", []):
                    if binding.get("port") == "signal" and binding.get("reference") == "@signal":
                        binding["reference"] = f"@signal:{signal_name}"
        for analysis in data["analyses"]:
            analysis["parameters"] = to_map(analysis["parameters"], "name", "value")
            analysis["inputs"] = to_map(analysis["inputs"], "port", "reference")
            if "source" in analysis:
                raise ProviderDesignError("source is omitted from the provider representation")
            panel_reference = analysis["inputs"].get("panel")
            try:
                panel_required = "panel" in templates.get(analysis["template"]).input_ports
            except KeyError as exc:
                raise ProviderDesignError(
                    f"unknown scientific template {analysis['template']!r}"
                ) from exc
            if analysis["template"] == "temporal_partition":
                analysis["source"] = "dataset"
            elif panel_required and panel_reference is None:
                raise ProviderDesignError(
                    f"analysis {analysis.get('label')!r} must explicitly bind its panel"
                )
            elif not panel_required:
                analysis["source"] = "dataset"
            elif isinstance(panel_reference, str) and panel_reference.endswith(
                ".discovery_partition"
            ):
                analysis["source"] = "discovery_partition"
            elif isinstance(panel_reference, str) and panel_reference.endswith(
                ".validation_partition"
            ):
                analysis["source"] = "validation_partition"
            else:
                analysis["source"] = "dataset"
        for transform in data["feature_transforms"]:
            transform["parameters"] = to_map(transform["parameters"], "name", "value")
        return ResearchDesign.model_validate(data)
    except (ValidationError, TypeError, ValueError, KeyError) as exc:
        raise ProviderDesignError(
            f"provider ResearchDesign failed canonical validation: {exc}"
        ) from exc
