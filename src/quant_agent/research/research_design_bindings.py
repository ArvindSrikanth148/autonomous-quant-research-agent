"""Exact resource binding and narrowly bounded operational correction helpers."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from quant_agent.schemas.research_design import ResearchDesign


def missing_signal_binding_feature(
    design: ResearchDesign,
    error: BaseException,
    *,
    dataset: pd.DataFrame,
    feature_columns: list[str],
) -> str | None:
    """Return a uniquely named numeric feature only for the validated missing-signal case."""
    message = str(error)
    exact_error = (
        "Signal definitions are missing for ['@signal']" in message
        or "Signal definitions are missing for ['@signal']" in repr(error)
    )
    if not exact_error or design.signal is not None or design.signal_definitions:
        return None
    # Downstream analyses such as IC summaries consume the producer's daily
    # observations and have no signal port. Only signal-consuming analyses
    # participate in this narrow repair eligibility check.
    signal_uses = [
        analysis.inputs.get("signal")
        for analysis in design.analyses
        if "signal" in analysis.inputs
    ]
    if not signal_uses or any(value != "@signal" for value in signal_uses):
        return None
    matches = []
    for feature in feature_columns:
        if feature not in dataset.columns or not pd.api.types.is_numeric_dtype(dataset[feature]):
            continue
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(feature)}(?![A-Za-z0-9_])", design.question):
            matches.append(feature)
    return matches[0] if len(matches) == 1 else None


def correction_preserves_science(
    original: ResearchDesign,
    corrected: ResearchDesign,
    *,
    selected_feature: str,
) -> bool:
    """Compare all scientific choices while allowing only the known @signal representation fix."""
    expected_expression = {"kind": "feature", "feature": selected_feature}

    def projection(design: ResearchDesign, *, allow_missing: bool = False) -> dict[str, Any] | None:
        payload = design.model_dump(mode="json")
        expressions = [payload.get("signal"), *payload.get("signal_definitions", {}).values()]
        nonempty = [item for item in expressions if item is not None]
        missing_signal = allow_missing and not nonempty
        normalized_expressions = [
            {"kind": item.get("kind"), "feature": item.get("feature")}
            if isinstance(item, dict)
            else item
            for item in nonempty
        ]
        if not missing_signal and (
            len(normalized_expressions) != 1 or normalized_expressions[0] != expected_expression
        ):
            return None
        if missing_signal:
            signal_name = "SELECTED"
        elif payload.get("signal") is None:
            names = list(payload.get("signal_definitions", {}))
            if len(names) != 1:
                return None
            signal_name = names[0]
        else:
            signal_name = "legacy"
        analyses = []
        for analysis in payload.get("analyses", []):
            inputs = dict(analysis.get("inputs", {}))
            signal = inputs.get("signal")
            if signal is not None:
                allowed = (
                    {"@signal", f"@signal:{signal_name}"}
                    if missing_signal
                    else {f"@signal:{signal_name}"}
                )
                if signal not in allowed:
                    return None
                inputs["signal"] = "@signal:SELECTED"
            analyses.append(
                {
                    "template": analysis["template"],
                    "parameters": analysis["parameters"],
                    "source": analysis["source"],
                    "label": analysis["label"],
                    "inputs": inputs,
                }
            )
        return {
            "question": payload["question"],
            "hypothesis": payload["hypothesis"],
            "signal_expression": expected_expression,
            "feature_transforms": payload["feature_transforms"],
            "analyses": analyses,
        }

    before, after = projection(original, allow_missing=True), projection(corrected)
    if before is None or after is None:
        return False
    # The pre-correction design has no explicit signal expression; it inherits only the
    # exact uniquely named feature whose identity is stated in its unchanged question.
    return before == after


def correction_messages(
    original: ResearchDesign,
    *,
    error: BaseException,
    selected_feature: str,
    dataset_columns: list[str],
) -> list[tuple[str, str]]:
    system = " ".join(
        [
            "Make one operational ResearchDesign correction while preserving scientific choices.",
            "The feature identity is explicit and uniquely verified. Add only its feature-leaf",
            "expression and bind the signal port to the matching named signal. Keep the question,",
            "hypothesis, templates, parameters, transforms, sources, bindings and dependencies.",
            "Return the strict ResearchDesign schema.",
        ]
    )
    human = {
        "original_research_design": original.model_dump(mode="json"),
        "exact_validation_error": f"{type(error).__name__}: {error}",
        "uniquely_selected_feature": selected_feature,
        "available_dataset_columns": dataset_columns,
        "required_representation": {
            "signal_definitions": {
                selected_feature: {"kind": "feature", "feature": selected_feature}
            },
            "analysis_signal_input": f"@signal:{selected_feature}",
        },
        "allowed_change": "signal representation fields only",
    }
    return [("system", system), ("human", json.dumps(human, sort_keys=True, ensure_ascii=False))]
