"""Unprivileged-input worker for declarative operation validation.

This file intentionally imports only the standard library. The JSON protocol
cannot carry Python code or pandas objects; Series fixtures are flattened data.
"""
from __future__ import annotations

import json
import math
import os
import sys
from decimal import Decimal, InvalidOperation
from typing import Any


def _validate_object(value: Any, schema: dict[str, Any], label: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    props = schema["properties"]
    missing = set(schema.get("required", ())) - set(value)
    if missing:
        raise ValueError(f"{label} missing keys: {sorted(missing)}")
    if schema.get("additionalProperties", False) is False:
        unknown = set(value) - set(props)
        if unknown:
            raise ValueError(f"{label} has unknown keys: {sorted(unknown)}")
    for key, item in value.items():
        if key not in props:
            continue
        prop = props[key]
        expected = prop.get("type")
        if prop.get("x-python-type") == "series":
            valid = (isinstance(item, dict) and item.get("$series") is True
                     and isinstance(item.get("values"), list)
                     and isinstance(item.get("index"), list)
                     and len(item["values"]) == len(item["index"]))
        elif prop.get("x-python-type") == "dataframe":
            valid = False  # This DSL does not accept DataFrames.
        elif expected == "string":
            valid = isinstance(item, str)
        elif expected == "boolean":
            valid = isinstance(item, bool)
        elif expected == "integer":
            valid = isinstance(item, int) and not isinstance(item, bool)
        elif expected == "number":
            valid = isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(float(item))
        elif expected == "array":
            valid = isinstance(item, list)
        elif expected == "object":
            valid = isinstance(item, dict)
        else:
            valid = False
        if not valid:
            raise ValueError(f"{label}.{key} does not match its declared type")


def _decimal_reference(values: list[float], scale: float, offset: float) -> list[float]:
    """Independent scalar reference using decimal arithmetic, not the candidate path."""
    try:
        d_scale, d_offset = Decimal(str(scale)), Decimal(str(offset))
        return [float(Decimal(str(value)) * d_scale + d_offset) for value in values]
    except (InvalidOperation, OverflowError) as exc:
        raise ValueError(f"reference calculation failed: {exc}") from exc


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)


def _run(request: dict[str, Any]) -> dict[str, Any]:
    implementation = request["implementation"]
    if (set(implementation) != {"kind", "input", "scale", "offset", "output"}
            or implementation.get("kind") != "series_affine"):
        raise ValueError("unsupported implementation descriptor")
    in_schema = request["input_schema"]
    out_schema = request["output_schema"]
    cases = request["test_cases"]
    if not isinstance(cases, list) or not cases or len(cases) > 100:
        raise ValueError("invalid validation case list")
    for index, case in enumerate(cases):
        inputs, expected = case["inputs"], case["expected"]
        _validate_object(inputs, in_schema, f"case {index} inputs")
        _validate_object(expected, out_schema, f"case {index} expected")
        source = inputs[implementation["input"]]
        scale = float(inputs[implementation["scale"]])
        offset = float(inputs[implementation["offset"]])
        if not math.isfinite(scale) or not math.isfinite(offset):
            raise ValueError("scale and offset must be finite")

        # Candidate implementation path: execute only the fixed declarative operation.
        observed_values = [float(value) * scale + offset for value in source["values"]]
        observed = {"$series": True, "values": observed_values,
                    "index": source["index"], "name": implementation["output"]}
        output = {implementation["output"]: observed}
        _validate_object(output, out_schema, f"case {index} output")

        # Check the declared expected result against an independent scalar reference,
        # then compare the operation result to both the reference and expected output.
        reference_values = _decimal_reference(source["values"], scale, offset)
        expected_series = expected[implementation["output"]]
        if (expected_series["index"] != source["index"]
                or expected_series["name"] != implementation["output"]
                or len(expected_series["values"]) != len(reference_values)):
            raise ValueError(f"case {index} expected output metadata does not match")
        if not all(_close(actual, reference) and _close(actual, float(want))
                   for actual, reference, want in zip(
                       observed_values, reference_values, expected_series["values"]
                   )):
            raise ValueError(f"case {index} output failed independent reference check")
    allowed_env = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP"}
    return {"ok": True, "tests_passed": True, "reference_checks_passed": True,
            "pid": os.getpid(), "cases": len(cases),
            "isolated_workdir": os.path.basename(os.getcwd()).startswith("qa-extension-validation-"),
            "reduced_environment": set(os.environ).issubset(allowed_env)}


def main() -> int:
    try:
        request = json.loads(sys.stdin.read())
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON object")
        response = _run(request)
    except Exception as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        return 2
    sys.stdout.write(json.dumps(response, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
