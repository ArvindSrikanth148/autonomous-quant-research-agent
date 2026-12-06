"""Controlled lifecycle for declarative research operations.

Candidates are data-only descriptors; candidate Python is rejected. Validation runs in a
time-limited child process and promotion installs only the package's fixed interpreter.
"""
from __future__ import annotations

import math
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

import pandas as pd

from quant_agent.research.operation_contracts import (
    LineageMode, LineagePolicy, LineageContract, OutputLineageRule, PortContract,
)
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry


JsonSchema = Mapping[str, Any]
CandidateHandler = Callable[[Any, Mapping[str, Any]], Mapping[str, Any]]


class SandboxRunner(Protocol):
    """Runner for validating the supported declarative candidate format."""
    def validate(self, candidate: "OperationCandidate") -> "ValidationReport": ...


@dataclass(frozen=True)
class ValidationReport:
    sandbox_isolated: bool
    tests_passed: bool
    reference_checks_passed: bool
    details: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.sandbox_isolated and self.tests_passed and self.reference_checks_passed


@dataclass(frozen=True)
class OperationCandidate:
    name: str
    # ``handler`` is retained only to give callers an actionable rejection for
    # legacy Python candidates. Promoted operations must use the built-in DSL.
    handler: CandidateHandler | None
    description: str
    input_schema: JsonSchema
    output_schema: JsonSchema
    test_cases: tuple[Mapping[str, Any], ...]
    version: str = "0.1.0"
    author: str = "agent-proposed"
    implementation: Mapping[str, Any] | None = None
    dependencies: tuple[str, ...] = ()

    @property
    def required_inputs(self) -> frozenset[str]:
        return frozenset(self.input_schema.get("required", ()))

    @property
    def properties(self) -> Mapping[str, Any]:
        return self.input_schema.get("properties", {})


class ExtensionRejected(ValueError):
    """An extension failed policy, schema, or validation requirements."""


class OperationExtensionManager:
    """Staging-to-trusted promotion for operations without executor changes.

    JSON-Schema subset supported: object, string, number, integer, boolean, array, and
    pandas DataFrame/Series via ``x-python-type``. Additional properties default to false.
    ``test_cases`` are passed to the configured isolated runner; reference checks must be
    independent of the candidate implementation.
    """

    def __init__(self, trusted_registry: OperationRegistry, sandbox_runner: SandboxRunner | None = None) -> None:
        if sandbox_runner is None:
            sandbox_runner = ProcessSandboxRunner()
        if not callable(getattr(sandbox_runner, "validate", None)):
            raise TypeError("sandbox_runner must implement validate(candidate)")
        self.trusted_registry = trusted_registry
        self.sandbox_runner = sandbox_runner
        self._staging: dict[str, OperationCandidate] = {}
        self._reports: dict[str, tuple[OperationCandidate, ValidationReport]] = {}

    def propose(self, candidate: OperationCandidate) -> None:
        self._validate_candidate(candidate)
        if candidate.name in self.trusted_registry.names() or candidate.name in self._staging:
            raise ExtensionRejected(f"Operation name already exists: {candidate.name!r}")
        # Own an isolated snapshot: mutating the caller's dictionaries after
        # proposal must not alter what was reviewed and validated.
        self._staging[candidate.name] = copy.deepcopy(candidate)

    def validate(self, name: str) -> ValidationReport:
        candidate = self._get_candidate(name)
        try:
            report = self.sandbox_runner.validate(candidate)
        except Exception as exc:
            raise ExtensionRejected(f"Sandbox validation failed: {exc}") from exc
        if not isinstance(report, ValidationReport):
            raise ExtensionRejected("Sandbox runner must return a ValidationReport")
        if any(type(flag) is not bool for flag in (
            report.sandbox_isolated, report.tests_passed, report.reference_checks_passed
        )):
            raise ExtensionRejected("Sandbox report gate values must be booleans")
        self._reports[name] = (candidate, report)
        return report

    def promote(self, name: str) -> None:
        candidate = self._get_candidate(name)
        validated = self._reports.get(name)
        if validated is None or validated[0] is not candidate or not validated[1].passed:
            raise ExtensionRejected("Extension cannot be trusted before isolated tests and independent reference checks pass")
        self._validate_candidate(candidate)
        required = candidate.required_inputs
        props = candidate.properties
        optional = frozenset(props) - required
        output_keys = frozenset(candidate.output_schema.get("properties", {}))

        def guarded_handler(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
            _validate_object(inputs, candidate.input_schema, f"{candidate.name} inputs")
            # This dispatches only to a fixed, reviewed interpreter. Candidate
            # supplied Python is never called in the executor process.
            result = _execute_declarative(candidate.implementation, inputs)
            if not isinstance(result, Mapping):
                raise ExtensionRejected(f"{candidate.name} must return a mapping")
            _validate_object(result, candidate.output_schema, f"{candidate.name} outputs")
            return result

        self.trusted_registry.register(OperationDefinition(
            name=candidate.name,
            handler=guarded_handler,
            required_inputs=required,
            optional_inputs=optional,
            description=candidate.description,
            output_keys=output_keys,
            stable_output_keys=output_keys,
            input_types={
                name: port_type for name, schema in props.items()
                if (port_type := _operation_port_type(schema)) is not None
            },
            output_types={
                name: port_type for name, schema in candidate.output_schema.get("properties", {}).items()
                if (port_type := _operation_port_type(schema)) is not None
            },
            input_roles={
                name: "numeric_series" for name, schema in props.items()
                if schema.get("x-python-type") == "series"
            },
            output_roles={
                name: "numeric_series" for name, schema in candidate.output_schema.get("properties", {}).items()
                if schema.get("x-python-type") == "series"
            },
            input_contracts={
                name: PortContract(
                    "series", "numeric_series",
                    accepted_semantic_roles=(
                        "predictive_signal", "portfolio_returns", "turnover_series",
                        "transaction_cost_series", "daily_ic",
                    ),
                )
                for name, schema in props.items() if schema.get("x-python-type") == "series"
            },
            output_contracts={
                name: PortContract("series", "numeric_series")
                for name, schema in candidate.output_schema.get("properties", {}).items()
                if schema.get("x-python-type") == "series"
            },
            lineage_policy=LineagePolicy(outputs={
                candidate.implementation["output"]: OutputLineageRule(
                    LineageMode.PRESERVE, input_name=candidate.implementation["input"],
                    semantic_role="numeric_series",
                ),
            }),
        ))
        del self._staging[name]
        del self._reports[name]

    def staging_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._staging))

    def _get_candidate(self, name: str) -> OperationCandidate:
        try:
            return self._staging[name]
        except KeyError as exc:
            raise ExtensionRejected(f"No staged candidate named {name!r}") from exc

    def _validate_candidate(self, candidate: OperationCandidate) -> None:
        if not isinstance(candidate, OperationCandidate):
            raise TypeError("candidate must be an OperationCandidate")
        if not isinstance(candidate.name, str) or "." not in candidate.name or len(candidate.name) > 120:
            raise ExtensionRejected("Operation names must be namespaced, e.g. research.custom_metric")
        if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", part) for part in candidate.name.split(".")):
            raise ExtensionRejected("Operation name contains unsupported characters")
        if not isinstance(candidate.description, str) or not candidate.description.strip():
            raise ExtensionRejected("Operation description must be a non-empty string")
        if not isinstance(candidate.version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", candidate.version):
            raise ExtensionRejected("Operation version must use numeric MAJOR.MINOR.PATCH form")
        if not isinstance(candidate.author, str) or not candidate.author.strip():
            raise ExtensionRejected("Operation author must be a non-empty string")
        if candidate.handler is not None:
            raise ExtensionRejected("Python callable candidates are unsupported; use a reviewed declarative implementation")
        if not isinstance(candidate.dependencies, (list, tuple)) or any(
            not isinstance(dependency, str) or not dependency.strip()
            for dependency in candidate.dependencies
        ):
            raise ExtensionRejected("Operation dependencies must be a list of non-empty operation names")
        if candidate.dependencies:
            raise ExtensionRejected("Custom operation dependencies are unsupported; compose dependencies with plan $ref")
        _validate_schema(candidate.input_schema, "input_schema")
        _validate_schema(candidate.output_schema, "output_schema")
        if candidate.input_schema.get("type") != "object" or candidate.output_schema.get("type") != "object":
            raise ExtensionRejected("Input and output schemas must be objects")
        _validate_implementation(candidate.implementation, candidate.input_schema, candidate.output_schema)
        if not isinstance(candidate.test_cases, (list, tuple)) or not candidate.test_cases:
            raise ExtensionRejected("At least one test case is required")
        for index, case in enumerate(candidate.test_cases):
            if not isinstance(case, Mapping):
                raise ExtensionRejected(f"Test case {index} must be a mapping")
            if "inputs" not in case or "expected" not in case:
                raise ExtensionRejected(f"Test case {index} requires inputs and expected reference output")
            _validate_object(case["inputs"], candidate.input_schema, f"test case {index} inputs")
            _validate_object(case["expected"], candidate.output_schema, f"test case {index} expected output")


class ProcessSandboxRunner:
    """Run the fixed declarative validator in a separate, time-limited OS process.

    Candidate Python is not accepted or imported. The child receives only bounded
    JSON data, runs from a temporary working directory with a minimal environment,
    validates outputs against the declared schemas, and checks them against an
    independently calculated Decimal reference.
    """

    MAX_REQUEST_BYTES = 1_000_000

    def __init__(self, timeout_seconds: float = 10.0) -> None:
        if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = float(timeout_seconds)
        self.worker_path = Path(__file__).with_name("extension_validation_worker.py")

    def validate(self, candidate: OperationCandidate) -> ValidationReport:
        try:
            payload = _candidate_worker_payload(candidate)
            request = json.dumps(payload, allow_nan=False, separators=(",", ":"))
            if len(request.encode("utf-8")) > self.MAX_REQUEST_BYTES:
                return ValidationReport(False, False, False, ("validation request exceeds size limit",))
        except Exception as exc:
            return ValidationReport(False, False, False, (f"candidate cannot be serialized: {exc}",))

        env = {key: value for key, value in os.environ.items()
               if key in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP"}}
        try:
            with tempfile.TemporaryDirectory(prefix="qa-extension-validation-") as workdir:
                completed = subprocess.run(
                    [sys.executable, "-I", str(self.worker_path)],
                    input=request,
                    text=True,
                    capture_output=True,
                    timeout=self.timeout_seconds,
                    cwd=workdir,
                    env=env,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            return ValidationReport(False, False, False, ("validation worker timed out and was terminated",))
        except OSError as exc:
            return ValidationReport(False, False, False, (f"validation worker could not start: {exc}",))

        if completed.returncode != 0:
            detail = completed.stderr.strip()[-1000:] or f"worker exited with status {completed.returncode}"
            return ValidationReport(False, False, False, (f"validation worker failed: {detail}",))
        if len(completed.stdout.encode("utf-8")) > 100_000:
            return ValidationReport(False, False, False, ("validation worker response exceeds size limit",))
        try:
            response = json.loads(completed.stdout)
        except (json.JSONDecodeError, TypeError) as exc:
            return ValidationReport(False, False, False, (f"validation worker returned malformed output: {exc}",))
        if not isinstance(response, dict) or response.get("ok") is not True:
            return ValidationReport(False, False, False, ("validation worker rejected candidate",))
        if response.get("pid") == os.getpid():
            return ValidationReport(False, False, False, ("validation did not run in a separate process",))
        if response.get("isolated_workdir") is not True or response.get("reduced_environment") is not True:
            return ValidationReport(False, False, False, ("validation worker isolation checks failed",))
        return ValidationReport(
            sandbox_isolated=True,
            tests_passed=response.get("tests_passed") is True,
            reference_checks_passed=response.get("reference_checks_passed") is True,
            details=(f"isolated worker pid={response['pid']}",
                     "temporary working directory and reduced environment verified",
                     f"validated {response['cases']} cases"),
        )


def _candidate_worker_payload(candidate: OperationCandidate) -> dict[str, Any]:
    """Convert only the supported test fixtures into a bounded JSON protocol."""
    def encode(value: Any) -> Any:
        if isinstance(value, pd.Series):
            numeric = pd.to_numeric(value, errors="raise").astype(float)
            if len(numeric) > 10_000 or not numeric.map(math.isfinite).all():
                raise ValueError("test Series must contain at most 10000 finite numeric values")
            return {"$series": True, "values": numeric.tolist(),
                    "index": [_json_scalar(item) for item in value.index.tolist()],
                    "name": _json_scalar(value.name)}
        if isinstance(value, Mapping):
            return {str(key): encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return _json_scalar(value)

    if len(candidate.test_cases) > 100:
        raise ValueError("at most 100 validation cases are supported")
    return {
        "implementation": dict(candidate.implementation or {}),
        "input_schema": candidate.input_schema,
        "output_schema": candidate.output_schema,
        "test_cases": [
            {"inputs": encode(case["inputs"]), "expected": encode(case["expected"])}
            for case in candidate.test_cases
        ],
    }


def _operation_port_type(schema: Mapping[str, Any]) -> str | None:
    """Project supported extension schema types without guessing array structure."""
    python_type = schema.get("x-python-type")
    if python_type in {"dataframe", "series"}:
        return python_type
    schema_type = schema.get("type")
    if schema_type == "object":
        return "mapping"
    if schema_type in {"string", "number", "integer", "boolean"}:
        return "scalar"
    return None


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise ValueError(f"unsupported validation fixture scalar: {type(value).__name__}")


def _validate_implementation(implementation: Mapping[str, Any] | None, input_schema: JsonSchema,
                             output_schema: JsonSchema) -> None:
    """Accept only the deliberately small, non-code series affine operation form."""
    if isinstance(implementation, Mapping) and implementation.get("kind") != "series_affine":
        raise ExtensionRejected("Unsupported implementation kind; only series_affine is supported")
    if not isinstance(implementation, Mapping) or set(implementation) != {
        "kind", "input", "scale", "offset", "output"
    }:
        raise ExtensionRejected("implementation must use the supported series_affine form")
    if implementation.get("kind") != "series_affine":
        raise ExtensionRejected("Unsupported implementation kind; only series_affine is supported")
    names = [implementation[key] for key in ("input", "scale", "offset", "output")]
    if any(not isinstance(name, str) or not name for name in names) or len(names) != len(set(names)):
        raise ExtensionRejected("implementation field names must be distinct non-empty strings")
    input_props = input_schema.get("properties", {})
    output_props = output_schema.get("properties", {})
    source, scale, offset, target = names
    if source not in input_props or input_props[source].get("x-python-type") != "series":
        raise ExtensionRejected("series_affine input must name an x-python-type='series' input")
    for key in (scale, offset):
        if key not in input_props or input_props[key].get("type") not in {"number", "integer"}:
            raise ExtensionRejected("series_affine scale and offset must name numeric inputs")
    if target not in output_props or output_props[target].get("x-python-type") != "series":
        raise ExtensionRejected("series_affine output must name an x-python-type='series' output")


def _execute_declarative(implementation: Mapping[str, Any] | None,
                         inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    # Revalidate on invocation so registry use cannot bypass promotion checks.
    if implementation is None or implementation.get("kind") != "series_affine":
        raise ExtensionRejected("Unsupported declarative implementation")
    source = inputs[implementation["input"]]
    if not isinstance(source, pd.Series):
        raise ExtensionRejected("series_affine input must resolve to a pandas Series")
    values = pd.to_numeric(source, errors="raise").astype(float)
    result = values * float(inputs[implementation["scale"]]) + float(inputs[implementation["offset"]])
    result.name = implementation["output"]
    return {implementation["output"]: result}


def _validate_schema(schema: JsonSchema, label: str) -> None:
    if not isinstance(schema, Mapping) or schema.get("type") != "object":
        raise ExtensionRejected(f"{label} must declare type='object'")
    properties = schema.get("properties")
    required = schema.get("required", [])
    if not isinstance(properties, Mapping) or not properties:
        raise ExtensionRejected(f"{label}.properties must be a non-empty mapping")
    if not isinstance(required, (list, tuple)) or any(not isinstance(key, str) for key in required):
        raise ExtensionRejected(f"{label}.required must refer to declared properties")
    if len(required) != len(set(required)) or not set(required).issubset(properties):
        raise ExtensionRejected(f"{label}.required must contain unique property names")
    if set(schema) - {"type", "properties", "required", "additionalProperties"}:
        raise ExtensionRejected(f"{label} contains unsupported schema keywords")
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        raise ExtensionRejected(f"{label}.additionalProperties must be boolean")
    for name, prop in properties.items():
        if not isinstance(name, str) or not isinstance(prop, Mapping):
            raise ExtensionRejected(f"{label} contains an invalid property definition")
        if set(prop) - {"type", "x-python-type", "description"}:
            raise ExtensionRejected(f"{label}.{name} contains unsupported property keywords")
        if prop.get("type") not in {"string", "number", "integer", "boolean", "array", "object"} and prop.get("x-python-type") not in {"dataframe", "series"}:
            raise ExtensionRejected(f"{label}.{name} has an unsupported type")
        if "type" in prop and prop["type"] not in {"string", "number", "integer", "boolean", "array", "object"}:
            raise ExtensionRejected(f"{label}.{name} has an unsupported type")
        if "x-python-type" in prop and prop["x-python-type"] not in {"dataframe", "series"}:
            raise ExtensionRejected(f"{label}.{name} has an unsupported x-python-type")
        if "type" not in prop and "x-python-type" not in prop:
            raise ExtensionRejected(f"{label}.{name} must declare type or x-python-type")


def _validate_object(value: Any, schema: JsonSchema, label: str) -> None:
    if not isinstance(value, Mapping):
        raise ExtensionRejected(f"{label} must be a mapping")
    props = schema["properties"]
    required = set(schema.get("required", ()))
    missing = required - set(value)
    if missing:
        raise ExtensionRejected(f"{label} missing required keys: {sorted(missing)}")
    if schema.get("additionalProperties", False) is False:
        unknown = set(value) - set(props)
        if unknown:
            raise ExtensionRejected(f"{label} has unknown keys: {sorted(unknown)}")
    for key, item in value.items():
        if key not in props:
            continue
        prop = props[key]
        pytype = prop.get("x-python-type")
        expected = prop.get("type")
        valid = True
        if pytype == "dataframe": valid = isinstance(item, pd.DataFrame)
        elif pytype == "series": valid = isinstance(item, pd.Series)
        elif expected == "string": valid = isinstance(item, str)
        elif expected == "boolean": valid = isinstance(item, bool)
        elif expected == "integer": valid = isinstance(item, int) and not isinstance(item, bool)
        elif expected == "number": valid = isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(float(item))
        elif expected == "array": valid = isinstance(item, (list, tuple))
        elif expected == "object": valid = isinstance(item, Mapping)
        if not valid:
            raise ExtensionRejected(f"{label}.{key} does not match declared type {pytype or expected}")
