from __future__ import annotations

import pandas as pd
import pytest
import os

from quant_agent.research.experiment_executor import ExecutionContext, ExperimentExecutor
from quant_agent.research.extension_manager import (
    ExtensionRejected, OperationCandidate, OperationExtensionManager, ProcessSandboxRunner, ValidationReport,
)
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry, build_builtin_registry
from quant_agent.schemas.execution import ExperimentPlan


class PassingSandbox:
    """Promotion-gate test double; it is not an isolation boundary."""
    def validate(self, candidate):
        assert candidate.test_cases
        return ValidationReport(True, True, True, ("isolated tests passed", "independent reference passed"))


class FailingSandbox:
    def validate(self, candidate):
        return ValidationReport(True, False, False, ("reference mismatch",))


def candidate(**changes):
    values = dict(
        name="research.series_affine",
        handler=None,
        description="Apply a fixed affine transform to an upstream numeric Series.",
        input_schema={
            "type": "object",
            "properties": {
                "values": {"x-python-type": "series"},
                "scale": {"type": "number"},
                "offset": {"type": "number"},
            },
            "required": ["values", "scale", "offset"],
            "additionalProperties": False,
        },
        output_schema={
            "type": "object", "properties": {"result": {"x-python-type": "series"}},
            "required": ["result"], "additionalProperties": False,
        },
        implementation={"kind": "series_affine", "input": "values", "scale": "scale",
                        "offset": "offset", "output": "result"},
        test_cases=({
            "inputs": {"values": pd.Series([1.0, 2.0]), "scale": 2.0, "offset": 1.0},
            "expected": {"result": pd.Series([3.0, 5.0], name="result")},
        },),
    )
    values.update(changes)
    return OperationCandidate(**values)


def context():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01"] * 4),
        "entity": list("abcd"), "x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0],
    })
    return ExecutionContext(df, "test-ds", ["x"], "y")


def staged(registry=None, sandbox=None, proposal=None):
    registry = registry or OperationRegistry()
    manager = OperationExtensionManager(registry, sandbox or PassingSandbox())
    manager.propose(proposal or candidate())
    return registry, manager


def test_full_lifecycle_executes_custom_operation_between_real_operations_through_refs():
    registry, manager = staged(build_builtin_registry(), sandbox=ProcessSandboxRunner(timeout_seconds=10))
    manager.validate("research.series_affine")
    manager.promote("research.series_affine")
    executor = ExperimentExecutor(registry=registry)
    registry.install_on(executor)
    plan = ExperimentPlan(
        name="Custom operation composition",
        research_question="Can a reviewed custom transform compose with registered operations?",
        dataset_id="test-ds",
        steps=[
            {"step_id": "signal", "operation": "signal.evaluate",
             "inputs": {"expression": {"kind": "feature", "feature": "x"}}},
            {"step_id": "custom", "operation": "research.series_affine",
             "inputs": {"values": {"$ref": "signal.signal"}, "scale": 2.0, "offset": 1.0},
             "depends_on": ["signal"]},
            {"step_id": "check", "operation": "stats.correlation",
             "inputs": {"left": {"$ref": "signal.signal"}, "right": {"$ref": "custom.result"},
                        "method": "pearson"}, "depends_on": ["signal", "custom"]},
        ], output_steps=["custom", "check"],
    )
    result = executor.execute_plan(plan, context())
    assert result.status == "succeeded"
    pd.testing.assert_series_equal(
        result.outputs["custom"]["result"], pd.Series([3.0, 5.0, 7.0, 9.0], name="result")
    )
    assert result.outputs["check"]["correlation"] == pytest.approx(1.0)
    assert result.runtime_lineage["signal"]["signal"]["row_alignment_id"] == (
        result.runtime_lineage["custom"]["result"]["row_alignment_id"]
    )
    correlation_edge = result.runtime_compatibility[
        "signal.evaluate.signal->stats.correlation.left"
    ]
    assert correlation_edge["status"] == "CONFIRMED"


def test_promotion_requires_a_passing_validation_report():
    _, manager = staged(sandbox=FailingSandbox())
    with pytest.raises(ExtensionRejected, match="cannot be trusted"):
        manager.promote("research.series_affine")
    assert manager.staging_names() == ("research.series_affine",)


def test_real_process_runner_isolates_and_independently_checks_reference_outputs():
    report = ProcessSandboxRunner(timeout_seconds=10).validate(candidate())
    assert report.passed
    worker_pid = int(report.details[0].split("pid=", 1)[1])
    assert worker_pid != os.getpid()
    assert "temporary working directory and reduced environment verified" in report.details


def test_real_process_runner_rejects_wrong_expected_output_and_promotion():
    proposal = candidate(test_cases=({
        "inputs": {"values": pd.Series([1.0, 2.0]), "scale": 2.0, "offset": 1.0},
        "expected": {"result": pd.Series([4.0, 5.0], name="result")},
    },))
    registry, manager = staged(proposal=proposal, sandbox=ProcessSandboxRunner(timeout_seconds=10))
    report = manager.validate("research.series_affine")
    assert not report.passed
    with pytest.raises(ExtensionRejected, match="cannot be trusted"):
        manager.promote("research.series_affine")
    assert "research.series_affine" not in registry.names()


def test_real_process_runner_timeout_and_worker_crash_fail_closed():
    timeout_runner = ProcessSandboxRunner(timeout_seconds=0.000001)
    timeout_report = timeout_runner.validate(candidate())
    assert not timeout_report.passed
    assert "timed out" in timeout_report.details[0]

    timeout_registry, timeout_manager = staged(sandbox=timeout_runner)
    failed_report = timeout_manager.validate("research.series_affine")
    assert not failed_report.passed
    with pytest.raises(ExtensionRejected, match="cannot be trusted"):
        timeout_manager.promote("research.series_affine")
    assert timeout_registry.names() == ()

    crashed = ProcessSandboxRunner(timeout_seconds=10)
    crash_report = crashed.validate(candidate(output_schema={
        "type": "object", "properties": {}, "required": [], "additionalProperties": False,
    }))
    assert not crash_report.passed
    assert "worker failed" in crash_report.details[0]


def test_validation_is_required_before_promotion():
    _, manager = staged()
    with pytest.raises(ExtensionRejected, match="cannot be trusted"):
        manager.promote("research.series_affine")


@pytest.mark.parametrize("changes, message", [
    ({"input_schema": {"type": "string"}}, "must declare type='object'"),
    ({"input_schema": {"type": "object", "properties": {"x": {"type": "function"}}}}, "unsupported type"),
    ({"input_schema": {"type": "object", "properties": {"x": {"type": "number", "enum": [1]}}}}, "unsupported property keywords"),
    ({"output_schema": {"type": "object", "properties": {"x": {"x-python-type": "unknown"}}},
      "implementation": {"kind": "series_affine", "input": "values", "scale": "scale", "offset": "offset", "output": "result"}}, "unsupported type"),
    ({"test_cases": ()}, "At least one test case"),
    ({"version": "latest"}, "MAJOR.MINOR.PATCH"),
    ({"test_cases": ("not-a-case",)}, "must be a mapping"),
    ({"implementation": {"kind": "python", "source": "dangerous"}}, "Unsupported implementation kind"),
    ({"implementation": {"kind": "series_affine", "input": "absent", "scale": "scale", "offset": "offset", "output": "result"}}, "must name an x-python-type='series' input"),
    ({"dependencies": ("missing.operation",)}, "dependencies are unsupported"),
    ({"dependencies": None}, "dependencies must be a list"),
])
def test_malformed_definitions_schemas_and_dependencies_are_rejected(changes, message):
    manager = OperationExtensionManager(OperationRegistry(), PassingSandbox())
    with pytest.raises(ExtensionRejected, match=message):
        manager.propose(candidate(**changes))


def test_python_callable_candidates_are_never_promoted():
    def untrusted(context, inputs):
        return {"result": inputs["values"]}
    manager = OperationExtensionManager(OperationRegistry(), PassingSandbox())
    with pytest.raises(ExtensionRejected, match="Python callable candidates are unsupported"):
        manager.propose(candidate(handler=untrusted))


def test_missing_and_wrong_runtime_inputs_are_rejected():
    registry, manager = staged()
    manager.validate("research.series_affine")
    manager.promote("research.series_affine")
    handler = registry.get("research.series_affine").handler
    with pytest.raises(ExtensionRejected, match="missing required keys"):
        handler(context(), {})
    with pytest.raises(ExtensionRejected, match="does not match declared type number"):
        handler(context(), {"values": pd.Series([1.0]), "scale": "2", "offset": 0.0})
    with pytest.raises(ExtensionRejected, match="unknown keys"):
        handler(context(), {"values": pd.Series([1.0]), "scale": 1.0, "offset": 0.0, "extra": 1})


def test_duplicate_ids_and_missing_staged_candidates_are_rejected():
    registry, manager = staged()
    with pytest.raises(ExtensionRejected, match="already exists"):
        manager.propose(candidate())
    with pytest.raises(ExtensionRejected, match="No staged candidate"):
        manager.validate("research.missing")
    manager.validate("research.series_affine")
    manager.promote("research.series_affine")
    other = OperationExtensionManager(registry, PassingSandbox())
    with pytest.raises(ExtensionRejected, match="already exists"):
        other.propose(candidate())


def test_sandbox_report_is_bound_to_staged_candidate_snapshot():
    registry, manager = staged()
    proposal = candidate()
    # Proposal snapshots its content; post-proposal external mutation cannot alter it.
    manager2 = OperationExtensionManager(OperationRegistry(), PassingSandbox())
    manager2.propose(proposal)
    proposal.implementation["kind"] = "python"
    manager2.validate("research.series_affine")
    manager2.promote("research.series_affine")
    assert "research.series_affine" in manager2.trusted_registry.names()
    assert registry.names() == ()


def test_executor_surfaces_custom_operation_failure_with_step_context():
    registry, manager = staged()
    manager.validate("research.series_affine")
    manager.promote("research.series_affine")
    registry.register(OperationDefinition(
        name="research.empty", handler=lambda ctx, inputs: {"other": 1},
        output_keys=frozenset({"other"}),
    ))
    executor = ExperimentExecutor(registry=registry)
    registry.install_on(executor)
    plan = ExperimentPlan(
        name="Error propagation", research_question="Does runtime failure retain its step context?",
        dataset_id="test-ds", steps=[
            {"step_id": "source", "operation": "research.empty", "inputs": {}},
            {"step_id": "custom", "operation": "research.series_affine",
             "inputs": {"values": {"$ref": "source.value"}, "scale": 1.0, "offset": 0.0},
             "depends_on": ["source"]},
        ],
    )
    with pytest.raises(Exception, match="references undeclared output 'value'"):
        executor.execute_plan(plan, context())
