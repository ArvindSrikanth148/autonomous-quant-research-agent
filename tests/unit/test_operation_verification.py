from __future__ import annotations

import pandas as pd

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.experiment_executor import ExecutionContext
from quant_agent.research.intent_compiler import CompilerContext
from quant_agent.research.operation_verification import verify_research_operations
from quant_agent.research.research_feasibility import assess_research_feasibility
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry
from quant_agent.schemas.research_intent import ResearchPlanIntent


def _context() -> CompilerContext:
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=8),
        "entity": [f"S{i % 2}" for i in range(8)],
        "feature": [float(i) for i in range(8)],
        "target": [float(i + 1) for i in range(8)],
    })
    return CompilerContext.from_execution_context(ExecutionContext(
        dataset=frame, dataset_id="verify-dataset", feature_columns=["feature"],
        target_column="target", timestamp_column="timestamp", entity_column="entity",
    ))


def test_verifier_rejects_unknown_ids_parameters_and_source_parameter_confusion():
    registry = build_composable_registry()
    unknown = verify_research_operations({"operations": [{"alias": "x", "operation_id": "invented.op"}]}, registry, _context())
    assert unknown.status == "INVALID"
    assert unknown.diagnostics[0]["code"] == "UNKNOWN_OPERATION"

    bad_parameter = verify_research_operations({"operations": [{
        "alias": "sig", "operation_id": "signal.evaluate",
        "parameters": {"not_an_input": 2},
    }]}, registry, _context())
    assert bad_parameter.status == "INVALID"
    assert any(item["code"] == "UNKNOWN_INPUT" for item in bad_parameter.diagnostics)

    wrong_type = verify_research_operations({"operations": [{
        "alias": "sig", "operation_id": "signal.evaluate",
        "parameters": {"expression": "feature"},
    }]}, registry, _context())
    assert wrong_type.status == "INVALID"
    assert any(item["code"] == "INVALID_PARAMETER" for item in wrong_type.diagnostics)


def test_verifier_distinguishes_missing_source_and_unconfirmed_compatibility():
    registry = build_composable_registry()
    missing = verify_research_operations({"operations": [{
        "alias": "perm", "operation_id": "stats.permutation_test",
        "parameters": {"n_permutations": 100},
    }]}, registry, _context())
    assert missing.status == "INCOMPLETE"
    assert any(item["code"] == "MISSING_REQUIRED_INPUT" for item in missing.diagnostics)

    potential = verify_research_operations({"operations": [
        {"alias": "sig", "operation_id": "signal.evaluate", "parameters": {
            "expression": {"kind": "feature", "feature": "feature"},
        }},
        {"alias": "perm", "operation_id": "stats.permutation_test",
         "parameters": {"n_permutations": 100}, "sources": {
             "signal": {"kind": "operation_output", "operation": "sig", "output": "signal"},
         }},
    ]}, registry, _context())
    assert potential.status in {"VALID", "INSUFFICIENT_EVIDENCE"}


def test_complete_intent_is_compiled_without_invoking_any_handler():
    called = []
    registry = OperationRegistry()
    registry.register(OperationDefinition(
        "custom.metric", lambda context, inputs: called.append(inputs) or {"value": 1},
        required_inputs=frozenset({"scale"}), input_types={"scale": "scalar"},
        output_keys=frozenset({"value"}), stable_output_keys=frozenset({"value"}),
        output_types={"value": "scalar"}, description="Calculate a fixed metric.",
    ))
    intent = ResearchPlanIntent.model_validate({
        "research_question": "What does the fixed scale metric return?",
        "operations": [{"alias": "metric", "operation_id": "custom.metric", "parameters": {"scale": 2}}],
        "requested_outputs": [{"operation_alias": "metric", "output_key": "value", "description": "metric value"}],
    })
    result = verify_research_operations(intent, registry, _context())
    assert result.status == "VALID"
    assert result.compilation is not None and result.compilation.plan is not None
    assert called == []


def test_feasibility_distinguishes_missing_data_and_registered_capability_candidates():
    registry = build_composable_registry()
    context = _context()
    possible = assess_research_feasibility(
        research_question="Assess feature association with returns", context=context,
        registry=registry, required_data=["feature"],
    )
    assert possible.status == "POTENTIALLY_FEASIBLE"
    assert possible.capability_candidates

    infeasible = assess_research_feasibility(
        research_question="Assess feature association", context=context,
        registry=registry, required_data=["missing_price"],
    )
    assert infeasible.status == "INFEASIBLE"

    unsupported = assess_research_feasibility(
        research_question="Do not retrieve by question alone", context=context,
        registry=registry, required_capabilities=["quantum_oracle.unregistered"],
    )
    assert unsupported.status == "UNSUPPORTED"
