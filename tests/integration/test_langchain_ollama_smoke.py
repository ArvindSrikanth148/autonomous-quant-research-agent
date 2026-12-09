from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pandas as pd
import pytest

pytest.importorskip("langchain_ollama")
from langchain_ollama import ChatOllama

from quant_agent.research.adaptive_research_graph import (
    _plan_signature,
    build_adaptive_research_graph,
    sqlite_checkpointer,
)
from quant_agent.research.dynamic_plan_composer import DynamicPlanComposer
from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.langchain_capabilities import create_research_capability_tool
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry
from quant_agent.research.plan_generator import PlanGenerator
from quant_agent.research.plan_validator import validate_plan
from quant_agent.research.research_lifecycle import ResearchLifecycle, ResearchSessionStore
from quant_agent.research.research_request_service import ResearchRequestService
from quant_agent.schemas.execution import ExperimentPlan
from quant_agent.schemas.research_records import (
    DatasetReference,
    HypothesisRecord,
    ResearchSessionRecord,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_OLLAMA_SMOKE") != "1",
        reason="set RUN_OLLAMA_SMOKE=1 to run live local Ollama integration tests",
    ),
]


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
REQUEST_TIMEOUT_SECONDS = 1800


def _chat_model(*, num_predict: int = 512, num_ctx: int = 4096,
                reasoning: bool | None = None, num_gpu: int | None = None) -> ChatOllama:
    if reasoning is None:
        reasoning = MODEL_NAME != "qwen3:4b"
    return ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_HOST,
        temperature=0,
        seed=42,
        reasoning=reasoning,
        num_predict=num_predict,
        num_ctx=num_ctx,
        keep_alive="5m",
        client_kwargs={"timeout": REQUEST_TIMEOUT_SECONDS},
        **({"num_gpu": num_gpu} if num_gpu is not None else {}),
    )


def test_ollama_generates_a_valid_synthetic_experiment_plan() -> None:
    plan = PlanGenerator(_chat_model()).generate(
        objective=(
            "Draft a minimal one-step plan for a synthetic smoke-test dataset. "
            "Use operation ID smoke.echo and empty inputs. Do not execute it."
        ),
        context=(
            "Synthetic-only context: dataset_id synthetic-smoke-dataset; one harmless "
            "echo capability; no real market data or financial decision."
        ),
    )

    assert isinstance(plan, ExperimentPlan)
    assert plan.name
    assert plan.research_question
    assert plan.dataset_id
    assert len(plan.steps) >= 1
    assert any(step.operation == "smoke.echo" for step in plan.steps)
    assert ExperimentPlan.model_validate(plan.model_dump()) == plan


def test_ollama_requests_and_invokes_only_the_discovery_tool() -> None:
    handler_calls: list[tuple[Any, Any]] = []

    def sentinel_handler(context: Any, inputs: Any) -> dict[str, Any]:
        handler_calls.append((context, inputs))
        raise AssertionError("the discovery smoke test must never execute an operation")

    registry = OperationRegistry()
    registry.register(
        OperationDefinition(
            name="smoke.readonly_probe",
            handler=sentinel_handler,
            required_inputs=frozenset({"dataset"}),
            description="A synthetic read-only discovery probe.",
            output_keys=frozenset({"summary"}),
            input_types={"dataset": "dataframe"},
            output_types={"summary": "mapping"},
        )
    )
    discovery_tool = create_research_capability_tool(registry)
    model_with_tool = _chat_model().bind_tools(
        [discovery_tool], tool_choice=discovery_tool.name
    )

    response = model_with_tool.invoke(
        "Discover the available research capabilities. Call the discovery tool only; "
        "do not execute or propose execution of any research operation."
    )

    assert response.tool_calls, f"The model did not request a tool call: {response!r}"
    requested_call = next(
        (call for call in response.tool_calls if call["name"] == discovery_tool.name),
        None,
    )
    assert requested_call is not None, response.tool_calls
    discovered = discovery_tool.invoke(requested_call["args"])

    assert discovered == [
        {
            "name": "smoke.readonly_probe",
            "description": "A synthetic read-only discovery probe.",
            "required_inputs": ["dataset"],
            "optional_inputs": [],
            "input_types": {"dataset": "dataframe"},
            "output_keys": ["summary"],
            "output_types": {"summary": "mapping"},
            "input_roles": {},
            "output_roles": {},
            "allow_dynamic_output_keys": False,
            "compatible_producers": {"dataset": []},
            "type_only_matches_not_semantically_verified": {},
        }
    ]
    assert handler_calls == []


def test_ollama_composes_and_validates_a_synthetic_two_step_workflow() -> None:
    handler_calls: list[str] = []

    def signal_handler(_context: Any, _inputs: Any) -> dict[str, Any]:
        handler_calls.append("signal")
        raise AssertionError("the composition smoke test must not execute operations")

    def measure_handler(_context: Any, _inputs: Any) -> dict[str, Any]:
        handler_calls.append("measure")
        raise AssertionError("the composition smoke test must not execute operations")

    registry = OperationRegistry()
    registry.register(
        OperationDefinition(
            name="smoke.make_signal",
            handler=signal_handler,
            description="Create a signal from the named feature in the execution dataset context.",
            required_inputs=frozenset({"feature_column"}),
            output_keys=frozenset({"signal"}),
            output_types={"signal": "series"},
        )
    )
    registry.register(
        OperationDefinition(
            name="smoke.measure_signal",
            handler=measure_handler,
            description="Summarize a signal produced by an earlier step.",
            required_inputs=frozenset({"signal"}),
            output_keys=frozenset({"summary"}),
            input_types={"signal": "series"},
            output_types={"summary": "mapping"},
        )
    )
    dataset = pd.DataFrame({"synthetic_feature": [0.1, 0.2, 0.3], "synthetic_target": [1, 0, 1]})
    composer = DynamicPlanComposer(_chat_model(num_predict=900), registry)

    plan = composer.compose(
        objective=(
            "Create a two-step workflow: first use smoke.make_signal with the synthetic dataset "
            "feature_column synthetic_feature; then summarize its signal with "
            "smoke.measure_signal. The second step must depend_on the first step and its signal "
                "input must be a $ref object with key $ref and value "
                "first_step_id.signal, replacing "
            "first_step_id with the actual step_id. Do not use a bare step ID as a $ref. "
            "Set dataset_id to synthetic-composition-smoke exactly. The dataset is supplied "
            "externally, not as a plan step, so do not reference the dataset."
        ),
        context="Use only the supplied synthetic table; this is plan composition, not execution.",
        dataset=dataset,
        feature_columns=["synthetic_feature"],
        dataset_id="synthetic-composition-smoke",
    )

    assert plan.dataset_id == "synthetic-composition-smoke"
    assert [step.operation for step in plan.steps] == [
        "smoke.make_signal",
        "smoke.measure_signal",
    ]
    first_step, second_step = plan.steps
    assert second_step.depends_on == [first_step.step_id]
    assert second_step.inputs["signal"] == {"$ref": f"{first_step.step_id}.signal"}
    validate_plan(
        plan,
        registry,
        dataset=dataset,
        feature_columns=["synthetic_feature"],
    )
    assert handler_calls == []


def _synthetic_reversal_panel() -> pd.DataFrame:
    """Known signal/forward-return relation; never represents historical market data."""
    import numpy as np

    rng = np.random.default_rng(20261102)
    dates = pd.bdate_range("2020-01-01", periods=90)
    entities = [f"SYNTH{index:02d}" for index in range(24)]
    prior_returns = rng.normal(0.0, 0.02, size=(len(dates), len(entities)))
    reversal_signal = -prior_returns
    forward_returns = 0.65 * reversal_signal + rng.normal(
        0.0, 0.018, size=prior_returns.shape
    )
    return pd.DataFrame(
        [
            {
                "timestamp": date,
                "entity": entity,
                "reversal_signal": reversal_signal[date_index, entity_index],
                "prior_return": prior_returns[date_index, entity_index],
                "future_return": forward_returns[date_index, entity_index],
                "sector": "A" if entity_index < len(entities) // 2 else "B",
            }
            for date_index, date in enumerate(dates)
            for entity_index, entity in enumerate(entities)
        ]
    )


def test_ollama_completes_adaptive_full_registry_synthetic_investigation(tmp_path) -> None:
    """Live acceptance run: the model chooses plans and decisions from persisted evidence."""
    from quant_agent.research.adaptive_research_graph import build_adaptive_research_graph
    from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
    from quant_agent.research.research_lifecycle import ResearchLifecycle, ResearchSessionStore
    from quant_agent.research.research_request_service import ResearchRequestService
    from quant_agent.research.research_tracing import build_research_trace_config
    from quant_agent.schemas.research_records import (
        DatasetReference,
        HypothesisRecord,
        ResearchSessionRecord,
    )

    objective = (
        "Investigate whether short-term reversal in Indian equities predicts future returns. "
        "Evaluate predictive strength, robustness, falsification, and economic viability where "
        "supported by the available operations and data."
    )
    dataset_id = "synthetic-indian-equity-like-reversal-20261102"
    dataset = _synthetic_reversal_panel()
    execution_context = ExecutionContext(
        dataset=dataset,
        dataset_id=dataset_id,
        feature_columns=["reversal_signal", "prior_return"],
        target_column="future_return",
        timestamp_column="timestamp",
        entity_column="entity",
        metadata={"synthetic": True, "seed": 20261102},
    )
    session_id = f"live-reversal-{uuid4().hex}"
    initial_hypothesis = HypothesisRecord(
        hypothesis_id=f"hypothesis-{uuid4().hex}",
        statement=(
            "Across the synthetic Indian-equity-like universe, securities with lower prior "
            "returns will have higher next-period returns."
        ),
        status="testing",
        economic_mechanism=(
            "Short-horizon overreaction may partially reverse as prices adjust after temporary "
            "order-flow pressure."
        ),
        prediction="A larger reversal_signal should associate positively with future_return.",
        assumptions=[
            "The synthetic signal is available before the next-period return.",
            "The generated panel is not a sample of actual listed Indian securities.",
        ],
        falsification_criteria=[
            "No positive cross-sectional association or unstable placebo results would weaken the claim."
        ],
        horizon="one generated observation period",
        universe="24 deterministic synthetic entities",
    )
    now = datetime.now(UTC)
    executor = build_default_executor()
    store = ResearchSessionStore(tmp_path / "research.sqlite", tmp_path / "artifacts")
    lifecycle = ResearchLifecycle(store, executor)
    lifecycle.initialize(
        ResearchSessionRecord(
            research_session_id=session_id,
            objective=objective,
            dataset_references=[
                DatasetReference(
                    dataset_id=dataset_id,
                    metadata={"synthetic": True, "seed": 20261102},
                    quality_assessment_status="assessed",
                    quality_findings=[
                        "Deterministic generator defines a known positive reversal relation.",
                        "The panel is synthetic and is not evidence about actual Indian equities.",
                    ],
                    provenance_status="verified",
                    provenance_note="Generated locally with NumPy seed 20261102 for this test.",
                )
            ],
            hypotheses=[initial_hypothesis],
            assumptions=["All records and outcomes in this run are synthetic."],
            uncertainties=[],
            limitations=[
                "No real-market point-in-time universe or execution-cost data are present."
            ],
            unresolved_questions=[],
            remaining_execution_budget=5,
            stopping_conditions=[
                "Stop when the model considers the evidence sufficient, inconclusive, or budget is exhausted."
            ],
            created_at=now,
            updated_at=now,
        )
    )
    model = _chat_model(num_predict=1200, reasoning=MODEL_NAME != "qwen3:4b")
    service = ResearchRequestService(
        lifecycle, model, planning_mode="intent_compiler", max_intent_tool_calls=8,
        max_source_clarifications=1,
    )
    graph = build_adaptive_research_graph(service, model)
    request = {
        "session_id": session_id,
        "objective": objective,
        "context": (
            "Use this deterministic synthetic panel only. reversal_signal is the negative of "
            "the prior generated period return, and future_return was generated with a positive "
            "coefficient on that signal plus seeded noise. Discover relevant trusted operations "
            "and treat the main empirical question as whether the signal and next-period returns "
            "have a cross-sectional association; choose robustness and falsification analyses "
            "based on persisted results. Independently choose analyses from discovered contracts; "
            "do not assume an operation sequence. "
            "Do not assume any experiment sequence; do not claim conclusions about real markets. "
            "Assess transaction costs only if the available panel/operations support an honest estimate."
        ),
        "hypothesis_ids": [initial_hypothesis.hypothesis_id],
        "assumptions": initial_hypothesis.assumptions,
        "max_iterations": 5,
    }
    thread_id = f"live-adaptive-{uuid4().hex}"
    with sqlite_checkpointer(tmp_path / "graph_checkpoints.sqlite") as checkpointer:
        graph = build_adaptive_research_graph(
            service,
            model,
            checkpointer=checkpointer,
        )
        result = graph.invoke(
            request,
            {
                **build_research_trace_config(
                    session_id=session_id,
                    objective=objective,
                    dataset_id=dataset_id,
                    hypothesis_ids=[initial_hypothesis.hypothesis_id],
                    remaining_budget=5,
                ),
                "configurable": {"thread_id": thread_id},
            },
            context={"execution_context": execution_context},
        )

    session = lifecycle.validate_session(session_id)
    trace = {
        "status": result.get("status"),
        "stopping_reason": session.stopping_reason,
        "remaining_execution_budget": session.remaining_execution_budget,
        "initial_hypothesis": session.hypotheses[0].model_dump(mode="json"),
        "hypotheses": [item.model_dump(mode="json") for item in session.hypotheses],
        "experiments": [
            {
                "experiment_id": item.experiment_id,
                "hypothesis_ids": item.hypothesis_ids,
                "objective": item.objective,
                "plan": item.plan.model_dump(mode="json"),
                "trusted_operation_ids": item.trusted_operation_ids,
                "planning_trace": item.planning_trace,
                "execution_status": item.execution_status,
                "metrics": item.metrics,
                "outputs": item.outputs,
                "evidence_ids": item.evidence_ids,
            }
            for item in session.experiments
        ],
        "evidence": [item.model_dump(mode="json") for item in session.evidence],
        "decisions": [
            {
                "iteration": item.graph_iteration,
                "decision": item.decision,
                "rationale": item.rationale,
                "active_hypothesis_ids": item.active_hypothesis_ids,
                "evidence_ids": item.evidence_ids,
                "evidence_assessments": [a.model_dump(mode="json") for a in item.evidence_assessments],
                "context_snapshot": item.context_snapshot,
                "interpretation_payload": item.interpretation_payload,
            }
            for item in session.decisions
            if item.origin == "interpretation"
        ],
        "last_interpretation_attempts": json.loads(
            result.get("interpretation_attempts_json", "[]")
        ),
        "final_synthesis_trace": json.loads(
            result.get("final_synthesis_trace_json", "{}")
        ),
        "actions": [item.model_dump(mode="json") for item in session.actions],
        "final_report": session.final_report.model_dump(mode="json")
        if session.final_report else None,
    }
    trace_path = tmp_path / "adaptive_research_trace.json"
    trace_path.write_text(
        json.dumps(trace, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"ADAPTIVE_RESEARCH_TRACE_PATH={trace_path}")
    print(
        "ADAPTIVE_RESEARCH_SUMMARY="
        + json.dumps(
            {
                "status": trace["status"],
                "stopping_reason": trace["stopping_reason"],
                "experiment_count": len(trace["experiments"]),
                "hypothesis_count": len(trace["hypotheses"]),
                "operation_ids_by_experiment": [x["trusted_operation_ids"] for x in trace["experiments"]],
                "metrics_by_experiment": [x["metrics"] for x in trace["experiments"]],
                "interpretations": [
                    {
                        "decision": x["decision"],
                        "rationale": x["rationale"],
                        "assessments": x["evidence_assessments"],
                    }
                    for x in trace["decisions"]
                ],
                "final_report": trace["final_report"],
            },
            ensure_ascii=False,
        )
    )

    assert result.get("status") in {"completed", "stopped"}, result
    assert session.final_report is not None
    assert len(session.experiments) >= 2, "model stopped before a multi-experiment investigation"
    assert len(session.experiments) <= 5
    assert len({_plan_signature(item.plan, execution_context) for item in session.experiments}) == len(
        session.experiments
    ), "the model repeated an equivalent experiment"
    first_operations = set(session.experiments[0].trusted_operation_ids)
    assert any(
        set(item.trusted_operation_ids) != first_operations
        for item in session.experiments[1:]
    ), "follow-up experiments did not choose a materially different operation combination"
    assert all(item.execution_status in {"succeeded", "partial"} for item in session.experiments)
    assert all(item.planning_trace.get("discovery", {}).get("available_operation_count") == 68
               for item in session.experiments)
    assert all(item.planning_trace.get("proposal_attempts") for item in session.experiments)
    assert len(session.decisions) >= len(session.experiments) + 1
    assert all(
        decision.evidence_assessments
        and set(decision.evidence_ids).issubset({item.evidence_id for item in session.evidence})
        for decision in session.decisions
        if decision.origin == "interpretation"
    )
    assert any(
        not any("Final model synthesis unavailable" in item for item in trace["final_report"]["limitations"])
        for _ in [0]
    ), "final report fell back because live structured synthesis failed"
    for previous, following in zip(session.experiments, session.experiments[1:]):
        previous_evidence_ids = set(previous.evidence_ids)
        assert any(
            evidence_id in following.planning_trace["planning_context"]
            for evidence_id in previous_evidence_ids
        ), "follow-up planner context omitted the prior experiment's evidence"


def test_ollama_tool_assisted_intent_compiles_against_full_registry(tmp_path) -> None:
    """Live planner compiles an intent and executes only the validated trusted DAG."""
    from quant_agent.research.intent_compiler import CompilerContext, compile_research_intent
    from quant_agent.research.intent_planner import ToolAssistedIntentPlanner

    dataset = _synthetic_reversal_panel()
    execution_context = ExecutionContext(
        dataset=dataset, dataset_id="synthetic-tool-planner", feature_columns=["reversal_signal"],
        target_column="future_return", timestamp_column="timestamp", entity_column="entity",
    )
    executor = build_default_executor()
    registry = executor._operation_registry
    assert registry is not None and len(registry.names()) == 68
    planner = ToolAssistedIntentPlanner(
        _chat_model(num_predict=1200, num_ctx=2048,
                    reasoning=MODEL_NAME != "qwen3:4b"), max_tool_calls=8,
        max_model_invocations=10, max_tool_response_bytes=30_000,
        max_duration_seconds=600, max_structured_repairs=1,
    )
    try:
        result = planner.plan(
            objective=(
                "Investigate whether the synthetic short-term reversal signal predicts next-period "
                "returns. Measure the association and consider a within-date randomization test "
                "if inferential evidence is needed."
            ),
            context=(
                "Only deterministic synthetic observations are available. reversal_signal and "
                "future_return are present; this is not evidence about real securities."
            ),
            registry=registry, execution_context=execution_context,
        )
    except Exception as exc:
        failure_trace = getattr(exc, "planning_trace", {})
        failure_path = tmp_path / "tool_assisted_intent_trace.json"
        failure_path.write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}",
                                           "planning_trace": failure_trace}, indent=2,
                                          ensure_ascii=False, default=str), encoding="utf-8")
        print(f"TOOL_ASSISTED_INTENT_TRACE_PATH={failure_path}")
        raise
    compilation = compile_research_intent(
        result.intent, registry, CompilerContext.from_execution_context(execution_context)
    )
    trace = {"intent": result.intent.model_dump(mode="json"),
             "planning_trace": result.trace, "compilation": compilation.model_dump()}
    trace_path = tmp_path / "tool_assisted_intent_trace.json"
    trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"TOOL_ASSISTED_INTENT_TRACE_PATH={trace_path}")
    assert compilation.status.value == "COMPILABLE", json.dumps(trace, indent=2, default=str)
    assert compilation.plan is not None
    session_id = f"live-intent-{uuid4().hex}"
    hypothesis = HypothesisRecord(
        hypothesis_id=f"hypothesis-{uuid4().hex}",
        statement="The synthetic reversal feature is associated with the synthetic future-return target.",
        status="testing",
    )
    session = ResearchSessionRecord(
        research_session_id=session_id,
        objective="Measure a synthetic reversal signal's relationship to its synthetic target.",
        dataset_references=[DatasetReference(
            dataset_id=execution_context.dataset_id,
            quality_assessment_status="not_assessed", quality_findings=[], provenance_status="unknown",
        )],
        hypotheses=[hypothesis],
        assumptions=["The fixture is deterministic and synthetic."],
        uncertainties=[], limitations=["Synthetic results do not describe actual securities."],
        unresolved_questions=[], remaining_execution_budget=2,
        stopping_conditions=["Stop after the bounded demonstration experiment."], stopping_rules=[],
        created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
    )
    lifecycle = ResearchLifecycle(ResearchSessionStore(tmp_path / "intent-live.sqlite", tmp_path / "artifacts"), executor)
    lifecycle.initialize(session)
    persisted = lifecycle.execute(
        session_id, compilation.plan, execution_context,
        hypothesis_ids=[hypothesis.hypothesis_id], objective=session.objective,
        planning_trace=result.trace,
    )
    trace["persisted_session"] = {
        "experiment_ids": [item.experiment_id for item in persisted.experiments],
        "evidence_ids": [item.evidence_id for item in persisted.evidence],
        "experiment_statuses": [item.execution_status for item in persisted.experiments],
        "trusted_operation_ids": persisted.experiments[-1].trusted_operation_ids,
        "metrics": persisted.experiments[-1].metrics,
        "evidence": [{
            "evidence_id": item.evidence_id, "evidence_type": item.evidence_type,
            "result": item.result, "metrics": item.metrics, "stance": item.stance,
        } for item in persisted.evidence],
    }
    trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    assert persisted.experiments[-1].execution_status == "succeeded"
    assert persisted.evidence, "trusted execution did not persist quantitative evidence"
    assert set(persisted.experiments[-1].evidence_ids) == {item.evidence_id for item in persisted.evidence}
