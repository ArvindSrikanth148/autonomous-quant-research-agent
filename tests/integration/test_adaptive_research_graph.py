from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError
from langgraph.checkpoint.memory import InMemorySaver

from quant_agent.research.adaptive_research_graph import (
    ResearchInterpretation,
    _reconcile_action_outcome,
    build_adaptive_research_graph,
    sqlite_checkpointer,
)
from quant_agent.research.experiment_executor import (
    ExecutionContext,
    ExperimentExecutor,
    build_default_executor,
)
from quant_agent.research.operation_registry import OperationDefinition
from quant_agent.research.research_lifecycle import (
    ResearchLifecycle,
    ResearchSessionStore,
)
from quant_agent.research.research_request_service import ResearchRequestService
from quant_agent.schemas.execution import ExperimentPlan
from quant_agent.schemas.research_records import (
    DatasetReference,
    EvidenceRecord,
    ExperimentRecord,
    HypothesisRecord,
    ReproducibilityRecord,
    ResearchActionRecord,
    ResearchDecisionRecord,
    ResearchSessionRecord,
    StoppingRule,
)

DATASET_ID = "graph-synthetic-panel"
HYPOTHESIS_ID = "graph-hypothesis"


def _dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4),
            "entity": ["A", "A", "B", "B"],
            "feature": [1.0, 2.0, 3.0, 4.0],
            "target": [0.1, 0.2, 0.3, 0.4],
        }
    )


def _execution_context(frame: pd.DataFrame | None = None) -> ExecutionContext:
    return ExecutionContext(
        dataset=frame if frame is not None else _dataset(),
        dataset_id=DATASET_ID,
        feature_columns=["feature"],
        target_column="target",
    )


def _session(
    session_id: str,
    *,
    budget: int = 4,
    stopping_rules: list[StoppingRule] | None = None,
) -> ResearchSessionRecord:
    now = datetime.now(UTC)
    return ResearchSessionRecord(
        research_session_id=session_id,
        objective="Investigate a synthetic feature and its target association.",
        dataset_references=[
            DatasetReference(
                dataset_id=DATASET_ID,
                quality_assessment_status="not_assessed",
                quality_findings=[],
                provenance_status="unknown",
            )
        ],
        hypotheses=[
            HypothesisRecord(
                hypothesis_id=HYPOTHESIS_ID,
                statement="The synthetic feature is associated with the target.",
                status="testing",
            )
        ],
        assumptions=[],
        uncertainties=[],
        limitations=[],
        unresolved_questions=[],
        remaining_execution_budget=budget,
        stopping_rules=stopping_rules or [],
        stopping_conditions=["Stop at the configured budget or graph iteration bound."],
        created_at=now,
        updated_at=now,
    )


def _plan(operation: str) -> dict[str, Any]:
    inputs = (
        {"expression": {"kind": "feature", "feature": "feature"}}
        if operation == "signal.evaluate"
        else {}
    )
    return {
        "name": f"Dynamic plan for {operation}",
        "research_question": "What does this registered synthetic operation report?",
        "dataset_id": DATASET_ID,
        "steps": [{"step_id": "step", "operation": operation, "inputs": inputs}],
        "output_steps": ["step"],
    }


class _BoundPlanner:
    def __init__(self, owner: _PlannerModel, tool_choice: str | None, response: Any) -> None:
        self.owner = owner
        self.tool_choice = tool_choice
        self.response = response

    def invoke(self, messages: list[Any]) -> Any:
        self.owner.tool_messages.append((self.tool_choice, messages))
        return self.response


class _PlannerModel:
    def __init__(self, plans: list[Any]) -> None:
        self.plans = list(plans)
        self.prompts: list[Any] = []
        self.tool_messages: list[tuple[str | None, list[Any]]] = []

    def bind_tools(self, tools: list[Any], *, tool_choice: str | None = None) -> _BoundPlanner:
        response = (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "discover_research_capabilities",
                        "args": {"query": "signal evaluation and target relationship"},
                        "id": f"discovery-{len(self.tool_messages) + 1}",
                    }
                ],
            )
            if tool_choice == "discover_research_capabilities"
            else AIMessage(content="Discovery completed.")
        )
        return _BoundPlanner(self, tool_choice, response)

    def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
        def generate(prompt: Any) -> dict[str, Any]:
            assert schema is ExperimentPlan
            assert kwargs == {"method": "json_schema", "include_raw": True}
            self.prompts.append(prompt)
            result = self.plans.pop(0)
            if isinstance(result, BaseException):
                raise result
            return {"raw": object(), "parsed": result, "parsing_error": None}

        return RunnableLambda(generate)


class _InterpreterModel:
    def __init__(self, interpretations: list[ResearchInterpretation | BaseException]) -> None:
        self.interpretations = list(interpretations)
        self.prompts: list[Any] = []

    def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
        assert schema is ResearchInterpretation
        assert kwargs == {"method": "json_schema", "include_raw": True}

        def interpret(prompt: Any) -> dict[str, Any]:
            self.prompts.append(prompt)
            result = self.interpretations.pop(0)
            if isinstance(result, BaseException):
                raise result
            human_content = prompt.to_messages()[1].content
            packet_text = human_content.split("Persisted outcome packet:\n", 1)[1]
            packet = json.loads(packet_text)
            experiment_evidence = packet["experiment"]["evidence_ids"]
            if result.evidence_ids == ["test-evidence-placeholder"]:
                result = result.model_copy(update={"evidence_ids": experiment_evidence})
            return {"raw": object(), "parsed": result, "parsing_error": None}

        return RunnableLambda(interpret)


def _decision(
    action: str,
    *,
    question: str = "What should be tested next using the evidence so far?",
    rationale: str = (
        "The persisted outcome is observational and does not establish hypothesis truth."
    ),
    next_context: str = (
        "Use the recorded metrics and inconclusive evidence to design a distinct follow-up."
    ),
) -> ResearchInterpretation:
    return ResearchInterpretation(
        decision=action,
        rationale=rationale,
        evidence_ids=["test-evidence-placeholder"],
        unresolved_questions=["Does the result persist under a new registered analysis?"],
        next_research_question=question,
        next_context=next_context,
    )


def _setup(
    tmp_path: Any,
    *,
    session_id: str | None = None,
    budget: int = 4,
    extra_operations: tuple[OperationDefinition, ...] = (),
    base_executor: bool = True,
    stopping_rules: list[StoppingRule] | None = None,
) -> tuple[ResearchLifecycle, str, list[str]]:
    selected_session = session_id or f"graph-session-{uuid4().hex}"
    handler_calls: list[str] = []
    if base_executor:
        executor = build_default_executor()
    else:
        executor = ExperimentExecutor()
        from quant_agent.research.operation_registry import OperationRegistry

        registry = OperationRegistry()
        executor = ExperimentExecutor(registry=registry)
    registry = executor._operation_registry
    assert registry is not None
    for definition in extra_operations:
        original = definition.handler

        def wrapped(
            context: Any,
            inputs: Any,
            *,
            _handler: Any = original,
            _name: str = definition.name,
        ) -> Any:
            handler_calls.append(_name)
            return _handler(context, inputs)

        wrapped.__name__ = getattr(original, "__name__", "wrapped_handler")
        registry.register(
            OperationDefinition(
                name=definition.name,
                handler=wrapped,
                required_inputs=definition.required_inputs,
                optional_inputs=definition.optional_inputs,
                description=definition.description,
                output_keys=definition.output_keys,
                input_types=definition.input_types,
                output_types=definition.output_types,
                allow_dynamic_output_keys=definition.allow_dynamic_output_keys,
            )
        )
        executor.register_operation(definition.name, wrapped)
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "research.sqlite", tmp_path / "artifacts"), executor
    )
    lifecycle.initialize(_session(selected_session, budget=budget, stopping_rules=stopping_rules))
    return lifecycle, selected_session, handler_calls


def _echo_definition(name: str = "test.echo") -> OperationDefinition:
    return OperationDefinition(
        name=name,
        handler=lambda _context, _inputs: {"value": 7},
        description="Return a fixed synthetic scalar for graph integration tests.",
        output_keys=frozenset({"value"}),
        output_types={"value": "scalar"},
    )


def _seed_threshold_experiment(
    lifecycle: ResearchLifecycle,
    session_id: str,
    *,
    status: str,
) -> None:
    prior = ExperimentRecord(
        experiment_id=f"seed-{status}",
        research_session_id=session_id,
        objective="A prior run has reached the configured execution threshold.",
        hypothesis_ids=[HYPOTHESIS_ID],
        plan=_plan("test.echo"),
        trusted_operation_ids=["test.echo"],
        input_dataset_ids=[DATASET_ID],
        execution_status=status,
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
        failure_details="controlled previous failure" if status == "failed" else None,
        reproducibility=ReproducibilityRecord(status="partial"),
    )
    current = lifecycle.get(session_id)
    seeded = current.model_copy(
        update={
            "experiments": [prior],
            "state_version": current.state_version + 1,
            "updated_at": datetime.now(UTC),
        }
    )
    lifecycle.store.commit(
        seeded, expected_version=current.state_version, event="seed_stopping_threshold"
    )


def _request(
    session_id: str,
    *,
    max_iterations: int = 2,
    objective: str = (
        "Run test.echo as the synthetic operation for the feature and target research request."
    ),
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "objective": objective,
        "context": "Use only synthetic rows, never real financial decisions.",
        "hypothesis_ids": [HYPOTHESIS_ID],
        "assumptions": [],
        "max_iterations": max_iterations,
    }


def _run(
    graph: Any,
    request: dict[str, Any],
    execution_context: ExecutionContext,
    thread_id: str,
) -> Any:
    return graph.invoke(
        request,
        {"configurable": {"thread_id": thread_id}},
        context={"execution_context": execution_context},
    )


def test_real_langgraph_executes_and_interprets_through_lifecycle(tmp_path: Any) -> None:
    lifecycle, session_id, handler_calls = _setup(tmp_path, extra_operations=(_echo_definition(),))
    planner = _PlannerModel([_plan("test.echo")])
    interpreter = _InterpreterModel([_decision("stop")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        interpreter,
        checkpointer=InMemorySaver(),
    )

    result = _run(graph, _request(session_id), _execution_context(), "graph-success")

    assert result["status"] == "stopped"
    assert result["last_execution_status"] == "succeeded"
    assert result["iteration"] == 1
    persisted = lifecycle.get(session_id)
    assert persisted.experiments[0].execution_status == "succeeded"
    assert persisted.evidence[0].stance == "inconclusive"
    assert len(persisted.decisions) == 2
    initial_decision = next(item for item in persisted.decisions if item.origin == "user_request")
    interpreted_decision = next(
        item for item in persisted.decisions if item.origin == "interpretation"
    )
    assert initial_decision.status == "accepted"
    assert initial_decision.evidence_ids == []
    assert interpreted_decision.status == "accepted"
    assert interpreted_decision.evidence_ids == persisted.experiments[0].evidence_ids
    assert len(persisted.actions) == 2
    execution_action = next(
        item for item in persisted.actions if item.action_type == "execute_plan"
    )
    stop_action = next(item for item in persisted.actions if item.action_type == "stop")
    assert execution_action.status == "completed"
    assert execution_action.experiment_id == persisted.experiments[0].experiment_id
    assert stop_action.status == "completed"
    assert stop_action.decision_id == interpreted_decision.decision_id
    assert handler_calls == ["test.echo"]
    assert len(interpreter.prompts) == 1


def test_interpretation_requires_nonempty_evidence_ids() -> None:
    base = {
        "decision": "stop",
        "rationale": "The execution is observational and does not establish the hypothesis.",
        "unresolved_questions": [],
        "next_research_question": "What follow-up would distinguish competing explanations?",
        "next_context": "Keep the next experiment synthetic and evidence grounded.",
    }
    with pytest.raises(ValidationError, match="evidence_ids"):
        ResearchInterpretation.model_validate(base)
    with pytest.raises(ValidationError, match="evidence_ids"):
        ResearchInterpretation.model_validate({**base, "evidence_ids": []})

    valid = ResearchInterpretation.model_validate(
        {**base, "evidence_ids": ["persisted-evidence-1"]}
    )
    assert valid.evidence_ids == ["persisted-evidence-1"]


def test_unknown_interpretation_evidence_fails_without_persisting_decision_or_action(
    tmp_path: Any,
) -> None:
    lifecycle, session_id, _handler_calls = _setup(
        tmp_path, extra_operations=(_echo_definition(),)
    )
    ungrounded = _decision("stop").model_copy(update={"evidence_ids": ["unknown-evidence"]})
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")])),
        _InterpreterModel([ungrounded]),
        checkpointer=InMemorySaver(),
    )

    result = _run(graph, _request(session_id), _execution_context(), "graph-unknown-evidence")

    persisted = lifecycle.get(session_id)
    assert result["status"] == "failed"
    assert "InterpretationError" in result["error"]
    assert "not linked to the current experiment" in result["error"]
    assert len(persisted.decisions) == 1
    assert all(item.origin != "interpretation" for item in persisted.decisions)
    assert len(persisted.actions) == 1


def test_second_plan_uses_persisted_result_and_revised_question(tmp_path: Any) -> None:
    lifecycle, session_id, _handler_calls = _setup(
        tmp_path,
        extra_operations=(_echo_definition("test.first"), _echo_definition("test.second")),
    )
    planner = _PlannerModel([_plan("test.first"), _plan("test.second")])
    interpreter = _InterpreterModel(
        [
            _decision(
                "revise",
                question=(
                    "Does test.second, an alternate registered operation, produce a consistent result?"
                ),
                next_context=(
                    "The first persisted run succeeded, but its evidence is explicitly "
                    "inconclusive."
                ),
            ),
            _decision("stop"),
        ]
    )
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner), interpreter, checkpointer=InMemorySaver()
    )

    result = _run(
        graph,
        _request(session_id, objective="Run test.first on a synthetic feature and target."),
        _execution_context(),
        "graph-adaptive",
    )
    assert result["iteration"] == 2
    assert [record.plan.steps[0].operation for record in lifecycle.get(session_id).experiments] == [
        "test.first",
        "test.second",
    ]
    second_human = planner.prompts[1].to_messages()[1].content
    assert "persisted_experiments" in second_human
    assert "persisted_evidence" in second_human
    assert "first" in second_human
    assert "alternate registered operation" in second_human
    assert "inconclusive" in second_human


def test_contradictory_persisted_evidence_forces_revised_research_direction(
    tmp_path: Any,
) -> None:
    lifecycle, session_id, _handler_calls = _setup(
        tmp_path,
        extra_operations=(_echo_definition("test.first"), _echo_definition("test.revised")),
    )
    execute = lifecycle.execute

    def execute_with_contradictory_record(*args: Any, **kwargs: Any) -> ResearchSessionRecord:
        session = execute(*args, **kwargs)
        experiment = session.experiments[-1]
        evidence = EvidenceRecord(
            evidence_id=f"evidence-contradiction-{uuid4().hex}",
            originating_experiment_id=experiment.experiment_id,
            hypothesis_ids=[HYPOTHESIS_ID],
            evidence_type="falsification_result",
            result={"synthetic_conflict": True},
            stance="contradicts",
        )
        return lifecycle.record_evidence(session_id, evidence)

    lifecycle.execute = execute_with_contradictory_record  # type: ignore[method-assign]
    planner = _PlannerModel([_plan("test.first"), _plan("test.revised")])
    interpreter = _InterpreterModel(
        [
            _decision(
                "continue",
                question="Use test.revised to reassess the contradictory evidence.",
            ),
            _decision("stop"),
        ]
    )
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        interpreter,
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(
            session_id,
            max_iterations=2,
            objective="Run test.first on a synthetic feature and target.",
        ),
        _execution_context(),
        "graph-contradiction",
    )

    assert result["iteration"] == 2
    assert [item.plan.steps[0].operation for item in lifecycle.get(session_id).experiments] == [
        "test.first",
        "test.revised",
    ]
    second_prompt = planner.prompts[1].to_messages()[1].content
    assert '"decision": "revise"' in second_prompt
    assert "contradicts" in second_prompt
    assert "contradictory evidence requires reassessing" in second_prompt


def test_continue_route_runs_followup_and_iteration_limit_stops_loop(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(
        tmp_path,
        budget=3,
        extra_operations=(_echo_definition("test.first"), _echo_definition("test.second")),
    )
    graph = build_adaptive_research_graph(
        ResearchRequestService(
            lifecycle,
            _PlannerModel([_plan("test.first"), _plan("test.second")]),
        ),
        _InterpreterModel(
            [
                _decision("continue", question="Run test.second as the follow-up."),
                _decision("continue"),
            ]
        ),
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(
            session_id,
            max_iterations=2,
            objective="Run test.first on a synthetic feature and target.",
        ),
        _execution_context(),
        "graph-bound",
    )

    assert result["status"] == "completed"
    assert result["iteration"] == 2
    assert result["stop_reason"] == "adaptive loop bound or lifecycle budget reached"
    assert len(calls) == 2
    assert lifecycle.get(session_id).lifecycle_status == "active"


def test_interpreter_stop_persists_session_stop_and_skips_another_plan(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(
        tmp_path,
        extra_operations=(_echo_definition("test.first"), _echo_definition("test.second")),
    )
    planner = _PlannerModel([_plan("test.first"), _plan("test.second")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        _InterpreterModel([_decision("stop")]),
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(session_id, objective="Run test.first as the synthetic follow-up operation."),
        _execution_context(),
        "graph-stop",
    )

    assert result["status"] == "stopped"
    assert len(planner.prompts) == 1
    assert calls == ["test.first"]
    assert lifecycle.get(session_id).lifecycle_status == "stopped"
    assert lifecycle.get(session_id).stopping_reason == "interpreter selected stop"


def test_lifecycle_budget_exhaustion_stops_after_inconclusive_execution(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(
        tmp_path,
        budget=1,
        extra_operations=(_echo_definition("test.first"), _echo_definition("test.second")),
    )
    planner = _PlannerModel([_plan("test.first"), _plan("test.second")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        _InterpreterModel([_decision("continue")]),
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(session_id, objective="Run test.first as the synthetic follow-up operation."),
        _execution_context(),
        "graph-budget",
    )

    assert result["status"] == "stopped"
    assert result["iteration"] == 1
    assert calls == ["test.first"]
    assert lifecycle.get(session_id).remaining_execution_budget == 0
    assert lifecycle.get(session_id).evidence[0].stance == "inconclusive"


def test_lifecycle_max_experiments_rule_prevents_next_plan(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(
        tmp_path,
        budget=3,
        extra_operations=(_echo_definition("test.first"), _echo_definition("test.second")),
        stopping_rules=[StoppingRule(kind="max_experiments", threshold=1)],
    )
    planner = _PlannerModel([_plan("test.first"), _plan("test.second")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        _InterpreterModel([_decision("continue")]),
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(session_id, objective="Run test.first as the synthetic follow-up operation."),
        _execution_context(),
        "graph-max-experiments",
    )

    assert result["status"] == "stopped"
    assert result["iteration"] == 1
    assert calls == ["test.first"]
    assert len(planner.prompts) == 1
    assert lifecycle.get(session_id).stopping_reason == "stopping rule reached: max_experiments=1"


@pytest.mark.parametrize(
    ("rule", "prior_status"),
    [
        (StoppingRule(kind="max_experiments", threshold=1), "succeeded"),
        (StoppingRule(kind="max_failures", threshold=1), "failed"),
    ],
)
def test_graph_load_enforces_reached_stopping_rules_before_planning(
    tmp_path: Any, rule: StoppingRule, prior_status: str
) -> None:
    lifecycle, session_id, calls = _setup(
        tmp_path,
        budget=3,
        extra_operations=(_echo_definition(),),
        stopping_rules=[rule],
    )
    _seed_threshold_experiment(lifecycle, session_id, status=prior_status)
    planner = _PlannerModel([_plan("test.echo")])
    interpreter = _InterpreterModel([])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        interpreter,
        checkpointer=InMemorySaver(),
    )

    result = _run(graph, _request(session_id), _execution_context(), f"{rule.kind}-preflight")

    persisted = lifecycle.get(session_id)
    assert result["status"] == "stopped"
    assert rule.kind in persisted.stopping_reason
    assert len(persisted.experiments) == 1
    assert persisted.remaining_execution_budget == 3
    assert planner.prompts == []
    assert interpreter.prompts == []
    assert calls == []
    assert list(lifecycle.store.artifact_root.iterdir()) == []


def test_composition_and_validation_failures_never_reach_execution(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(tmp_path)
    invalid_planner = _PlannerModel([_plan("missing.operation")])
    invalid_graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, invalid_planner, max_repair_attempts=0),
        _InterpreterModel([]),
        checkpointer=InMemorySaver(),
    )
    invalid = _run(invalid_graph, _request(session_id), _execution_context(), "graph-invalid")
    assert invalid["status"] == "failed"
    assert "ToolInteractionError" in invalid["error"]
    assert lifecycle.get(session_id).experiments == []
    assert lifecycle.get(session_id).remaining_execution_budget == 4
    assert calls == []

    service = ResearchRequestService(lifecycle, _PlannerModel([_plan("signal.evaluate")]))
    original_validate = service.validate_prepared_plan

    def deterministic_reject(*args: Any, **kwargs: Any) -> None:
        raise ValueError("deterministic graph preflight rejected the plan")

    service.validate_prepared_plan = deterministic_reject  # type: ignore[method-assign]
    validation_graph = build_adaptive_research_graph(
        service,
        _InterpreterModel([]),
        checkpointer=InMemorySaver(),
    )
    rejected = _run(
        validation_graph,
        _request(session_id, objective="Use signal.evaluate for the synthetic feature."),
        _execution_context(),
        "graph-validator-rejected",
    )
    assert rejected["status"] == "failed"
    assert "deterministic graph preflight" in rejected["error"]
    assert lifecycle.get(session_id).experiments == []
    service.validate_prepared_plan = original_validate  # type: ignore[method-assign]


def test_uncertain_experiment_reconciles_to_uncertain_action_history(tmp_path: Any) -> None:
    lifecycle, session_id, _calls = _setup(tmp_path)
    now = datetime.now(UTC)
    experiment_id = "uncertain-graph-experiment"
    evidence_id = "uncertain-graph-evidence"
    action_id = "uncertain-graph-action"
    decision_id = "uncertain-graph-decision"
    plan = ExperimentPlan.model_validate(_plan("signal.evaluate"))
    evidence = EvidenceRecord(
        evidence_id=evidence_id,
        originating_experiment_id=experiment_id,
        hypothesis_ids=[HYPOTHESIS_ID],
        evidence_type="observation",
        result={"execution_status": "uncertain"},
        stance="inconclusive",
        uncertainty=["Handler dispatch may have completed before interruption."],
    )
    experiment = ExperimentRecord(
        experiment_id=experiment_id,
        research_session_id=session_id,
        objective="Retain an unknown handler outcome without repeating its dispatch.",
        hypothesis_ids=[HYPOTHESIS_ID],
        plan=plan,
        trusted_operation_ids=["signal.evaluate"],
        input_dataset_ids=[DATASET_ID],
        execution_status="uncertain",
        started_at=now,
        completed_at=now,
        failure_details="Outcome was not persisted before interruption.",
        evidence_ids=[evidence_id],
        reproducibility=ReproducibilityRecord(status="partial"),
    )
    current = lifecycle.get(session_id)
    stopped = lifecycle._replace(
        current,
        experiments=[experiment],
        evidence=[evidence],
        remaining_execution_budget=current.remaining_execution_budget - 1,
        lifecycle_status="stopped",
        stopping_reason="uncertain execution requires explicit reconciliation",
    )
    lifecycle._commit(current, stopped, "simulate_uncertain_execution")

    decision = ResearchDecisionRecord(
        decision_id=decision_id,
        research_session_id=session_id,
        graph_thread_id="uncertain-thread",
        graph_iteration=1,
        decision="continue",
        status="accepted",
        rationale="Continue only after resolving the uncertain execution state.",
        evidence_ids=[evidence_id],
        next_research_question="Can the uncertain handler outcome be reconciled safely?",
        next_context="Wait for explicit reconciliation before continuing.",
        chosen_action_id=action_id,
        proposed_at=now,
        accepted_at=now,
    )
    action = ResearchActionRecord(
        action_id=action_id,
        research_session_id=session_id,
        decision_id=decision_id,
        graph_thread_id="uncertain-thread",
        graph_iteration=1,
        action_type="execute_plan",
        status="accepted",
        idempotency_key="uncertain-idempotency-key",
        created_at=now,
        updated_at=now,
    )
    persisted = lifecycle.accept_decision_action(session_id, decision, action)
    service = ResearchRequestService(lifecycle, model=None)
    graph_update = _reconcile_action_outcome(
        service,
        {"active_action_id": action_id, "session_id": session_id},
        persisted,
        experiment,
    )

    reconciled = lifecycle.get(session_id)
    assert graph_update["session_lifecycle_status"] == "stopped"
    assert reconciled.experiments[0].execution_status == "uncertain"
    assert reconciled.actions[0].status == "uncertain"
    assert reconciled.actions[0].experiment_id == experiment_id
    assert reconciled.actions[0].decision_id == decision_id


def test_failed_execution_reloads_persisted_failure_and_evidence(tmp_path: Any) -> None:
    failure_definition = OperationDefinition(
        name="test.fail",
        handler=lambda _context, _inputs: (_ for _ in ()).throw(
            RuntimeError("controlled graph failure")
        ),
        description="A deterministic failing graph test operation.",
        output_keys=frozenset({"result"}),
    )
    lifecycle, session_id, calls = _setup(tmp_path, extra_operations=(failure_definition,))
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.fail")])),
        _InterpreterModel(
            [_decision("stop", rationale="The recorded execution failed; stop this loop.")]
        ),
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(session_id, objective="Run test.fail as the deterministic failing operation."),
        _execution_context(),
        "graph-failure",
    )
    persisted = lifecycle.get(session_id)

    assert result["last_execution_status"] == "failed"
    assert persisted.experiments[0].execution_status == "failed"
    assert "controlled graph failure" in persisted.experiments[0].failure_details
    assert persisted.evidence[0].stance == "inconclusive"
    assert persisted.evidence[0].originating_experiment_id == persisted.experiments[0].experiment_id
    assert persisted.lifecycle_status == "stopped"
    assert calls == ["test.fail"]


def test_sqlite_checkpoint_resume_after_execute_does_not_repeat_operation(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(tmp_path, extra_operations=(_echo_definition(),))
    planner = _PlannerModel([_plan("test.echo")])
    service = ResearchRequestService(lifecycle, planner)
    execution_context = _execution_context()
    config = {"configurable": {"thread_id": "durable-thread"}}
    checkpoint_path = tmp_path / "graph-checkpoints.sqlite"

    with sqlite_checkpointer(checkpoint_path) as saver:
        interrupted_graph = build_adaptive_research_graph(
            service,
            _InterpreterModel([]),
            checkpointer=saver,
            interrupt_after=["execute"],
        )
        partial = interrupted_graph.invoke(
            _request(session_id), config, context={"execution_context": execution_context}
        )
        assert partial["last_execution_status"] == "succeeded"
        assert interrupted_graph.get_state(config).next == ("interpret",)
        assert calls == ["test.echo"]

    with sqlite_checkpointer(checkpoint_path) as saver:
        resumed_graph = build_adaptive_research_graph(
            service,
            _InterpreterModel([_decision("stop")]),
            checkpointer=saver,
        )
        resumed = resumed_graph.invoke(
            None, config, context={"execution_context": execution_context}
        )
        assert resumed["status"] == "stopped"
        assert resumed["last_execution_status"] == "succeeded"
        assert calls == ["test.echo"]
        assert len(lifecycle.get(session_id).experiments) == 1


def test_sqlite_resume_after_interpretation_persists_decision_without_reinvoking_model(
    tmp_path: Any,
) -> None:
    lifecycle, session_id, calls = _setup(tmp_path, extra_operations=(_echo_definition(),))
    service = ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")]))
    config = {"configurable": {"thread_id": "interpret-resume-thread"}}
    checkpoint_path = tmp_path / "interpret-checkpoints.sqlite"
    interpreter = _InterpreterModel([_decision("stop")])
    with sqlite_checkpointer(checkpoint_path) as saver:
        graph = build_adaptive_research_graph(
            service,
            interpreter,
            checkpointer=saver,
            interrupt_after=["interpret"],
        )
        graph.invoke(
            _request(session_id), config, context={"execution_context": _execution_context()}
        )
        assert graph.get_state(config).next == ("persist_decision",)
        assert len(interpreter.prompts) == 1
        assert len(lifecycle.get(session_id).decisions) == 1  # initial request only

    with sqlite_checkpointer(checkpoint_path) as saver:
        resumed = build_adaptive_research_graph(
            service,
            _InterpreterModel([]),
            checkpointer=saver,
        ).invoke(None, config, context={"execution_context": _execution_context()})

    persisted = lifecycle.get(session_id)
    assert resumed["status"] == "stopped"
    assert calls == ["test.echo"]
    assert len(persisted.decisions) == 2
    assert len(persisted.actions) == 2
    interpretation = next(item for item in persisted.decisions if item.origin == "interpretation")
    assert interpretation.status == "accepted"
    assert interpretation.evidence_ids == persisted.experiments[0].evidence_ids


def test_dataset_change_after_checkpoint_is_rejected_before_execution(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(tmp_path, extra_operations=(_echo_definition(),))
    service = ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")]))
    config = {"configurable": {"thread_id": "dataset-stability-thread"}}
    checkpoint_path = tmp_path / "dataset-checkpoints.sqlite"
    with sqlite_checkpointer(checkpoint_path) as saver:
        graph = build_adaptive_research_graph(
            service,
            _InterpreterModel([]),
            checkpointer=saver,
            interrupt_before=["execute"],
        )
        graph.invoke(
            _request(session_id),
            config,
            context={"execution_context": _execution_context()},
        )
        assert graph.get_state(config).next == ("execute",)

    changed = _dataset().assign(feature=[1.0, 2.0, 99.0, 4.0])
    with sqlite_checkpointer(checkpoint_path) as saver:
        resumed_graph = build_adaptive_research_graph(
            service,
            _InterpreterModel([]),
            checkpointer=saver,
        )
        result = resumed_graph.invoke(
            None,
            config,
            context={"execution_context": _execution_context(changed)},
        )

    assert result["status"] == "failed"
    assert "dataset or feature contract changed" in result["error"]
    assert calls == []
    assert lifecycle.get(session_id).experiments == []


def test_registry_change_after_checkpoint_is_rejected_before_execution(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(tmp_path, extra_operations=(_echo_definition(),))
    service = ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")]))
    config = {"configurable": {"thread_id": "registry-stability-thread"}}
    checkpoint_path = tmp_path / "registry-checkpoints.sqlite"
    with sqlite_checkpointer(checkpoint_path) as saver:
        graph = build_adaptive_research_graph(
            service,
            _InterpreterModel([]),
            checkpointer=saver,
            interrupt_before=["validate"],
        )
        graph.invoke(
            _request(session_id),
            config,
            context={"execution_context": _execution_context()},
        )
        assert graph.get_state(config).next == ("validate",)

    changed_definition = _echo_definition("test.added-after-plan")
    registry = lifecycle.operation_registry
    assert registry is not None
    registry.register(changed_definition)
    lifecycle.executor.register_operation(changed_definition.name, changed_definition.handler)
    with sqlite_checkpointer(checkpoint_path) as saver:
        resumed_graph = build_adaptive_research_graph(
            service,
            _InterpreterModel([]),
            checkpointer=saver,
        )
        result = resumed_graph.invoke(
            None,
            config,
            context={"execution_context": _execution_context()},
        )

    assert result["status"] == "failed"
    assert "trusted operation registry changed" in result["error"]
    assert calls == []
    assert lifecycle.get(session_id).experiments == []


def test_missing_persisted_session_fails_before_model_calls(tmp_path: Any) -> None:
    lifecycle, _session_id, _calls = _setup(tmp_path, extra_operations=(_echo_definition(),))
    planner = _PlannerModel([_plan("test.echo")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        _InterpreterModel([]),
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request("session-does-not-exist"),
        _execution_context(),
        "missing-session-thread",
    )

    assert result["status"] == "failed"
    assert "unknown research session" in result["error"]
    assert planner.prompts == []


def test_iteration_limit_above_supported_bound_fails_before_planning(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(tmp_path, extra_operations=(_echo_definition(),))
    planner = _PlannerModel([_plan("test.echo")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        _InterpreterModel([]),
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(session_id, max_iterations=6),
        _execution_context(),
        "iteration-bound-thread",
    )

    assert result["status"] == "failed"
    assert "cannot exceed 5" in result["error"]
    assert planner.prompts == []
    assert calls == []


def test_in_memory_saver_and_typed_graph_state_are_usable(tmp_path: Any) -> None:
    lifecycle, session_id, _ = _setup(
        tmp_path,
        extra_operations=(_echo_definition(),),
    )
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")])),
        _InterpreterModel([_decision("stop")]),
        checkpointer=InMemorySaver(),
    )
    result = _run(
        graph,
        _request(session_id, max_iterations=1),
        _execution_context(),
        "typed-state",
    )
    assert result["status"] == "stopped"
    assert "dataset" not in result
    assert "execution_context" not in result
