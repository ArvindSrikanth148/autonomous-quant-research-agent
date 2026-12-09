from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from quant_agent.research.adaptive_research_graph import (
    HypothesisRevisionProposal,
    ResearchFinalSynthesis,
    ResearchInterpretation,
    _claims_statistical_significance,
    _contains_inferential_result,
    _plan_signature,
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
    EvidenceAssessment,
    EvidenceRecord,
    ExperimentRecord,
    HypothesisRecord,
    ReproducibilityRecord,
    ResearchActionRecord,
    ResearchDecisionRecord,
    ResearchSessionRecord,
    StoppingRule,
)
from quant_agent.schemas.research_intent import ResearchPlanIntent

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
    def __init__(self, interpretations: list[ResearchInterpretation | dict[str, Any] | BaseException]) -> None:
        self.interpretations = list(interpretations)
        self.prompts: list[Any] = []
        self.synthesis_prompts: list[Any] = []

    def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
        assert kwargs == {"method": "json_schema", "include_raw": True}

        if schema.get("title") == "ResearchFinalSynthesis":
            def synthesize(prompt: Any) -> dict[str, Any]:
                self.synthesis_prompts.append(prompt)
                content = prompt.to_messages()[1].content
                packet = json.loads(content.split("Persisted session packet:\n", 1)[1])
                evidence_ids = [item["evidence_ref"] for item in packet["evidence"]]
                assessments = [
                    assessment
                    for decision in packet["decisions"]
                    for assessment in decision["evidence_assessments"]
                ]
                supporting = sorted({
                    item["evidence_ref"] for item in assessments
                    if item["assessment"] == "supports"
                })
                contradicting = sorted({
                    item["evidence_ref"] for item in assessments
                    if item["assessment"] == "contradicts"
                })
                verdict = (
                    "provisionally_supported" if supporting and not contradicting
                    else "rejected" if contradicting and not supporting
                    else "inconclusive"
                )
                parsed = ResearchFinalSynthesis(
                    verdict=verdict,
                    summary=(
                        "The persisted interpretations provide a provisional assessment of this "
                        "synthetic research hypothesis."
                        if verdict != "inconclusive"
                        else "Persisted synthetic observations do not establish this hypothesis."
                    ),
                    economic_viability="not_evaluated",
                    evidence_ids=evidence_ids,
                    supporting_evidence_ids=supporting,
                    contradicting_evidence_ids=contradicting,
                    limitations=["The test uses synthetic data and does not establish market validity."],
                    uncertainty=["Statistical calibration and real-world costs remain unknown."],
                )
                return {"raw": object(), "parsed": parsed, "parsing_error": None}

            return RunnableLambda(synthesize)

        assert schema.get("title") == "LLMResearchInterpretation"

        def interpret(prompt: Any) -> dict[str, Any]:
            self.prompts.append(prompt)
            result = self.interpretations.pop(0)
            if isinstance(result, BaseException):
                raise result
            if isinstance(result, dict):
                return {"raw": object(), "parsed": result, "parsing_error": None}
            human_content = prompt.to_messages()[1].content
            packet_text = human_content.split("Persisted outcome packet:\n", 1)[1]
            packet = json.loads(packet_text)
            experiment_evidence = packet["current_experiment_evidence_refs"]
            if result.evidence_ids == ["test-evidence-placeholder"]:
                result = result.model_copy(update={"evidence_ids": experiment_evidence})
            if result.hypothesis_revision is not None and result.hypothesis_revision.evidence_ids == [
                "test-evidence-placeholder"
            ]:
                result = result.model_copy(
                    update={
                        "hypothesis_revision": result.hypothesis_revision.model_copy(
                            update={"evidence_ids": experiment_evidence}
                        )
                    }
                )
            if result.evidence_assessments and result.evidence_assessments[0].evidence_id == (
                "test-evidence-placeholder"
            ):
                result = result.model_copy(
                    update={
                        "evidence_assessments": [
                            result.evidence_assessments[0].model_copy(
                                update={"evidence_id": experiment_evidence[0]}
                            )
                        ]
                    }
                )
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
        evidence_assessments=[
            EvidenceAssessment(
                evidence_id="test-evidence-placeholder",
                assessment="inconclusive",
                rationale="The synthetic execution record is observational and not conclusive.",
            )
        ],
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


def test_opt_in_research_design_graph_accepts_empty_hypotheses_before_initial_planning(tmp_path):
    session_id = "fresh-hypothesis-session"
    executor = ExperimentExecutor()
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "fresh.sqlite", tmp_path / "artifacts"), executor
    )
    lifecycle.initialize(_session(session_id).model_copy(update={"hypotheses": []}))

    class NoCallModel:
        def with_structured_output(self, *_args, **_kwargs):
            raise AssertionError("the graph must pause before making a model call")

    service = ResearchRequestService(lifecycle, NoCallModel(), planning_mode="research_design")
    graph = build_adaptive_research_graph(
        service, NoCallModel(), interrupt_before=["plan"],
        allow_initial_hypothesis_generation=True,
    )
    request = {
        "session_id": session_id,
        "objective": "Investigate this synthetic panel without a pre-registered hypothesis.",
        "context": "Initial LLM planning may formulate the first hypothesis.",
        "hypothesis_ids": [], "assumptions": [], "max_iterations": 2,
    }
    result = graph.invoke(
        request,
        {"configurable": {"thread_id": session_id}},
        context={"execution_context": _execution_context()},
    )
    assert result["initialized"] is True
    assert result["status"] == "running"
    assert lifecycle.get(session_id).hypotheses == []


def test_empty_hypothesis_exception_does_not_apply_to_legacy_planning_modes(tmp_path):
    session_id = "legacy-empty-hypothesis-session"
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "legacy.sqlite", tmp_path / "artifacts"),
        ExperimentExecutor(),
    )
    lifecycle.initialize(_session(session_id).model_copy(update={"hypotheses": []}))

    class NoCallModel:
        def with_structured_output(self, *_args, **_kwargs):
            raise AssertionError("legacy path must reject before invoking the model")

    service = ResearchRequestService(lifecycle, NoCallModel(), planning_mode="direct_dag")
    graph = build_adaptive_research_graph(service, NoCallModel(), allow_initial_hypothesis_generation=True)
    result = graph.invoke(
        {
            "session_id": session_id,
            "objective": "Investigate this synthetic panel without a pre-registered hypothesis.",
            "context": "Legacy planning still requires known hypotheses.",
            "hypothesis_ids": [], "assumptions": [], "max_iterations": 1,
        },
        {"configurable": {"thread_id": session_id}},
        context={"execution_context": _execution_context()},
    )
    assert result["status"] == "failed"
    assert "known session hypotheses" in result["error"]


class _IntentStructured:
    def __init__(self, owner: "_IntentPlannerModel") -> None:
        self.owner = owner

    def invoke(self, messages: list[Any]) -> dict[str, Any]:
        self.owner.structured_messages.append(messages)
        intent = self.owner.intents.pop(0).model_dump(mode="json")
        intent["schema_version"] = "llm-1.0"
        for operation in intent["operations"]:
            for input_name, source in operation.get("sources", {}).items():
                if source.get("source_kind") == "operation_output":
                    operation["sources"][input_name] = {
                        "kind": "operation_output",
                        "operation": source["operation_alias"],
                        "output": source["output_key"],
                    }
                elif source.get("mode") == "infer":
                    operation["sources"][input_name] = "infer"
                elif source.get("source_kind") == "dataset":
                    operation["sources"][input_name] = "dataset"
        return {"raw": object(), "parsed": intent, "parsing_error": None}


class _IntentPlannerModel:
    model = "deterministic-intent-test"

    def __init__(self, intents: list[ResearchPlanIntent]) -> None:
        self.intents = list(intents)
        self.structured_messages: list[list[Any]] = []

    def bind_tools(self, _tools: list[Any]) -> "_IntentPlannerModel":
        return self

    def invoke(self, _messages: list[Any]) -> AIMessage:
        return AIMessage(content="I have sufficient information to form a research intent.")

    def with_structured_output(self, _schema: type, **_kwargs: Any) -> _IntentStructured:
        return _IntentStructured(self)


def _adaptive_intent(question: str, follow_up: bool) -> ResearchPlanIntent:
    consumer = "stats.permutation_test" if follow_up else "stats.cross_sectional_ic"
    input_name = "signal"
    output = "permutation_p_value" if follow_up else "mean_ic"
    return ResearchPlanIntent.model_validate({
        "research_question": question,
        "hypotheses": ["The synthetic feature is associated with next-period returns."],
        "operations": [
            {"alias": "signal", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "feature"}},
             "feature_choices": ["feature"], "rationale": "Construct the declared feature signal."},
            {"alias": "analysis", "operation_id": consumer,
             "parameters": {"n_permutations": 100, "random_seed": 17} if follow_up else {},
             "sources": {input_name: {"mode": "selected", "source_kind": "operation_output",
                                      "operation_alias": "signal", "output_key": "signal"}},
             "rationale": "Assess a distinct inferential uncertainty."},
        ],
        "relationships": [{"operation_aliases": ["signal", "analysis"],
                            "relationship": "tests_robustness_of" if follow_up else "jointly_interpreted",
                            "rationale": "The analysis consumes the signal."}],
        "requested_outputs": [{"operation_alias": "analysis", "output_key": output,
                                "description": "quantitative result for the research question"}],
        "prior_evidence_ids": [],
        "rationale": "The second test addresses inferential uncertainty left by descriptive IC.",
    })


def test_intent_compiler_graph_runs_distinct_follow_up_after_persisted_evidence(tmp_path: Any) -> None:
    lifecycle, session_id, _handler_calls = _setup(tmp_path, budget=3)
    model = _IntentPlannerModel([
        _adaptive_intent("Does the synthetic reversal signal associate with returns?", False),
        _adaptive_intent("Does within-date randomization reject the observed signal association?", True),
    ])
    service = ResearchRequestService(lifecycle, model, planning_mode="intent_compiler")
    graph = build_adaptive_research_graph(
        service,
        _InterpreterModel([
            _decision("continue", question="Test whether the descriptive association survives a within-date null."),
            _decision("stop"),
        ]),
        checkpointer=InMemorySaver(),
    )
    dates = pd.date_range("2025-01-01", periods=6).repeat(4)
    feature = [1., 2., 3., 4.] * 6
    frame = pd.DataFrame({"timestamp": dates,
                          "entity": ["A", "B", "C", "D"] * 6,
                          "feature": feature,
                          "target": [0.04, 0.02, -0.01, -0.03] * 6})
    context = ExecutionContext(dataset=frame, dataset_id=DATASET_ID,
                               feature_columns=["feature"], target_column="target")
    result = _run(graph, _request(session_id, max_iterations=2), context,
                  "intent-compiler-adaptive-follow-up")

    persisted = lifecycle.get(session_id)
    assert result["status"] == "stopped", result.get("error")
    assert len(persisted.experiments) == 2
    assert all(item.execution_status == "succeeded" for item in persisted.experiments)
    assert persisted.experiments[0].trusted_operation_ids != persisted.experiments[1].trusted_operation_ids
    assert persisted.experiments[0].evidence_ids and persisted.experiments[1].evidence_ids
    second_message = model.structured_messages[1][1].content
    planning_request = json.loads(second_message)
    assert planning_request["prior_evidence_ids"] == persisted.experiments[0].evidence_ids
    second_trace = persisted.experiments[1].planning_trace
    assert second_trace["planning_mode"] == "intent_compiler"
    assert second_trace["compilation"]["status"] == "COMPILABLE"
    assert persisted.final_report is not None
    assert set(persisted.final_report.evidence_ids) == {
        *persisted.experiments[0].evidence_ids, *persisted.experiments[1].evidence_ids,
    }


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

    assert result["status"] == "stopped", result.get("error")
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
    assert persisted.final_report is not None
    assert persisted.final_report.verdict == "inconclusive"
    assert persisted.final_report.experiment_ids == [persisted.experiments[0].experiment_id]
    assert persisted.final_report.evidence_ids == [persisted.evidence[0].evidence_id]
    assert handler_calls == ["test.echo"]
    assert len(interpreter.prompts) == 1
    assert len(interpreter.synthesis_prompts) == 1, result.get("final_synthesis_trace_json")
    interpreter_messages = interpreter.prompts[0].to_messages()
    interpretation_prompt = interpreter_messages[1].content
    assert "Every active" in interpreter_messages[0].content
    assert "explicit reason it remains unassessed" in interpreter_messages[0].content
    assert "Relevant trusted capability metadata" not in interpretation_prompt
    assert "test.echo" in interpretation_prompt
    assert "stats.permutation_test" not in interpretation_prompt
    assert "current_experiment" in interpretation_prompt
    assert "Persisted outcome packet" in interpretation_prompt
    assert persisted.evidence[0].evidence_id not in interpretation_prompt
    assert len(json.loads(result["interpretation_attempts_json"])[0]["rendered_prompt"]) == 2
    synthesis_trace = json.loads(result["final_synthesis_trace_json"])
    assert synthesis_trace["model_invoked"] is True
    assert synthesis_trace["attempts"]
    assert "invocation-local evidence references" in synthesis_trace["attempts"][0]["prompt_messages"][1]["content"]
    assert "E1" in synthesis_trace["attempts"][0]["prompt_messages"][1]["content"]
    assert persisted.evidence[0].evidence_id not in synthesis_trace["attempts"][0]["prompt_messages"][1]["content"]
    assert persisted.experiments[0].experiment_id not in synthesis_trace["attempts"][0]["prompt_messages"][1]["content"]
    assert synthesis_trace["attempts"][0]["prompt_character_count"] < 24000
    assert "context_snapshot" not in synthesis_trace["attempts"][0]["prompt_messages"][1]["content"]
    assert "planning_trace" not in synthesis_trace["attempts"][0]["prompt_messages"][1]["content"]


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
        {
            **base,
            "evidence_ids": ["persisted-evidence-1"],
            "evidence_assessments": [{
                "evidence_id": "persisted-evidence-1",
                "assessment": "inconclusive",
                "rationale": "The cited observation does not by itself establish the claim.",
            }],
        }
    )
    assert valid.evidence_ids == ["persisted-evidence-1"]


def test_significance_language_requires_a_persisted_inferential_value() -> None:
    assert not _claims_statistical_significance(
        {"rationale": "Descriptive IC does not establish statistical significance."}
    )
    assert _claims_statistical_significance(
        {"rationale": "The permutation result is statistically significant."}
    )
    assert not _claims_statistical_significance(
        {
            "rationale": (
                "A permutation test can assess whether the observed IC is statistically "
                "significant under a randomized null hypothesis."
            )
        }
    )
    assert not _claims_statistical_significance(
        {
            "rationale": "The descriptive evidence is inconclusive.",
            "next_research_question": "Test whether the results are statistically significant.",
            "unresolved_questions": ["Are the results statistically significant?"],
        }
    )
    assert not _contains_inferential_result({"mean_ic": 0.4, "rank_ic": 0.3})
    assert _contains_inferential_result({"step_results": {"permutation_p_value": 0.001}})


def test_unsupported_significance_claim_is_corrected_before_decision_persistence(
    tmp_path: Any,
) -> None:
    lifecycle, session_id, _handler_calls = _setup(
        tmp_path, extra_operations=(_echo_definition(),)
    )
    unsupported = _decision("continue").model_copy(
        update={"rationale": "The signal is statistically significant and predicts returns."}
    )
    interpreter = _InterpreterModel([unsupported, _decision("stop")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")])),
        interpreter,
        checkpointer=InMemorySaver(),
    )

    result = _run(graph, _request(session_id), _execution_context(), "graph-significance-repair")

    assert result["status"] == "stopped", result.get("error")
    assert len(interpreter.prompts) == 2
    correction = interpreter.prompts[1].to_messages()[1].content
    assert "No p-value or confidence interval is present" in correction
    assert lifecycle.get(session_id).decisions[-1].decision == "stop"


def test_unknown_interpretation_evidence_fails_without_persisting_decision_or_action(
    tmp_path: Any,
) -> None:
    lifecycle, session_id, _handler_calls = _setup(
        tmp_path, extra_operations=(_echo_definition(),)
    )
    ungrounded = _decision("stop").model_copy(update={"evidence_ids": ["unknown-evidence"]})
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")])),
        _InterpreterModel([ungrounded, ungrounded]),
        checkpointer=InMemorySaver(),
    )

    result = _run(graph, _request(session_id), _execution_context(), "graph-unknown-evidence")

    persisted = lifecycle.get(session_id)
    assert result["status"] == "failed"
    assert "InterpretationError" in result["error"]
    assert "not linked to the current experiment" in result["error"]
    assert "allowed=['evidence-" in result["error"]
    assert len(persisted.decisions) == 1
    assert all(item.origin != "interpretation" for item in persisted.decisions)
    assert len(persisted.actions) == 1


def test_invalid_interpretation_citation_repair_preserves_research_decision(
    tmp_path: Any,
) -> None:
    lifecycle, session_id, _handler_calls = _setup(
        tmp_path, extra_operations=(_echo_definition(),)
    )
    invalid_citation = _decision("stop").model_copy(
        update={"evidence_ids": ["not-a-persisted-evidence-id"]}
    )
    interpreter = _InterpreterModel([invalid_citation, _decision("stop")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")])),
        interpreter,
        checkpointer=InMemorySaver(),
    )

    result = _run(graph, _request(session_id), _execution_context(), "graph-citation-repair")

    assert result["status"] == "stopped"
    correction = interpreter.prompts[1].to_messages()[1].content
    assert "Correct only the invalid evidence citation" in correction
    assert '"preserve_decision": "stop"' in correction
    assert "do not change continue/revise/stop" in correction
    persisted = lifecycle.get(session_id)
    assert next(item for item in persisted.decisions if item.origin == "interpretation").decision == "stop"


def test_schema_invalid_interpretation_gets_one_bounded_correction(tmp_path: Any) -> None:
    lifecycle, session_id, _handler_calls = _setup(
        tmp_path, extra_operations=(_echo_definition(),)
    )
    interpreter = _InterpreterModel([{"decision": "continue"}, _decision("stop")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")])),
        interpreter,
        checkpointer=InMemorySaver(),
    )

    result = _run(graph, _request(session_id), _execution_context(), "graph-schema-repair")

    assert result["status"] == "stopped"
    assert len(interpreter.prompts) == 2
    correction = interpreter.prompts[1].to_messages()[1].content
    assert "repair_feedback" in correction
    assert "allowed_evidence_refs" in correction
    assert "previous_response" in correction
    assert lifecycle.get(session_id).decisions[-1].decision == "stop"
    attempts = lifecycle.get(session_id).decisions[-1].context_snapshot[
        "interpretation_attempts"
    ]
    assert len(attempts) == 2
    assert attempts[0]["parsed"] == {"decision": "continue"}


def test_repeated_invalid_interpretation_still_persists_bounded_failure_report(
    tmp_path: Any,
) -> None:
    lifecycle, session_id, _handler_calls = _setup(
        tmp_path, extra_operations=(_echo_definition(),)
    )
    interpreter = _InterpreterModel([{"decision": "continue"}, {"decision": "continue"}])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")])),
        interpreter,
        checkpointer=InMemorySaver(),
    )

    result = _run(graph, _request(session_id), _execution_context(), "graph-schema-failure")

    persisted = lifecycle.get(session_id)
    assert result["status"] == "failed"
    assert persisted.final_report is not None
    assert persisted.final_report.verdict == "inconclusive"
    assert len(persisted.final_report.stopping_reason) <= 2000
    assert "after one correction" in (
        persisted.final_report.stopping_reason
    )
    assert not any(item.origin == "interpretation" for item in persisted.decisions)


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
    assert result["iteration"] == 2, (result.get("status"), result.get("error"), result)
    assert [record.plan.steps[0].operation for record in lifecycle.get(session_id).experiments] == [
        "test.first",
        "test.second",
    ]
    second_human = planner.prompts[1].to_messages()[1].content
    assert "persisted_experiments" in second_human
    assert "persisted_evidence" in second_human
    assert lifecycle.get(session_id).evidence[0].evidence_id not in second_human
    assert '"evidence_ref": "E1"' in second_human
    assert "first" in second_human
    assert "alternate registered operation" in second_human
    assert "inconclusive" in second_human
    assert lifecycle.get(session_id).final_report is not None


def test_evidence_warranted_hypothesis_revision_is_versioned_and_used_next(
    tmp_path: Any,
) -> None:
    lifecycle, session_id, _calls = _setup(
        tmp_path,
        extra_operations=(_echo_definition("test.first"), _echo_definition("test.second")),
    )
    initial = lifecycle.get(session_id).hypotheses[0]
    revision = HypothesisRevisionProposal(
        statement="The feature predicts the target only for a narrower subset of observations.",
        economic_mechanism="A delayed response may occur only in a specific observation subset.",
        prediction="The association should appear in the selected subset and weaken elsewhere.",
        assumptions=["The synthetic group label is observed before the target period."],
        falsification_criteria=["A null or reversed subset estimate falsifies the narrowed claim."],
        horizon="one observation",
        universe="synthetic subset",
        rationale="The first result rejects a broad effect and points toward a conditional test.",
        evidence_ids=["test-evidence-placeholder"],
    )
    first_interpretation = _decision(
        "revise", question="Use test.second to test the narrowed conditional prediction."
    ).model_copy(update={"hypothesis_revision": revision})
    planner = _PlannerModel([_plan("test.first"), _plan("test.second")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        _InterpreterModel([first_interpretation, _decision("stop")]),
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(session_id, objective="Run test.first on a synthetic feature and target."),
        _execution_context(),
        "graph-hypothesis-revision",
    )

    persisted = lifecycle.get(session_id)
    revised = persisted.hypotheses[-1]
    assert result["iteration"] == 2, (result.get("status"), result.get("error"), result)
    assert revised.parent_hypothesis_id == initial.hypothesis_id
    assert revised.revision_number == 2
    assert revised.revision_rationale == revision.rationale
    assert revised.revision_evidence_ids == persisted.experiments[0].evidence_ids
    assert persisted.hypotheses[0] == initial
    assert persisted.experiments[1].hypothesis_ids == [revised.hypothesis_id]
    next_context = planner.prompts[1].to_messages()[1].content
    assert '"active_hypotheses"' in next_context
    assert revised.hypothesis_id in next_context
    assert persisted.final_report is not None
    assert persisted.final_report.hypothesis_revision_ids == [revised.hypothesis_id]


def test_interpretation_discards_revision_when_decision_is_not_revise(tmp_path: Any) -> None:
    lifecycle, session_id, _calls = _setup(
        tmp_path, extra_operations=(_echo_definition("test.echo"),)
    )
    invalid = _decision("stop").model_copy(
        update={
            "hypothesis_revision": HypothesisRevisionProposal(
                statement="A narrower subset may explain the observed synthetic association.",
                economic_mechanism="A delayed response may vary across observed subsets.",
                prediction="The association should differ in the selected subset.",
                falsification_criteria=["A null subset estimate falsifies the narrowed claim."],
                horizon="one observation",
                universe="synthetic subset",
                rationale="The result motivates checking a more specific relationship.",
                evidence_ids=["test-evidence-placeholder"],
            )
        }
    )
    interpreter = _InterpreterModel([invalid])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")])),
        interpreter,
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(session_id, objective="Run test.echo on synthetic values for a diagnostic."),
        _execution_context(),
        "graph-revision-mismatch-discard",
    )

    persisted = lifecycle.get(session_id)
    assert result["status"] == "stopped"
    assert len(interpreter.prompts) == 1
    assert len(persisted.hypotheses) == 1
    assert persisted.decisions[-1].decision == "stop"
    assert "optional hypothesis revision was not applied" in persisted.decisions[-1].next_context


def test_unknown_local_reference_correction_preserves_decision_fields(tmp_path: Any) -> None:
    lifecycle, session_id, _calls = _setup(
        tmp_path, extra_operations=(_echo_definition("test.echo"),)
    )

    def model_payload(evidence_ref: str) -> dict[str, Any]:
        payload = _decision("stop").model_dump(mode="json")
        payload["evidence_refs"] = payload.pop("evidence_ids")
        payload["evidence_refs"] = [evidence_ref]
        payload["evidence_assessments"][0]["evidence_ref"] = payload[
            "evidence_assessments"
        ][0].pop("evidence_id")
        payload["evidence_assessments"][0]["evidence_ref"] = evidence_ref
        return payload

    interpreter = _InterpreterModel([model_payload("E9"), model_payload("E1")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.echo")])),
        interpreter,
        checkpointer=InMemorySaver(),
    )
    result = _run(graph, _request(session_id), _execution_context(), "graph-ref-correction")

    assert result["status"] == "stopped", result.get("error")
    assert len(interpreter.prompts) == 2
    correction = interpreter.prompts[1].to_messages()[1].content
    assert '"decision": "stop"' in correction
    assert '"allowed_evidence_refs": ["E1"]' in correction
    assert lifecycle.get(session_id).decisions[-1].decision == "stop"


def test_invalid_optional_hypothesis_revision_does_not_erase_valid_follow_up(
    tmp_path: Any,
) -> None:
    lifecycle, session_id, _calls = _setup(
        tmp_path,
        extra_operations=(_echo_definition("test.first"), _echo_definition("test.second")),
    )
    invalid_revision = HypothesisRevisionProposal(
        statement="The synthetic association may be narrower than proposed.",
        economic_mechanism="The generated effect may vary across observations.",
        prediction="The effect differs in the specified subset.",
        falsification_criteria=["A null subset result contradicts the narrower prediction."],
        horizon="one observation",
        universe="synthetic subset",
        rationale="A conditional test would resolve the remaining uncertainty.",
        evidence_ids=["unpersisted-evidence-id"],
    )
    first = _decision(
        "revise", question="Use test.second to examine the unresolved conditional result."
    ).model_copy(update={"hypothesis_revision": invalid_revision})
    interpreter = _InterpreterModel([first, _decision("stop")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(
            lifecycle,
            _PlannerModel([_plan("test.first"), _plan("test.second")]),
        ),
        interpreter,
        checkpointer=InMemorySaver(),
    )

    result = _run(
        graph,
        _request(session_id, objective="Run test.first and a justified follow-up on synthetic values."),
        _execution_context(),
        "graph-invalid-optional-revision",
    )

    persisted = lifecycle.get(session_id)
    assert result["status"] == "stopped"
    assert len(interpreter.prompts) == 2
    assert len(persisted.experiments) == 2
    assert [step.operation for step in persisted.experiments[1].plan.steps] == ["test.second"]
    assert len(persisted.hypotheses) == 1
    assert "discarded_hypothesis_revision" in persisted.decisions[1].context_snapshot


def test_plan_signature_ignores_step_names_and_explicit_context_defaults() -> None:
    first = ExperimentPlan(
        name="First plan",
        research_question="Does this signal associate with future returns?",
        dataset_id=DATASET_ID,
        steps=[
            {"step_id": "signal", "operation": "signal.evaluate", "inputs": {
                "expression": {"kind": "feature", "feature": "feature"},
            }},
            {"step_id": "ic", "operation": "stats.cross_sectional_ic", "inputs": {
                "signal": {"$ref": "signal.signal"}, "target_column": "target",
            }},
        ],
        output_steps=["ic"],
    )
    cosmetic_variant = ExperimentPlan(
        name="Second plan",
        research_question="Recompute the IC with the panel timestamp explicitly named.",
        dataset_id=DATASET_ID,
        steps=[
            {"step_id": "step-1", "operation": "signal.evaluate", "inputs": {
                "expression": {"kind": "feature", "feature": "feature"},
            }},
            {"step_id": "step_2", "operation": "stats.cross_sectional_ic", "inputs": {
                "signal": {"$ref": "step-1.signal"}, "target_column": "target",
                "timestamp_column": "timestamp",
            }},
        ],
        output_steps=["step_2"],
    )

    assert _plan_signature(first, _execution_context()) == _plan_signature(
        cosmetic_variant, _execution_context()
    )


def test_equivalent_plan_without_evidence_linked_justification_is_rejected(tmp_path: Any) -> None:
    lifecycle, session_id, calls = _setup(
        tmp_path,
        extra_operations=(_echo_definition("test.same"),),
    )
    planner = _PlannerModel(
        [_plan("test.same"), _plan("test.same") | {"output_steps": []}]
    )
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
        _InterpreterModel([_decision("continue"), _decision("stop")]),
        checkpointer=InMemorySaver(),
    )
    result = _run(
        graph,
        _request(session_id, objective="Run test.same on a synthetic feature and target."),
        _execution_context(),
        "graph-duplicate-plan",
    )

    persisted = lifecycle.get(session_id)
    assert result["status"] == "failed"
    assert "equivalent experiment already exists" in result["error"]
    assert len(persisted.experiments) == 1
    assert persisted.remaining_execution_budget == 3
    assert calls == ["test.same"]
    assert persisted.final_report is not None
    assert persisted.final_report.verdict == "inconclusive"
    assert "structured interpretation citing persisted evidence was accepted" in (
        persisted.final_report.summary
    )
    assert "No accepted evidence interpretation was persisted." not in (
        persisted.final_report.uncertainty
    )
    assert persisted.final_report.evidence_ids == persisted.experiments[0].evidence_ids
    rejected_action = next(item for item in persisted.actions if item.status == "rejected")
    assert rejected_action.planning_trace["proposal_attempts"]
    assert rejected_action.planning_trace["composition_objective"] == (
        "What should be tested next using the evidence so far?"
    )


def test_plan_signature_does_not_treat_random_seed_as_a_new_scientific_test() -> None:
    base = {
        "name": "Seeded permutation test",
        "research_question": "Does the signal survive within-date randomization?",
        "dataset_id": DATASET_ID,
        "steps": [
            {"step_id": "signal", "operation": "signal.evaluate",
             "inputs": {"expression": {"kind": "feature", "feature": "feature"}}},
            {"step_id": "test", "operation": "stats.permutation_test",
             "inputs": {"signal": {"$ref": "signal.signal"}, "n_permutations": 100,
                        "random_seed": 42}},
        ],
        "output_steps": ["test"],
    }
    first = ExperimentPlan.model_validate(base)
    changed_seed = ExperimentPlan.model_validate({
        **base,
        "steps": [
            base["steps"][0],
            {**base["steps"][1], "inputs": {
                **base["steps"][1]["inputs"], "random_seed": 99,
            }},
        ],
    })
    changed_method = ExperimentPlan.model_validate({
        **base,
        "steps": [
            base["steps"][0],
            {**base["steps"][1], "inputs": {
                **base["steps"][1]["inputs"], "n_permutations": 500,
            }},
        ],
    })

    assert _plan_signature(first) == _plan_signature(changed_seed)
    assert _plan_signature(first) != _plan_signature(changed_method)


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
    planner = _PlannerModel([_plan("test.first"), _plan("test.second")])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, planner),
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
    assert lifecycle.get(session_id).lifecycle_status == "completed"
    assert lifecycle.get(session_id).final_report is not None
    persisted = lifecycle.get(session_id)
    assert len(persisted.experiments) == 2
    assert persisted.experiments[1].parent_experiment_ids == [persisted.experiments[0].experiment_id]
    assert persisted.research_knowledge.experiment_dependencies[-1].depends_on_experiment_ids == [
        persisted.experiments[0].experiment_id
    ]
    followup_prompt = planner.prompts[1].to_messages()[1].content
    assert "Run test.second as the follow-up." in followup_prompt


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
    assert "PlanRepairExhaustedError" in invalid["error"]
    assert lifecycle.get(session_id).experiments == []
    assert lifecycle.get(session_id).remaining_execution_budget == 4
    assert calls == []

    lifecycle_validation, validation_session_id, _ = _setup(tmp_path / "validation")
    service = ResearchRequestService(
        lifecycle_validation, _PlannerModel([_plan("signal.evaluate")])
    )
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
        _request(validation_session_id, objective="Use signal.evaluate for the synthetic feature."),
        _execution_context(),
        "graph-validator-rejected",
    )
    assert rejected["status"] == "failed"
    assert "deterministic graph preflight" in rejected["error"], (
        rejected.get("status"), rejected.get("error"), rejected.get("stop_reason")
    )
    assert lifecycle_validation.get(validation_session_id).experiments == []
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
    interpreter = _InterpreterModel([])
    graph = build_adaptive_research_graph(
        ResearchRequestService(lifecycle, _PlannerModel([_plan("test.fail")])),
        interpreter,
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
    assert persisted.lifecycle_status == "failed"
    assert interpreter.prompts == []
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
