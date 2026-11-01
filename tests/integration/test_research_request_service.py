from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import quant_agent.research.research_request_service as request_service_module
from quant_agent.research.dynamic_plan_composer import PlanRepairExhaustedError
from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.operation_registry import OperationDefinition
from quant_agent.research.research_lifecycle import (
    ResearchExecutionError,
    ResearchLifecycle,
    ResearchLifecycleError,
    ResearchSessionStore,
)
from quant_agent.research.research_request_service import ResearchRequestService
from quant_agent.schemas.execution import ExperimentPlan
from quant_agent.schemas.research_records import (
    DatasetReference,
    HypothesisRecord,
    ResearchSessionRecord,
)
from quant_agent.schemas.signal import SignalExpression

DATASET_ID = "demo-panel"
HYPOTHESIS_ID = "hyp-fixed"


def _dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4),
            "entity": ["A", "A", "B", "B"],
            "feature": [1.0, 2.0, 3.0, 4.0],
            "target": [0.1, 0.2, 0.3, 0.4],
        }
    )


def _execution_context(
    dataset: pd.DataFrame | None = None, dataset_id: str = DATASET_ID
) -> ExecutionContext:
    return ExecutionContext(
        dataset=dataset if dataset is not None else _dataset(),
        dataset_id=dataset_id,
        feature_columns=["feature"],
        target_column="target",
    )


def _session(*, session_id: str, budget: int = 2) -> ResearchSessionRecord:
    now = datetime.now(UTC)
    return ResearchSessionRecord(
        research_session_id=session_id,
        objective="Study whether synthetic features relate to outcomes.",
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
                statement="The synthetic feature is associated with the target outcome.",
                status="testing",
            )
        ],
        assumptions=[],
        uncertainties=[],
        limitations=[],
        unresolved_questions=[],
        remaining_execution_budget=budget,
        stopping_conditions=["Stop when the research budget is exhausted."],
        created_at=now,
        updated_at=now,
    )


def _plan_payload(
    *,
    operation: str = "signal.evaluate",
    dataset_id: str = DATASET_ID,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    payload = {
        "name": "Dynamic synthetic feature evaluation",
        "research_question": "Does the synthetic feature relate to the target?",
        "dataset_id": dataset_id,
        "steps": [
            {
                "step_id": "signal",
                "operation": operation,
                "inputs": (
                    {
                        "expression": SignalExpression(
                            kind="feature", feature="feature"
                        ).model_dump(mode="json")
                    }
                    if operation == "signal.evaluate"
                    else {}
                ),
            }
        ],
        "output_steps": ["signal"],
    }
    if experiment_id is not None:
        payload["experiment_id"] = experiment_id
    return payload


class _BoundModel:
    def __init__(self, owner: _FakeModel, tool_choice: Any, response: Any) -> None:
        self.owner = owner
        self.tool_choice = tool_choice
        self.response = response

    def invoke(self, messages: list[Any]) -> Any:
        self.owner.model_invocations.append((self.tool_choice, messages))
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


class _FakeModel:
    def __init__(self, plans: list[Any]) -> None:
        self.plans = list(plans)
        self.bindings: list[tuple[list[Any], Any]] = []
        self.model_invocations: list[tuple[Any, list[Any]]] = []
        self.plan_prompts: list[Any] = []

    def bind_tools(self, tools: list[Any], *, tool_choice: Any = None) -> _BoundModel:
        self.bindings.append((tools, tool_choice))
        response = (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "discover_research_capabilities",
                        "args": {"query": "signal evaluation and target relationship"},
                        "id": f"discovery-{len(self.bindings)}",
                    }
                ],
            )
            if tool_choice == "discover_research_capabilities"
            else AIMessage(content="Discovery complete.")
        )
        return _BoundModel(self, tool_choice, response)

    def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
        def generate(prompt: Any) -> dict[str, Any]:
            assert schema.__name__ == "ExperimentPlan"
            assert kwargs == {"method": "json_schema", "include_raw": True}
            self.plan_prompts.append(prompt)
            result = self.plans.pop(0)
            if isinstance(result, BaseException):
                raise result
            return {"raw": object(), "parsed": result, "parsing_error": None}

        return RunnableLambda(generate)


def _setup(
    tmp_path: Any, *, budget: int = 2, session_id: str | None = None
) -> tuple[ResearchLifecycle, str]:
    selected_session = session_id or f"session-{uuid4().hex}"
    executor = build_default_executor()
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"), executor
    )
    lifecycle.initialize(_session(session_id=selected_session, budget=budget))
    return lifecycle, selected_session


def _service_call(
    service: ResearchRequestService,
    session_id: str,
    *,
    execution_context: ExecutionContext | None = None,
    idempotency_key: str | None = None,
) -> ResearchSessionRecord:
    return service.compose_and_execute(
        session_id,
        objective="Evaluate a synthetic signal against the target.",
        context="Use only this small synthetic dataset; do not infer real-world outcomes.",
        execution_context=execution_context or _execution_context(),
        hypothesis_ids=[HYPOTHESIS_ID],
        idempotency_key=idempotency_key,
    )


def test_dynamic_plan_is_submitted_once_through_lifecycle_and_persisted(tmp_path: Any) -> None:
    lifecycle, session_id = _setup(tmp_path)
    model = _FakeModel([_plan_payload()])
    service = ResearchRequestService(lifecycle, model)
    submissions: list[tuple[Any, Any, Any]] = []
    execute = lifecycle.execute

    def capture_execute(received_session: str, plan: Any, context: Any, **kwargs: Any) -> Any:
        submissions.append((received_session, plan, context))
        return execute(received_session, plan, context, **kwargs)

    lifecycle.execute = capture_execute  # type: ignore[method-assign]
    context = _execution_context()

    result = service.compose_and_execute(
        session_id,
        objective="Evaluate a synthetic signal against the target.",
        context="Use synthetic data only.",
        execution_context=context,
        hypothesis_ids=[HYPOTHESIS_ID],
    )

    assert len(submissions) == 1
    submitted_session, submitted_plan, submitted_context = submissions[0]
    experiment = result.experiments[0]
    assert submitted_session == session_id
    assert submitted_plan == experiment.plan
    pd.testing.assert_frame_equal(submitted_context.dataset, context.dataset)
    assert submitted_context.dataset is not context.dataset
    assert result.experiments[0].execution_status == "succeeded"
    assert result.experiments[0].metrics["step_results"]["signal"]["ok"] is True
    assert result.experiments[0].input_artifacts[0].retained is True
    assert result.experiments[0].output_artifacts[0].retained is True
    assert result.evidence[0].originating_experiment_id == experiment.experiment_id
    assert result.evidence[0].stance == "inconclusive"
    assert result.remaining_execution_budget == 1
    assert model.bindings == []
    planning_context = model.plan_prompts[0].to_messages()[1].content
    assert "signal.evaluate" in planning_context


def test_composer_receives_same_session_dataset_features_and_execution_registry(
    tmp_path: Any,
) -> None:
    lifecycle, session_id = _setup(tmp_path)
    model = _FakeModel([_plan_payload()])
    service = ResearchRequestService(lifecycle, model)
    context = _execution_context()

    result = _service_call(service, session_id, execution_context=context)

    assert result.experiments[0].input_dataset_ids == [context.dataset_id]
    assert result.experiments[0].plan.dataset_id == context.dataset_id
    # The composer searches the full live registry before plan generation.
    discovered = model.plan_prompts[0].to_messages()[1].content
    assert "signal.evaluate" in discovered
    # Discovery is query-filtered, while the full operation library remains live/searchable.
    assert "model.fit_ridge" in lifecycle.operation_registry.names()


def test_service_passes_exact_lifecycle_registry_and_dataset_to_composer(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    lifecycle, session_id = _setup(tmp_path)
    context = _execution_context()
    observed: dict[str, Any] = {}
    expected_plan = ExperimentPlan.model_validate(_plan_payload())

    class RecordingComposer:
        def __init__(self, _model: Any, registry: Any, **_kwargs: Any) -> None:
            observed["registry"] = registry

        def compose(self, **kwargs: Any) -> ExperimentPlan:
            observed.update(kwargs)
            return expected_plan

    monkeypatch.setattr(request_service_module, "DynamicPlanComposer", RecordingComposer)
    service = ResearchRequestService(lifecycle, model=object())
    result = _service_call(service, session_id, execution_context=context)

    assert observed["registry"] is lifecycle.operation_registry
    assert observed["dataset"] is not context.dataset
    pd.testing.assert_frame_equal(observed["dataset"], context.dataset)
    assert observed["feature_columns"] == context.feature_columns
    assert observed["feature_columns"] is not context.feature_columns
    assert observed["dataset_id"] == context.dataset_id
    assert result.experiments[0].plan == expected_plan


def test_composition_failure_does_not_submit_or_consume_budget(tmp_path: Any) -> None:
    lifecycle, session_id = _setup(tmp_path)
    model = _FakeModel([_plan_payload(operation="not.registered")])
    service = ResearchRequestService(lifecycle, model, max_repair_attempts=0)
    initial = lifecycle.get(session_id)

    with pytest.raises(PlanRepairExhaustedError):
        _service_call(service, session_id)

    current = lifecycle.get(session_id)
    assert current.state_version == initial.state_version
    assert current.lifecycle_status == "active"
    assert current.stopping_reason is None
    assert current.remaining_execution_budget == initial.remaining_execution_budget
    assert current.experiments == []
    assert [entry["version"] for entry in lifecycle.history(session_id)] == [0]


def test_session_dataset_mismatch_fails_before_discovery_or_execution(tmp_path: Any) -> None:
    lifecycle, session_id = _setup(tmp_path)
    model = _FakeModel([_plan_payload()])
    service = ResearchRequestService(lifecycle, model)
    context = _execution_context(dataset_id="another-dataset")

    with pytest.raises(
        ResearchLifecycleError,
        match="not declared by the requested research session",
    ):
        _service_call(service, session_id, execution_context=context)

    assert model.bindings == []
    assert lifecycle.get(session_id).remaining_execution_budget == 2


def test_lifecycle_budget_rejection_propagates_without_experiment_record(tmp_path: Any) -> None:
    lifecycle, session_id = _setup(tmp_path, budget=0)
    service = ResearchRequestService(lifecycle, _FakeModel([_plan_payload()]))
    initial = lifecycle.get(session_id)

    with pytest.raises(ResearchLifecycleError, match="execution budget exhausted"):
        _service_call(service, session_id)

    current = lifecycle.get(session_id)
    assert current.state_version == initial.state_version + 1
    assert current.lifecycle_status == "stopped"
    assert current.stopping_reason == "execution budget exhausted"
    assert current.experiments == []
    assert current.remaining_execution_budget == 0


def test_execution_failure_is_propagated_and_lifecycle_records_failed_status(tmp_path: Any) -> None:
    lifecycle, session_id = _setup(tmp_path)
    registry = lifecycle.operation_registry
    assert registry is not None

    def fail(_context: Any, _inputs: Any) -> Any:
        raise RuntimeError("synthetic execution failure")

    registry.register(
        OperationDefinition(
            name="test.lifecycle_failure",
            handler=fail,
            description="Fails deterministically after lifecycle submission.",
            output_keys=frozenset({"result"}),
        )
    )
    lifecycle.executor.register_operation("test.lifecycle_failure", fail)
    model = _FakeModel([_plan_payload(operation="test.lifecycle_failure")])
    service = ResearchRequestService(lifecycle, model, max_repair_attempts=0)

    with pytest.raises(ResearchExecutionError, match="was recorded"):
        _service_call(service, session_id)

    failed = lifecycle.get(session_id)
    assert failed.experiments[0].execution_status == "failed"
    assert "synthetic execution failure" in failed.experiments[0].failure_details
    assert failed.evidence[0].stance == "inconclusive"
    assert failed.remaining_execution_budget == 1


def test_repeated_idempotency_key_is_rejected_before_second_execution(
    tmp_path: Any,
) -> None:
    lifecycle, session_id = _setup(tmp_path, budget=3)
    model = _FakeModel([_plan_payload(), _plan_payload()])
    service = ResearchRequestService(lifecycle, model)

    first = _service_call(service, session_id, idempotency_key="same-client-request")
    assert first.remaining_execution_budget == 2
    with pytest.raises(
        ResearchLifecycleError,
        match="idempotency key already belongs to a different experiment request",
    ):
        _service_call(service, session_id, idempotency_key="same-client-request")

    current = lifecycle.get(session_id)
    assert len(current.experiments) == 1
    assert current.remaining_execution_budget == 2
    assert len(model.plan_prompts) == 2
