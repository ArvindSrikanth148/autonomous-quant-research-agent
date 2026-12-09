from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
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


class _ResearchDesignModel:
    def __init__(self) -> None:
        self.response: Any = None
        self.prompt: Any = None
        self.responses: list[Any] = []
        self.prompts: list[Any] = []

    def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
        def generate(prompt: Any) -> dict[str, Any]:
            assert schema.__name__ == "ResearchDesign"
            assert kwargs == {"method": "json_schema", "include_raw": True}
            self.prompt = prompt
            self.prompts.append(prompt)
            response = self.responses.pop(0) if self.responses else self.response
            if isinstance(response, dict) and set(response) == {"raw", "parsed", "parsing_error"}:
                return response
            return {"raw": AIMessage(content=""), "parsed": response, "parsing_error": None}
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


def test_opt_in_research_design_mode_uses_template_output_and_trusted_lifecycle(tmp_path: Any) -> None:
    from quant_agent.schemas.research_design import ResearchDesign

    lifecycle, session_id = _setup(tmp_path)
    model = _ResearchDesignModel()
    model.response = ResearchDesign(
        question="Does the feature relate to the target?",
        hypothesis="The feature is associated with the target.",
        signal={"kind": "feature", "feature": "feature"},
        analyses=[{"template": "predictive_association", "parameters": {"min_observations": 3}}],
    )
    service = ResearchRequestService(lifecycle, model, planning_mode="research_design")
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(["2025-01-01"] * 3 + ["2025-01-02"] * 3),
        "entity": ["A", "B", "C"] * 2,
        "feature": [1.0, 2.0, 3.0, 2.0, 3.0, 4.0],
        "target": [0.1, 0.2, 0.4, 0.2, 0.3, 0.5],
    })
    context = _execution_context(frame)
    result = service.compose_and_execute(
        session_id,
        objective="Evaluate a synthetic signal against the target.",
        context="Synthetic panel supplied for a deterministic integration check.",
        execution_context=context,
        hypothesis_ids=[HYPOTHESIS_ID],
    )
    assert result.experiments[0].execution_status == "succeeded"
    assert result.experiments[0].plan.research_question == "Does the feature relate to the target?"
    assert result.experiments[0].objective == "Evaluate a synthetic signal against the target."
    registered = [item for item in result.hypotheses if item.statement == "The feature is associated with the target."]
    assert len(registered) == 1
    assert registered[0].status == "proposed"
    assert registered[0].hypothesis_id in result.experiments[0].hypothesis_ids
    unchanged, reused_id = lifecycle.register_proposed_hypothesis(
        session_id, "The feature is associated with the target."
    )
    assert reused_id == registered[0].hypothesis_id
    assert len([item for item in unchanged.hypotheses if item.statement == registered[0].statement]) == 1
    assert any(step.operation == "signal.evaluate" for step in result.experiments[0].plan.steps)
    assert "predictive_association" in str(model.prompt)
    assert "signal.evaluate" not in str(model.prompt)
    design_prompt = str(model.prompts[0])
    assert "Signal ports bind to @signal or @signal:NAME" in design_prompt
    assert "never use @features.COLUMN" in design_prompt
    assert "feature column names inside SignalExpression feature leaves" in design_prompt
    assert result.experiments[0].planning_trace["model_invocations"] == 1
    assert result.experiments[0].planning_trace["methodology_revision_events"] == []


def test_saved_phase3f8_session_one_is_normalized_and_compiles(tmp_path: Any) -> None:
    from langchain_core.messages import AIMessage

    from quant_agent.research import run

    trace_path = Path(".local_runs/phase3f8-live-research-01/provider_traces/response-01.json")
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    response_payload = json.loads(trace["raw_body"])
    content = response_payload["choices"][0]["message"]["content"]
    lifecycle, session_id = _setup(tmp_path)
    dataset, metadata, _ = run._load_dataset(Path("data/demo_panel.csv"))
    context = ExecutionContext(
        dataset=dataset,
        dataset_id=DATASET_ID,
        feature_columns=metadata["feature_columns"],
        target_column=metadata["target_column"],
        timestamp_column=metadata["timestamp_column"],
        entity_column=metadata["entity_column"],
    )
    model = _ResearchDesignModel()
    model.responses = [{
        "raw": AIMessage(content=content),
        "parsed": None,
        "parsing_error": ValueError("saved Phase 3F.8 canonical reference failure"),
    }]
    service = ResearchRequestService(lifecycle, model, planning_mode="research_design")
    prepared = service.prepare_plan(
        session_id,
        objective="Investigate predictive usefulness and robustness of short-term signals.",
        context="Frozen synthetic dataset supplied for a historical planner regression.",
        execution_context=context,
    )
    events = prepared.planning_trace["normalization_events"]
    assert any(
        event["original"] == "@features.momentum_5d"
        and event["canonical"] == "@signal"
        for event in events
    )
    assert prepared.plan.research_question == json.loads(content)["question"]
    assert prepared.planning_trace["model_invocations"] == 1
    assert prepared.plan.steps


def test_saved_phase3f8_session_two_revises_then_normalizes_reference(tmp_path: Any) -> None:
    from langchain_core.messages import AIMessage

    from quant_agent.research import run

    def saved_content(number: int) -> str:
        path = Path(
            f".local_runs/phase3f8-live-research-02/provider_traces/response-{number:02d}.json"
        )
        saved = json.loads(path.read_text(encoding="utf-8"))
        body = json.loads(saved["raw_body"])
        return body["choices"][0]["message"]["content"]

    lifecycle, session_id = _setup(tmp_path)
    dataset, metadata, _ = run._load_dataset(Path("data/demo_panel.csv"))
    context = ExecutionContext(
        dataset=dataset,
        dataset_id=DATASET_ID,
        feature_columns=metadata["feature_columns"],
        target_column=metadata["target_column"],
        timestamp_column=metadata["timestamp_column"],
        entity_column=metadata["entity_column"],
    )
    model = _ResearchDesignModel()
    model.responses = [
        {
            "raw": AIMessage(content=saved_content(1)),
            "parsed": None,
            "parsing_error": ValueError("historical initial design for counterfactual"),
        },
        {
            "raw": AIMessage(content=saved_content(2)),
            "parsed": None,
            "parsing_error": ValueError("historical revision reference syntax for counterfactual"),
        },
    ]
    service = ResearchRequestService(lifecycle, model, planning_mode="research_design")
    prepared = service.prepare_plan(
        session_id,
        objective="Investigate predictive usefulness and robustness of short-term signals.",
        context="Frozen synthetic dataset supplied for a historical planner regression.",
        execution_context=context,
    )
    trace = prepared.planning_trace
    assert len(trace["methodology_revision_events"]) == 1
    assert "SCIENTIFIC_RESOURCE_INCOMPATIBILITY" in trace["methodology_revision_events"][0]["trigger"]["code"]
    revision_events = trace["methodology_revision_events"][0]["normalization_events"]
    assert any(
        event["original"] == "signal:momentum_signal"
        and event["canonical"] == "@signal:momentum_signal"
        for event in revision_events
    )
    assert "compare_ic_evaluations" not in trace["selected_templates"]
    assert prepared.planning_trace["model_invocations"] == 2
    assert prepared.plan.steps


def test_explicit_missing_signal_uses_one_science_preserving_operational_correction(
    tmp_path: Any,
) -> None:
    from quant_agent.schemas.research_design import ResearchDesign

    lifecycle, session_id = _setup(tmp_path)
    frame = _dataset().rename(columns={"feature": "reversal_3d"})
    context = ExecutionContext(
        dataset=frame,
        dataset_id=DATASET_ID,
        feature_columns=["reversal_3d"],
        target_column="target",
    )
    original = ResearchDesign(
        question="Is the explicitly named reversal_3d feature associated with the target?",
        hypothesis="The mean daily IC of reversal_3d differs from zero.",
        analyses=[{
            "template": "predictive_association",
            "inputs": {"panel": "@dataset", "signal": "@signal"},
        }],
    )
    corrected = ResearchDesign(
        question=original.question,
        hypothesis=original.hypothesis,
        signal_definitions={"reversal_3d": {"kind": "feature", "feature": "reversal_3d"}},
        analyses=[{
            "template": "predictive_association",
            "inputs": {"panel": "@dataset", "signal": "@signal:reversal_3d"},
        }],
    )
    model = _ResearchDesignModel()
    model.responses = [original, corrected]
    service = ResearchRequestService(lifecycle, model, planning_mode="research_design")
    prepared = service.prepare_plan(
        session_id,
        objective="Check the explicitly identified reversal feature against the target.",
        context="A synthetic panel with the named numeric feature is available.",
        execution_context=context,
    )
    events = prepared.planning_trace["operational_correction_events"]
    assert len(events) == 1
    assert events[0]["scientific_projection_preserved"] is True
    assert prepared.planning_trace["model_invocations"] == 2
    assert prepared.planning_trace["research_design"]["signal_definitions"]["reversal_3d"]


def test_revision_operational_correction_uses_revised_method_as_preservation_baseline(
    tmp_path: Any,
) -> None:
    from quant_agent.schemas.research_design import ResearchDesign

    lifecycle, session_id = _setup(tmp_path)
    question = "Does the feature signal have predictive association in the supplied dataset?"
    hypothesis = "The feature signal has a nonzero mean daily information coefficient."
    initial = ResearchDesign(
        question=question,
        hypothesis=hypothesis,
        signal_definitions={
            "first": {"kind": "feature", "feature": "feature"},
            "second": {"kind": "unary", "operator": "negate", "children":[
                {"kind": "feature", "feature": "feature"}
            ]},
        },
        analyses=[
            {"label": "partition", "template": "temporal_partition",
             "parameters": {"split_date": "2025-01-03"}},
            {"label": "left", "template": "predictive_association",
             "source": "discovery_partition",
             "inputs": {"panel": "partition.discovery_partition", "signal": "@signal:first"}},
            {"label": "right", "template": "predictive_association",
             "source": "validation_partition",
             "inputs": {"panel": "partition.validation_partition", "signal": "@signal:second"}},
            {"label": "paired", "template": "compare_ic_evaluations",
             "inputs": {"left": "left.ic_observations", "right": "right.ic_observations"}},
        ],
    )
    revised = ResearchDesign(
        question=question,
        hypothesis=hypothesis,
        analyses=[{
            "template": "predictive_association",
            "inputs": {"panel": "@dataset", "signal": "@signal"},
        }],
    )
    corrected = ResearchDesign(
        question=question,
        hypothesis=hypothesis,
        signal_definitions={"feature": {"kind": "feature", "feature": "feature"}},
        analyses=[{
            "template": "predictive_association",
            "inputs": {"panel": "@dataset", "signal": "@signal:feature"},
        }],
    )
    model = _ResearchDesignModel()
    model.responses = [initial, revised, corrected]
    service = ResearchRequestService(lifecycle, model, planning_mode="research_design")
    prepared = service.prepare_plan(
        session_id,
        objective="Evaluate the feature signal against the target.",
        context="The feature signal is explicitly named in the research question.",
        execution_context=_execution_context(),
    )
    trace = prepared.planning_trace
    assert len(trace["methodology_revision_events"]) == 1
    assert len(trace["operational_correction_events"]) == 1
    assert trace["operational_correction_events"][0]["scientific_projection_preserved"] is True
    assert trace["research_design"]["analyses"] == corrected.model_dump(mode="json")["analyses"]
    assert trace["selected_templates"] == ["predictive_association"]
    assert trace["model_invocations"] == 3


def test_scientific_composition_incompatibility_uses_one_traced_methodology_revision(tmp_path: Any) -> None:
    from quant_agent.schemas.research_design import ResearchDesign

    lifecycle, session_id = _setup(tmp_path)
    question = "Compare the two supplied signal ICs over shared dates."
    hypothesis = "The first supplied signal has a higher paired daily IC than the second."
    signals = {
        "first": {"kind": "feature", "feature": "feature"},
        "second": {"kind": "unary", "operator": "negate", "children": [
            {"kind": "feature", "feature": "feature"}
        ]},
    }
    invalid = ResearchDesign(
        question=question,
        hypothesis=hypothesis,
        signal_definitions=signals,
        analyses=[
            {"label": "split", "template": "temporal_partition",
             "parameters": {"split_date": "2025-01-03"}},
            {"label": "left", "template": "predictive_association",
             "source": "discovery_partition",
             "inputs": {"panel": "split.discovery_partition", "signal": "@signal:first"}},
            {"label": "right", "template": "predictive_association",
             "source": "validation_partition",
             "inputs": {"panel": "split.validation_partition", "signal": "@signal:second"}},
            {"label": "paired", "template": "compare_ic_evaluations",
             "inputs": {"left": "left.ic_observations", "right": "right.ic_observations"}},
        ],
    )
    revised = ResearchDesign(
        question=question,
        hypothesis=hypothesis,
        signal_definitions=signals,
        analyses=[
            {"label": "left", "template": "predictive_association",
             "inputs": {"panel": "@dataset", "signal": "@signal:first"}},
            {"label": "right", "template": "predictive_association",
             "inputs": {"panel": "@dataset", "signal": "@signal:second"}},
            {"label": "paired", "template": "compare_ic_evaluations",
             "inputs": {"left": "left.ic_observations", "right": "right.ic_observations"}},
        ],
    )
    model = _ResearchDesignModel()
    revised_payload = revised.model_dump(mode="json")
    revised_payload["analyses"][0]["inputs"]["signal"] = "signal:first"
    model.responses = [invalid, revised_payload]
    service = ResearchRequestService(lifecycle, model, planning_mode="research_design")
    prepared = service.prepare_plan(
        session_id,
        objective="Compare two predictive signal methods using the declared synthetic panel.",
        context="Two candidate signals are available on the supplied panel.",
        execution_context=_execution_context(),
    )
    event = prepared.planning_trace["methodology_revision_events"][0]
    assert len(model.prompts) == 2
    assert "SCIENTIFIC_RESOURCE_INCOMPATIBILITY" in str(model.prompts[1])
    revision_prompt = str(model.prompts[1])
    assert "Signal inputs bind to @signal or @signal:NAME" in revision_prompt
    assert "Do not omit the @ prefix from signal aliases" in revision_prompt
    assert "never @features.COLUMN" in revision_prompt
    assert event["scientific_question_and_hypothesis_preserved"] is True
    assert event["normalization_events"]
    assert any(
        item["original"] == "signal:first" and item["canonical"] == "@signal:first"
        for item in event["normalization_events"]
    )
    assert event["revised_design"]["analyses"] == revised.model_dump(mode="json")["analyses"]
    assert prepared.plan.research_question == question
    assert prepared.planning_trace["model_invocations"] == 2
    assert prepared.planning_trace["research_design"]["hypothesis"] == hypothesis


def test_methodology_revision_cannot_change_question_and_failed_revision_trace_is_persisted(
    tmp_path: Any,
) -> None:
    from quant_agent.schemas.research_design import ResearchDesign

    lifecycle, session_id = _setup(tmp_path)
    question = "Compare the two supplied signal ICs over shared dates."
    hypothesis = "The first supplied signal has a higher paired daily IC than the second."
    design = ResearchDesign(
        question=question,
        hypothesis=hypothesis,
        signal_definitions={
            "first": {"kind": "feature", "feature": "feature"},
            "second": {"kind": "unary", "operator": "negate", "children": [
                {"kind": "feature", "feature": "feature"}
            ]},
        },
        analyses=[
            {"label": "split", "template": "temporal_partition",
             "parameters": {"split_date": "2025-01-03"}},
            {"label": "left", "template": "predictive_association",
             "source": "discovery_partition",
             "inputs": {"panel": "split.discovery_partition", "signal": "@signal:first"}},
            {"label": "right", "template": "predictive_association",
             "source": "validation_partition",
             "inputs": {"panel": "split.validation_partition", "signal": "@signal:second"}},
            {"label": "paired", "template": "compare_ic_evaluations",
             "inputs": {"left": "left.ic_observations", "right": "right.ic_observations"}},
        ],
    )
    changed = design.model_copy(update={"question": "This revision silently changes the question."})
    model = _ResearchDesignModel()
    model.responses = [design, changed]
    service = ResearchRequestService(lifecycle, model, planning_mode="research_design")
    with pytest.raises(ResearchLifecycleError, match="could not be compiled"):
        service.prepare_plan(
            session_id,
            objective="Compare two predictive signal methods using the declared synthetic panel.",
            context="Two candidate signals are available on the supplied panel.",
            execution_context=_execution_context(),
        )
    blocked = lifecycle.get(session_id).research_knowledge.blocked_proposals[-1]
    trace = blocked.planning_trace
    assert trace["original_research_design"]["question"] == question
    event = trace["methodology_revision_events"][0]
    assert event["revised_design"]["question"] == changed.question
    assert event["scientific_question_and_hypothesis_preserved"] is False
    assert event["prompt_messages"]


def test_changed_allowlisted_context_resource_invalidates_prepared_fingerprint(tmp_path: Any) -> None:
    lifecycle, session_id = _setup(tmp_path)
    model = _FakeModel([_plan_payload()])
    service = ResearchRequestService(lifecycle, model)
    context = _execution_context()
    context.context_resources = {"auxiliary": context.dataset.copy()}
    prepared = service.prepare_plan(
        session_id,
        objective="Evaluate a synthetic signal against the target.",
        context="Use only this small synthetic dataset.",
        execution_context=context,
    )
    altered = context.dataset.copy()
    altered.loc[0, "feature"] += 1
    context.context_resources = {"auxiliary": altered}
    with pytest.raises(
        ResearchLifecycleError, match="execution dataset or feature contract changed"
    ):
        service.validate_prepared_plan(session_id, prepared, context)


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


def test_decomposed_research_design_mode_is_opt_in_and_uses_independent_injected_stages(tmp_path: Any) -> None:
    from quant_agent.research.scientific_templates import ScientificTemplateRegistry

    class StageModel:
        def __init__(self, response: Any) -> None:
            self.response = response
            self.calls = 0

        def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
            assert kwargs == {"method": "json_schema", "include_raw": False}
            self.calls += 1
            return RunnableLambda(lambda _: self.response)

    lifecycle, session_id = _setup(tmp_path)
    scientist = StageModel({"status": "ready", "question": "Does the available feature predict the synthetic outcome?",
        "rationale": "This tests predictive association with the declared target.", "steps": ["Evaluate the available feature."]})
    composer = StageModel({"methods": [{"id": "evaluation", "template": "predictive_association"}],
        "signals": [{"name": "available_feature", "formula": "feature"}],
        "step_implementations": {"S1": ["signal:available_feature", "method:evaluation"]}})
    resolver = StageModel({})
    service = ResearchRequestService(lifecycle, object(), planning_mode="decomposed_research_design",
        scientific_reasoner=scientist, method_composer=composer, ambiguity_resolver=resolver,
        decomposed_template_registry=ScientificTemplateRegistry())
    panel = pd.DataFrame([{"timestamp": day, "entity": f"S{i}", "feature": float(i + day),
        "target": float(i * 0.1 + day * 0.01)} for day in range(6) for i in range(4)],
        index=None)
    panel["timestamp"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(panel["timestamp"], unit="D")
    execution_context = ExecutionContext(panel, DATASET_ID, ["feature"], "target", "timestamp", "entity")
    prepared = service.prepare_plan(session_id, objective="Evaluate whether the feature predicts the target.",
        context="Small deterministic fixture.", execution_context=execution_context)
    assert prepared.planning_trace["planning_mode"] == "decomposed_research_design"
    assert prepared.planning_trace["model_invocations"] == 2
    assert len(prepared.planning_trace["stages"]) == 2
    assert prepared.planning_trace["llm3"]["invoked"] is False
    assert scientist.calls == composer.calls == 1 and resolver.calls == 0
    assert prepared.plan.steps
    completed = service.execute_prepared_plan(session_id, prepared, execution_context,
        hypothesis_ids=[HYPOTHESIS_ID], objective="Evaluate whether the feature predicts the target.")
    assert completed.experiments[-1].execution_status == "succeeded"
    assert completed.evidence[-1].originating_experiment_id == completed.experiments[-1].experiment_id
    assert scientist.calls == composer.calls == 1 and resolver.calls == 0
