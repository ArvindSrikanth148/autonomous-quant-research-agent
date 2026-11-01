from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from quant_agent.research.dynamic_plan_composer import (
    DynamicPlanComposer,
    PlanRepairExhaustedError,
    ToolInteractionError,
)
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry
from quant_agent.research.plan_generator import PlanOutputError, PlanProviderError
from quant_agent.research.plan_validator import PlanValidationError
from quant_agent.schemas.execution import ExperimentPlan

DATASET_ID = "synthetic-composer-test"


def _must_not_execute(_context: Any, _inputs: Any) -> Any:
    raise AssertionError("composition must never execute registered operation handlers")


def _registry() -> OperationRegistry:
    registry = OperationRegistry()
    registry.register(
        OperationDefinition(
            name="synthetic.make_signal",
            handler=_must_not_execute,
            description="Create a signal from synthetic data.",
            output_keys=frozenset({"signal"}),
            output_types={"signal": "series"},
        )
    )
    registry.register(
        OperationDefinition(
            name="synthetic.measure_signal",
            handler=_must_not_execute,
            required_inputs=frozenset({"signal"}),
            optional_inputs=frozenset({"method"}),
            description="Measure a provided signal.",
            output_keys=frozenset({"score"}),
            input_types={"signal": "series"},
            output_types={"score": "scalar"},
        )
    )
    return registry


def _plan_payload(
    *,
    dataset_id: str = DATASET_ID,
    second_operation: str = "synthetic.measure_signal",
    second_inputs: dict[str, Any] | None = None,
    second_dependencies: list[str] | None = None,
    output_steps: list[str] | None = None,
    steps_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    steps = steps_override or [
        {"step_id": "make", "operation": "synthetic.make_signal", "inputs": {}},
        {
            "step_id": "measure",
            "operation": second_operation,
            "inputs": second_inputs or {"signal": {"$ref": "make.signal"}},
            "depends_on": second_dependencies if second_dependencies is not None else ["make"],
        },
    ]
    return {
        "name": "Synthetic two-operation composition",
        "research_question": "Does the generated synthetic signal have a measurable score?",
        "dataset_id": dataset_id,
        "steps": steps,
        "output_steps": output_steps if output_steps is not None else ["measure"],
        "required_capabilities": ["synthetic.make_signal", second_operation],
    }


def _discovery_call(
    *, name: str = "discover_research_capabilities", args: Any = None, call_id: Any = "call-1"
) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {} if args is None else args, "id": call_id}],
    )


class _BoundModel:
    def __init__(self, response: Any, owner: _FakeModel, tool_choice: Any) -> None:
        self.response = response
        self.owner = owner
        self.tool_choice = tool_choice

    def invoke(self, messages: Sequence[Any]) -> Any:
        self.owner.invocations.append((self.tool_choice, list(messages)))
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


class _FakeModel:
    def __init__(self, tool_responses: list[Any], plan_results: list[Any]) -> None:
        self.tool_responses = list(tool_responses)
        self.plan_results = list(plan_results)
        self.bindings: list[tuple[list[Any], Any]] = []
        self.invocations: list[tuple[Any, list[Any]]] = []
        self.plan_prompts: list[Any] = []

    def bind_tools(self, tools: list[Any], *, tool_choice: Any = None) -> _BoundModel:
        self.bindings.append((tools, tool_choice))
        response = self.tool_responses.pop(0)
        return _BoundModel(response, self, tool_choice)

    def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
        assert schema is ExperimentPlan
        assert kwargs == {"method": "json_schema", "include_raw": True}

        def generate(prompt_value: Any) -> dict[str, Any]:
            self.plan_prompts.append(prompt_value)
            result = self.plan_results.pop(0)
            if isinstance(result, BaseException):
                raise result
            return {"raw": object(), "parsed": result, "parsing_error": None}

        return RunnableLambda(generate)


def _composer(
    plan_results: list[Any],
    *,
    registry: OperationRegistry | None = None,
    tool_responses: list[Any] | None = None,
    max_tool_calls: int = 3,
    max_repair_attempts: int = 2,
) -> tuple[DynamicPlanComposer, _FakeModel, OperationRegistry]:
    selected_registry = registry or _registry()
    model = _FakeModel(
        tool_responses=tool_responses or [
            _discovery_call(),
            AIMessage(content="Discovered the registered synthetic signal operations."),
        ],
        plan_results=plan_results,
    )
    return (
        DynamicPlanComposer(
            model,
            selected_registry,
            max_tool_calls=max_tool_calls,
            max_repair_attempts=max_repair_attempts,
        ),
        model,
        selected_registry,
    )


def _compose(composer: DynamicPlanComposer) -> ExperimentPlan:
    return composer.compose(
        objective="Measure a synthetic signal using registered reusable operations.",
        context="The local table contains only harmless synthetic values.",
        dataset=pd.DataFrame({"feature": [1.0, 2.0], "target": [0.0, 1.0]}),
        feature_columns=["feature"],
        dataset_id=DATASET_ID,
    )


def _exception_chain(error: BaseException) -> str:
    messages: list[str] = []
    current: BaseException | None = error
    while current is not None:
        messages.append(str(current))
        current = current.__cause__ or current.__context__
    return " ".join(messages)


def test_composes_novel_multi_operation_plan_from_live_registry() -> None:
    composer, model, _registry_value = _composer([_plan_payload()])

    plan = _compose(composer)

    assert isinstance(plan, ExperimentPlan)
    assert [step.operation for step in plan.steps] == [
        "synthetic.make_signal",
        "synthetic.measure_signal",
    ]
    assert plan.steps[1].depends_on == ["make"]
    assert plan.steps[1].inputs == {"signal": {"$ref": "make.signal"}}
    assert plan.output_steps == ["measure"]
    assert len(model.plan_prompts) == 1
    prompt_messages = model.plan_prompts[0].to_messages()
    assert "synthetic.make_signal" in prompt_messages[1].content
    assert "synthetic.measure_signal" in prompt_messages[1].content
    assert '"completed": true' in prompt_messages[1].content
    assert (
        '"discovered_operation_names": '
        '["synthetic.make_signal", "synthetic.measure_signal"]'
        in prompt_messages[1].content
    )
    assert "Compose the requested workflow dynamically" in prompt_messages[0].content


def test_discovery_uses_supplied_live_registry_and_passes_tool_message_back() -> None:
    registry = _registry()
    composer, model, _ = _composer([_plan_payload()], registry=registry)

    plan = _compose(composer)

    assert plan.dataset_id == DATASET_ID
    assert [bound_tool.name for bound_tool in model.bindings[0][0]] == [
        "discover_research_capabilities"
    ]
    assert model.bindings[0][1] == "discover_research_capabilities"
    assert model.bindings[1][1] == "auto"
    assert isinstance(model.invocations[0][1][0], SystemMessage)
    assert isinstance(model.invocations[0][1][1], HumanMessage)
    continuation_messages = model.invocations[1][1]
    assert isinstance(continuation_messages[-2], AIMessage)
    tool_message = continuation_messages[-1]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.tool_call_id == "call-1"
    assert "synthetic.make_signal" in tool_message.content


def test_registry_update_after_composer_construction_is_discovered() -> None:
    registry = _registry()
    composer, model, _ = _composer([_plan_payload()], registry=registry)
    registry.register(
        OperationDefinition(
            name="custom.added_after_construction",
            handler=_must_not_execute,
            description="Newly registered custom capability.",
            output_keys=frozenset({"result"}),
        )
    )

    _compose(composer)

    tool_message = model.invocations[1][1][-1]
    assert "custom.added_after_construction" in tool_message.content


@pytest.mark.parametrize(
    ("responses", "message"),
    [
        ([AIMessage(content="no discovery call")], "initial forced-discovery response"),
        ([_discovery_call(name="synthetic.make_signal")], "unexpected tool call name"),
        ([_discovery_call(args={"surprise": True})], "arguments must be an empty dictionary"),
        ([_discovery_call(call_id=None)], "non-empty id"),
        (
            [
                AIMessage.model_construct(
                    content="",
                    tool_calls=[
                        {"name": "discover_research_capabilities", "id": "missing-args"}
                    ],
                    invalid_tool_calls=[],
                )
            ],
            "arguments must be an empty dictionary",
        ),
        (
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "discover_research_capabilities", "args": {}, "id": "one"},
                        {"name": "discover_research_capabilities", "args": {}, "id": "two"},
                    ],
                )
            ],
            "exceeded max_tool_calls",
        ),
    ],
)
def test_malformed_or_over_limit_tool_calls_fail_safely(
    responses: list[Any], message: str
) -> None:
    composer, model, _ = _composer(
        [_plan_payload()], tool_responses=responses, max_tool_calls=1
    )

    with pytest.raises(ToolInteractionError, match=message):
        _compose(composer)
    assert model.plan_prompts == []


def test_tool_calls_over_limit_on_followup_turn_are_not_invoked() -> None:
    responses = [
        _discovery_call(),
        _discovery_call(call_id="call-2"),
    ]
    composer, model, _ = _composer(
        [_plan_payload()], tool_responses=responses, max_tool_calls=1
    )

    with pytest.raises(ToolInteractionError, match="exceeded max_tool_calls=1"):
        _compose(composer)

    assert len(model.invocations) == 2
    assert model.plan_prompts == []


def test_invalid_tool_call_payload_is_rejected() -> None:
    invalid = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "discover_research_capabilities",
                "args": "{bad",
                "id": "x",
                "error": "parse",
            }
        ],
    )
    composer, _model, _ = _composer([_plan_payload()], tool_responses=[invalid])

    with pytest.raises(ToolInteractionError, match="malformed tool calls"):
        _compose(composer)


@pytest.mark.parametrize(
    ("payload", "error_type", "message"),
    [
        (
            _plan_payload(second_operation="outside.registry"),
            PlanValidationError,
            "Unsupported required capabilities",
        ),
        (
            _plan_payload(
                second_inputs={"signal": {"$ref": "make.signal"}, "unknown": 1}
            ),
            PlanValidationError,
            "unsupported inputs",
        ),
        (
            _plan_payload(second_inputs={"optional_only": "x"}),
            PlanValidationError,
            "missing inputs",
        ),
        (
            _plan_payload(second_inputs={"signal": {"$ref": "make.missing_output"}}),
            PlanValidationError,
            "undeclared output",
        ),
        (
            _plan_payload(second_inputs={"signal": {"$ref": "missing.signal"}}),
            PlanOutputError,
            "unknown step",
        ),
        (
            _plan_payload(second_dependencies=[]),
            PlanOutputError,
            "must declare referenced step",
        ),
        (
            _plan_payload(
                steps_override=[
                    {
                        "step_id": "first",
                        "operation": "synthetic.make_signal",
                        "depends_on": ["second"],
                    },
                    {
                        "step_id": "second",
                        "operation": "synthetic.measure_signal",
                        "inputs": {"signal": {"$ref": "first.signal"}},
                        "depends_on": ["first"],
                    },
                ],
                output_steps=["second"],
            ),
            PlanOutputError,
            "dependency cycle",
        ),
        (_plan_payload(output_steps=["unknown"]), PlanOutputError, "unknown IDs"),
    ],
)
def test_schema_and_registry_validation_rejections_are_repairable(
    payload: dict[str, Any], error_type: type[BaseException], message: str
) -> None:
    composer, _model, _ = _composer([payload], max_repair_attempts=0)

    with pytest.raises(PlanRepairExhaustedError) as exc_info:
        _compose(composer)

    assert isinstance(exc_info.value.__cause__, error_type)
    assert message in _exception_chain(exc_info.value.__cause__)


def test_dataset_identity_mismatch_is_rejected_even_with_valid_operations() -> None:
    composer, _model, _ = _composer(
        [_plan_payload(dataset_id="a-different-dataset")], max_repair_attempts=0
    )

    with pytest.raises(PlanRepairExhaustedError, match="does not match expected dataset_id"):
        _compose(composer)


def test_repair_replaces_invalid_plan_and_revalidates_complete_result() -> None:
    composer, model, _ = _composer(
        [
            _plan_payload(second_operation="not.registered"),
            _plan_payload(),
        ],
        max_repair_attempts=1,
    )

    plan = _compose(composer)

    assert plan.steps[1].operation == "synthetic.measure_signal"
    assert len(model.plan_prompts) == 2
    repair_context = model.plan_prompts[1].to_messages()[1].content
    assert "Unsupported required capabilities" in repair_context
    assert "previous_plan_json" in repair_context
    assert "not.registered" in repair_context


def test_bare_step_output_string_is_rejected_and_repaired() -> None:
    invalid = _plan_payload(second_inputs={"signal": "make.signal"})
    composer, model, _registry_value = _composer(
        [invalid, _plan_payload()], max_repair_attempts=1
    )

    plan = _compose(composer)

    assert plan.steps[1].inputs["signal"] == {"$ref": "make.signal"}
    assert len(model.plan_prompts) == 2
    repair_context = model.plan_prompts[1].to_messages()[1].content
    assert "bare output reference 'make.signal'" in repair_context


def test_bare_step_output_string_is_rejected_when_repair_budget_is_zero() -> None:
    composer, _model, _registry_value = _composer(
        [_plan_payload(second_inputs={"signal": "make.signal"})],
        max_repair_attempts=0,
    )

    with pytest.raises(PlanRepairExhaustedError) as error:
        _compose(composer)

    assert isinstance(error.value.__cause__, PlanValidationError)
    assert "bare output reference 'make.signal'" in str(error.value.__cause__)


def test_dotted_string_parameters_are_not_treated_as_references() -> None:
    payload = _plan_payload(
        second_inputs={"signal": {"$ref": "make.signal"}, "method": "pearson.v2"}
    )
    composer, _model, _registry_value = _composer([payload], max_repair_attempts=0)

    plan = _compose(composer)

    assert plan.steps[1].inputs["method"] == "pearson.v2"


@pytest.mark.parametrize("max_repairs, plan_results, expected_generations", [
    (0, [_plan_payload(second_operation="bad.operation")], 1),
    (1, [_plan_payload(second_operation="bad.operation")] * 2, 2),
    (2, [_plan_payload(second_operation="bad.operation")] * 3, 3),
])
def test_repair_limit_is_exact(
    max_repairs: int, plan_results: list[Any], expected_generations: int
) -> None:
    composer, model, _ = _composer(plan_results, max_repair_attempts=max_repairs)

    with pytest.raises(PlanRepairExhaustedError):
        _compose(composer)

    assert len(model.plan_prompts) == expected_generations


def test_plan_output_error_can_be_repaired_but_provider_error_is_not_retried() -> None:
    composer, model, _ = _composer(
        [{"not": "a valid plan"}, _plan_payload()], max_repair_attempts=1
    )
    assert _compose(composer).dataset_id == DATASET_ID
    assert len(model.plan_prompts) == 2

    failed_composer, failed_model, _ = _composer(
        [RuntimeError("provider unavailable"), _plan_payload()], max_repair_attempts=1
    )
    with pytest.raises(PlanProviderError) as exc_info:
        _compose(failed_composer)
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert len(failed_model.plan_prompts) == 1


def test_constructor_rejects_invalid_bounds_and_types() -> None:
    registry = _registry()
    model = _FakeModel([_discovery_call(), AIMessage(content="done")], [_plan_payload()])
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_tool_calls"):
            DynamicPlanComposer(model, registry, max_tool_calls=value)
    for value in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_repair_attempts"):
            DynamicPlanComposer(model, registry, max_repair_attempts=value)


def test_compose_rejects_invalid_request_boundary_types() -> None:
    composer, _model, _ = _composer([_plan_payload()])
    with pytest.raises(ValueError, match="objective"):
        composer.compose(
            objective=" ", context="", dataset=pd.DataFrame({"x": [1]}),
            feature_columns=["x"], dataset_id=DATASET_ID,
        )
    with pytest.raises(TypeError, match="feature_columns"):
        composer.compose(
            objective="Research", context="", dataset=pd.DataFrame({"x": [1]}),
            feature_columns="x", dataset_id=DATASET_ID,  # type: ignore[arg-type]
        )
