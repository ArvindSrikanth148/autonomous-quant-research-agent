from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from langchain_core.runnables import RunnableLambda

from quant_agent.research.dynamic_plan_composer import (
    DynamicPlanComposer,
    PlanRepairExhaustedError,
    ToolInteractionError,
    _repair_reason,
)
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry
from quant_agent.research.plan_generator import PlanOutputError, PlanProviderError
from quant_agent.research.plan_validator import PlanValidationError
from quant_agent.schemas.execution import ExperimentPlan

DATASET_ID = "synthetic-composer-test"


def test_repair_reason_preserves_diagnostic_tail_when_bounded() -> None:
    error = ValueError("generated output " + "x" * 1500 + " invalid dependency must be step_1")

    reason = _repair_reason(error)

    assert len(reason) == 1200
    assert reason.endswith("invalid dependency must be step_1")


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


class _FakeModel:
    def __init__(self, plan_results: list[Any]) -> None:
        self.plan_results = list(plan_results)
        self.plan_prompts: list[Any] = []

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
    max_tool_calls: int = 3,
    max_repair_attempts: int = 2,
) -> tuple[DynamicPlanComposer, _FakeModel, OperationRegistry]:
    selected_registry = registry or _registry()
    model = _FakeModel(plan_results)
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
    assert "trusted_execution_dataset_schema_json" in prompt_messages[1].content
    assert '"declared_feature_columns": ["feature"]' in prompt_messages[1].content
    assert '"completed": true' in prompt_messages[1].content
    assert (
        '"discovered_operation_names": '
        '["synthetic.make_signal", "synthetic.measure_signal"]'
        in prompt_messages[1].content
    )
    assert "Compose the requested workflow dynamically" in prompt_messages[0].content
    assert "column name or dataset identifier" in prompt_messages[0].content


def test_local_discovery_uses_supplied_live_registry_before_plan_generation() -> None:
    registry = _registry()
    composer, model, _ = _composer([_plan_payload()], registry=registry)

    plan = _compose(composer)

    assert plan.dataset_id == DATASET_ID
    planning_messages = model.plan_prompts[0].to_messages()
    assert '"available_operation_count": 2' in planning_messages[1].content
    assert "synthetic.make_signal" in planning_messages[1].content
    assert "synthetic.measure_signal" in planning_messages[1].content


def test_registry_update_after_composer_construction_is_discovered() -> None:
    registry = _registry()
    composer, model, _ = _composer([_plan_payload()], registry=registry)
    registry.register(
        OperationDefinition(
            name="custom.synthetic_signal_measure",
            handler=_must_not_execute,
            description="Newly registered synthetic signal measurement capability.",
            output_keys=frozenset({"result"}),
        )
    )

    _compose(composer)

    planning_context = model.plan_prompts[0].to_messages()[1].content
    assert "custom.synthetic_signal_measure" in planning_context


def test_composer_does_not_require_model_tool_calling_for_capability_search() -> None:
    registry = _registry()
    model = _FakeModel([_plan_payload()])

    class StructuredOutputOnly:
        def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
            return model.with_structured_output(schema, **kwargs)

    composer = DynamicPlanComposer(StructuredOutputOnly(), registry)
    plan = _compose(composer)

    assert plan.dataset_id == DATASET_ID


def test_no_matching_capabilities_fails_before_plan_generation() -> None:
    composer, model, _ = _composer([_plan_payload()])
    with pytest.raises(ToolInteractionError, match="no trusted operations match"):
        composer.compose(
            objective="QZXVQ",
            context="QZXVQ",
            dataset=pd.DataFrame({"feature": [1.0], "target": [1.0]}),
            feature_columns=["feature"],
            dataset_id=DATASET_ID,
        )
    assert model.plan_prompts == []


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
    model = _FakeModel([_plan_payload()])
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
