from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from langchain_core.runnables import RunnableLambda

from quant_agent.research.dynamic_plan_composer import (
    DynamicPlanComposer,
    PlanRepairExhaustedError,
    _repair_reason,
    _repair_unambiguous_typed_references,
)
from quant_agent.research.operation_registry import (
    OperationDefinition,
    OperationRegistry,
    build_builtin_registry,
)
from quant_agent.research.plan_generator import PlanOutputError, PlanProviderError
from quant_agent.research.plan_validator import PlanValidationError
from quant_agent.schemas.execution import ExperimentPlan

DATASET_ID = "synthetic-composer-test"


def test_retry_omits_invalid_literal_for_optional_context_dataframe() -> None:
    plan = ExperimentPlan(
        name="Context signal",
        research_question="Evaluate a supplied reversal signal feature.",
        dataset_id=DATASET_ID,
        steps=[
            {
                "step_id": "signal",
                "operation": "signal.evaluate",
                "inputs": {
                    "expression": {"kind": "feature", "feature": "reversal_signal"},
                    "dataset": DATASET_ID,
                },
            },
            {
                "step_id": "ic",
                "operation": "stats.cross_sectional_ic",
                "inputs": {"signal": {"$ref": "signal.signal"}},
            },
        ],
    )

    repaired, changes = _repair_unambiguous_typed_references(
        plan, build_builtin_registry()
    )

    assert "dataset" not in repaired.steps[0].inputs
    assert repaired.steps[1].depends_on == ["signal"]
    assert any(
        change.get("reason") == "omitted invalid string for an optional structured input"
        for change in changes
    )


def test_repair_reason_preserves_diagnostic_tail_when_bounded() -> None:
    error = ValueError("generated output " + "x" * 1500 + " invalid dependency must be step_1")

    reason = _repair_reason(error)

    assert len(reason) == 1200
    assert reason.endswith("invalid dependency must be step_1")


def test_rejected_raw_model_proposal_is_retained_in_planning_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quant_agent.research.dynamic_plan_composer as composer_module

    class FakePlanGenerator:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def generate(self, **_kwargs: Any) -> ExperimentPlan:
            raise PlanOutputError("malformed plan", raw_output='{"steps": []}')

    monkeypatch.setattr(composer_module, "PlanGenerator", FakePlanGenerator)
    composer = _composer([], max_repair_attempts=0)[0]

    with pytest.raises(PlanRepairExhaustedError) as exc_info:
        _compose(composer)

    attempt = exc_info.value.planning_trace["proposal_attempts"][0]
    assert attempt["raw_output"] == '{"steps": []}'
    assert attempt["result"] == "rejected"


def test_malformed_proposal_is_included_in_bounded_repair_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quant_agent.research.dynamic_plan_composer as composer_module

    contexts: list[str] = []

    class FakePlanGenerator:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.calls = 0

        def generate(self, *, objective: str, context: str) -> ExperimentPlan:
            contexts.append(context)
            self.calls += 1
            if self.calls == 1:
                raise PlanOutputError(
                    "invalid reference dependency", raw_output=(
                        '{"steps":[{"step_id":"test",'
                        '"inputs":{"signal":"step.signal"}}]}'
                    )
                )
            return ExperimentPlan.model_validate(_plan_payload())

    monkeypatch.setattr(composer_module, "PlanGenerator", FakePlanGenerator)
    composer = _composer([])[0]

    plan = _compose(composer)

    assert isinstance(plan, ExperimentPlan)
    assert len(contexts) == 2
    assert "Rejected model proposal" in contexts[1]
    assert '"signal":"step.signal"' in contexts[1]
    assert "invalid reference dependency" in contexts[1]
    assert "correction specialist" in contexts[1]
    assert "dataset schema block is descriptive metadata" in contexts[0]
    assert "A Series input requires a Series output" in contexts[0]


def test_slash_in_step_reference_gets_specific_bounded_repair_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import quant_agent.research.dynamic_plan_composer as composer_module

    contexts: list[str] = []

    class FakePlanGenerator:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.calls = 0

        def generate(self, *, objective: str, context: str) -> ExperimentPlan:
            contexts.append(context)
            self.calls += 1
            if self.calls == 1:
                raise PlanOutputError(
                    "Step 'measure' references unknown step 'make/signal'",
                    raw_output=(
                        '{"steps":[{"step_id":"measure","inputs":'
                        '{"signal":{"$ref":"make/signal"}}}]}'
                    ),
                )
            return ExperimentPlan.model_validate(_plan_payload())

    monkeypatch.setattr(composer_module, "PlanGenerator", FakePlanGenerator)
    composer = _composer([])[0]

    assert isinstance(_compose(composer), ExperimentPlan)
    assert len(contexts) == 2
    assert "uses a slash, which becomes part of an unknown step ID" in contexts[1]
    assert 'write make.signal inside the $ref object' in contexts[1]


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
    assert "ROLE: Quantitative experiment designer" in prompt_messages[0].content
    assert "falsifiable" in prompt_messages[0].content
    assert "EXECUTION CONTRACT" in prompt_messages[0].content
    assert "dataset IDs, column names, or feature names substituted as values" in prompt_messages[0].content
    rendered = composer.planning_trace["proposal_attempts"][0]["rendered_prompt"]
    assert rendered["messages"][0]["content"] == prompt_messages[0].content
    assert rendered["character_count"] > 0


def test_follow_up_prompt_exposes_dataset_bounds_and_typed_compatibility() -> None:
    composer, model, _ = _composer([_plan_payload()])
    dates = pd.date_range("2025-02-01", periods=3, freq="D")
    composer.compose(
        objective="Continue testing the synthetic measurable signal.",
        context="The prior experiment is inconclusive; test a remaining uncertainty.",
        dataset=pd.DataFrame({
            "timestamp": dates,
            "entity": ["A", "B", "A"],
            "feature": [1.0, 2.0, 3.0],
            "target": [0.1, 0.2, 0.3],
        }),
        feature_columns=["feature"],
        dataset_id=DATASET_ID,
        timestamp_column="timestamp",
        entity_column="entity",
        target_column="target",
        planning_stage="follow_up",
    )

    messages = model.plan_prompts[0].to_messages()
    system = messages[0].content
    human = messages[1].content
    assert "Adaptive quantitative research strategist" in system
    assert "another execution is not necessarily research progress" in system.lower()
    assert "FOLLOW-UP AFTER INCONCLUSIVE EVIDENCE" in system
    assert "precise reason the evidence is inconclusive" in system
    assert '"timestamp_min": "2025-02-01T00:00:00"' in human
    assert '"timestamp_max": "2025-02-03T00:00:00"' in human
    assert '"compatible_producers"' in human
    assert '"operation": "synthetic.make_signal"' in human


@pytest.mark.parametrize(
    ("research_state", "required_guidance"),
    [
        ("successful", "FOLLOW-UP AFTER SUCCESSFUL EXECUTION"),
        ("inconclusive", "FOLLOW-UP AFTER INCONCLUSIVE EVIDENCE"),
        ("contradictory", "FOLLOW-UP AFTER CONTRADICTORY EVIDENCE"),
        ("execution_failure", "FOLLOW-UP AFTER TECHNICAL EXECUTION FAILURE"),
    ],
)
def test_follow_up_planner_prompt_changes_with_persisted_research_state(
    research_state: str,
    required_guidance: str,
) -> None:
    composer, model, _ = _composer([_plan_payload()])
    composer.compose(
        objective="Address the remaining uncertainty in this synthetic experiment.",
        context="Prior experiment and persisted evidence are included for review.",
        dataset=pd.DataFrame({"feature": [1.0, 2.0], "target": [0.0, 1.0]}),
        feature_columns=["feature"],
        dataset_id=DATASET_ID,
        planning_stage="follow_up",
        research_state=research_state,
    )

    system = model.plan_prompts[0].to_messages()[0].content
    assert "Adaptive quantitative research strategist" in system
    assert required_guidance in system
    assert "another execution is not necessarily research progress" in system.lower()


def test_local_discovery_uses_supplied_live_registry_before_plan_generation() -> None:
    registry = _registry()
    composer, model, _ = _composer([_plan_payload()], registry=registry)

    plan = _compose(composer)

    assert plan.dataset_id == DATASET_ID
    planning_messages = model.plan_prompts[0].to_messages()
    assert '"available_operation_count": 2' in planning_messages[1].content
    assert "synthetic.make_signal" in planning_messages[1].content
    assert "synthetic.measure_signal" in planning_messages[1].content


def test_follow_up_discovery_uses_prior_interpreter_evidence_terms() -> None:
    from quant_agent.adapters.project1_operations import build_composable_registry

    composer, _, _ = _composer(
        [], registry=build_composable_registry(include_builtin=True)
    )
    context = (
        "<caller_context>Use the deterministic synthetic panel.</caller_context>\n"
        "<prior_interpretation_json>"
        '{"decision":"continue","next_research_question":"Investigate whether short-term '
        'reversal predicts future returns.","rationale":"The descriptive IC results require '
        'permutation testing to assess statistical significance.","unresolved_questions":[]}'
        "</prior_interpretation_json>\n"
        "<persisted_research_context_json>{\"metrics\":{}}</persisted_research_context_json>"
    )

    capabilities, summary = composer._discover(
        "Investigate whether short-term reversal predicts future returns.", context
    )

    discovered = {item["name"] for item in capabilities}
    assert "stats.permutation_test" in discovered
    assert "permutation testing" in summary["query"]
    assert "persisted_research_context_json" not in summary["query"]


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


def test_lexical_miss_falls_back_to_live_registry_before_plan_generation() -> None:
    composer, model, _ = _composer([_plan_payload()])
    plan = composer.compose(
        objective="QZXVQ",
        context="QZXVQ",
        dataset=pd.DataFrame({"feature": [1.0], "target": [1.0]}),
        feature_columns=["feature"],
        dataset_id=DATASET_ID,
    )
    assert plan.dataset_id == DATASET_ID
    assert len(model.plan_prompts) == 1
    assert '"full_registry_fallback": true' in model.plan_prompts[0].to_messages()[1].content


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
    assert exc_info.value.planning_trace["proposal_attempts"]
    assert exc_info.value.planning_trace["proposal_attempts"][0]["result"] == "rejected"


def test_dataset_identity_mismatch_is_rejected_even_with_valid_operations() -> None:
    composer, _model, _ = _composer(
        [_plan_payload(dataset_id="a-different-dataset")], max_repair_attempts=0
    )

    with pytest.raises(PlanRepairExhaustedError, match="does not match expected dataset_id"):
        _compose(composer)


def test_schema_canonicalizes_dependency_from_explicit_reference() -> None:
    composer, _model, _ = _composer(
        [_plan_payload(second_dependencies=[])], max_repair_attempts=0
    )

    plan = _compose(composer)

    assert plan.steps[1].depends_on == ["make"]
    assert plan.steps[1].inputs["signal"] == {"$ref": "make.signal"}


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


def test_repair_attempt_normalizes_only_unambiguous_typed_bare_reference() -> None:
    invalid_initial = _plan_payload(second_operation="missing.operation")
    repair_with_bare_reference = _plan_payload(
        second_inputs={"signal": "make.signal"}
    )
    composer, model, _registry_value = _composer(
        [invalid_initial, repair_with_bare_reference], max_repair_attempts=1
    )

    plan = _compose(composer)

    assert plan.steps[1].inputs["signal"] == {"$ref": "make.signal"}
    assert len(model.plan_prompts) == 2
    assert composer.planning_trace["proposal_attempts"][1]["reference_repairs"] == [
        {"step_id": "measure", "input": "signal", "reference": "make.signal"}
    ]


def test_repair_attempt_corrects_unambiguous_output_placeholder_reference() -> None:
    invalid_initial = _plan_payload(second_operation="missing.operation")
    repair_with_placeholder = _plan_payload(
        second_inputs={"signal": {"$ref": "make.output_signal"}}
    )
    composer, _model, _registry_value = _composer(
        [invalid_initial, repair_with_placeholder], max_repair_attempts=1
    )

    plan = _compose(composer)

    assert plan.steps[1].inputs["signal"] == {"$ref": "make.signal"}
    assert composer.planning_trace["proposal_attempts"][1]["reference_repairs"] == [
        {
            "step_id": "measure",
            "input": "signal",
            "reference": "make.output_signal",
            "corrected_reference": "make.signal",
        }
    ]


def test_repair_attempt_resolves_unique_typed_output_without_reference_syntax() -> None:
    invalid_initial = _plan_payload(second_operation="missing.operation")
    repair_with_output_name = _plan_payload(second_inputs={"signal": "candidate_signal"})
    composer, _model, _registry_value = _composer(
        [invalid_initial, repair_with_output_name], max_repair_attempts=1
    )

    plan = _compose(composer)

    assert plan.steps[1].inputs["signal"] == {"$ref": "make.signal"}
    assert composer.planning_trace["proposal_attempts"][1]["reference_repairs"][0][
        "reference"
    ] == "candidate_signal"


def test_repair_attempt_fills_missing_typed_input_from_unique_dependency_output() -> None:
    invalid_initial = _plan_payload(second_operation="missing.operation")
    repair_missing_input = _plan_payload(
        steps_override=[
            {"step_id": "make", "operation": "synthetic.make_signal", "inputs": {}},
            {
                "step_id": "measure",
                "operation": "synthetic.measure_signal",
                "inputs": {},
                "depends_on": ["make"],
            },
        ]
    )
    composer, _model, _registry_value = _composer(
        [invalid_initial, repair_missing_input], max_repair_attempts=1
    )

    plan = _compose(composer)

    assert plan.steps[1].inputs["signal"] == {"$ref": "make.signal"}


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
