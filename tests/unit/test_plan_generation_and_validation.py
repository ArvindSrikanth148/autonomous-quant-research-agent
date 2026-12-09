"""Consolidated behavior-preserving tests: test_plan_generator.py, test_plan_validator.py"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

import quant_agent.research.plan_generator as plan_generator_module
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry
from quant_agent.research.plan_generator import (
    PlanGenerator,
    PlanOutputError,
    PlanProviderError,
)
from quant_agent.research.plan_validator import PlanValidationError, validate_plan
from quant_agent.schemas.execution import ExperimentPlan


# ---- Migrated from test_plan_generator.py ----
def _plan_payload() -> dict[str, Any]:
    return {
        "name": "Generated plan",
        "research_question": "Does the feature predict next-period returns?",
        "dataset_id": "sample-market-data",
        "steps": [
            {
                "step_id": "evaluate",
                "operation": "alpha.cross_sectional_ic",
                "inputs": {"feature": "momentum", "target": "future_return"},
            }
        ],
        "output_steps": ["evaluate"],
    }


class _Runnable:
    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[Any] = []

    def invoke(self, prompt: Any) -> Any:
        self.calls.append(prompt)
        if self.error is not None:
            raise self.error
        return self.result


class _FakePromptValue:
    def __init__(self, messages: list[tuple[str, str]]) -> None:
        self.messages = messages


class _PromptChain:
    def __init__(self, template: _FakeChatPromptTemplate, runnable: _Runnable) -> None:
        self.template = template
        self.runnable = runnable
        self.inputs: list[dict[str, str]] = []

    def invoke(self, inputs: dict[str, str]) -> Any:
        self.inputs.append(inputs)
        messages = [(role, content.format(**inputs)) for role, content in self.template.messages]
        return self.runnable.invoke(_FakePromptValue(messages))


class _FakeChatPromptTemplate:
    instances: list[_FakeChatPromptTemplate] = []

    def __init__(self, messages: list[tuple[str, str]]) -> None:
        self.messages = messages
        self.instances.append(self)

    @classmethod
    def from_messages(cls, messages: list[tuple[str, str]]) -> _FakeChatPromptTemplate:
        return cls(messages)

    def __or__(self, runnable: _Runnable) -> _PromptChain:
        self.chain = _PromptChain(self, runnable)
        return self.chain


class _ChatModel:
    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.runnable = _Runnable(result=result, error=error)
        self.structured_schema: type | None = None
        self.structured_options: dict[str, Any] | None = None

    def with_structured_output(self, schema: type, **kwargs: Any) -> _Runnable:
        self.structured_schema = schema
        self.structured_options = kwargs
        return self.runnable


def _include_raw(parsed: Any, parsing_error: Any = None) -> dict[str, Any]:
    return {"raw": object(), "parsed": parsed, "parsing_error": parsing_error}


@pytest.fixture
def fake_chat_prompt(monkeypatch: pytest.MonkeyPatch) -> type[_FakeChatPromptTemplate]:
    _FakeChatPromptTemplate.instances.clear()
    monkeypatch.setattr(
        plan_generator_module,
        "_chat_prompt_template_type",
        lambda: _FakeChatPromptTemplate,
    )
    return _FakeChatPromptTemplate


def test_chat_model_structured_output_returns_validated_plan_and_separate_messages(
    fake_chat_prompt: type[_FakeChatPromptTemplate],
) -> None:
    model = _ChatModel(result=_include_raw(_plan_payload()))
    generator = PlanGenerator(model)

    objective = "Study signal quality"
    context = "Use daily data."
    plan = generator.generate(objective=objective, context=context)

    assert isinstance(plan, ExperimentPlan)
    assert plan.steps[0].operation == "alpha.cross_sectional_ic"
    assert model.structured_schema is ExperimentPlan
    assert model.structured_options == {"method": "json_schema", "include_raw": True}
    assert len(fake_chat_prompt.instances) == 1
    prompt = fake_chat_prompt.instances[0]
    assert [role for role, _ in prompt.messages] == ["system", "human"]
    assert "quantitative research experiment plans" in prompt.messages[0][1]
    assert "Study signal quality" not in prompt.messages[0][1]
    assert "Use daily data." not in prompt.messages[0][1]
    assert "{objective}" in prompt.messages[1][1]
    assert "{context}" in prompt.messages[1][1]
    assert prompt.chain.inputs == [{"objective": objective, "context": context}]
    assert len(model.runnable.calls) == 1
    prompt_value = model.runnable.calls[0]
    assert isinstance(prompt_value, _FakePromptValue)
    assert prompt_value.messages == [
        ("system", prompt.messages[0][1]),
        (
            "human",
            "Research objective:\nStudy signal quality\n\nResearch context:\nUse daily data.",
        ),
    ]


def test_prestructured_runnable_is_supported() -> None:
    runnable = _Runnable(result=_plan_payload())

    plan = PlanGenerator(runnable).generate(objective="Study signal quality", context="Daily data")

    assert isinstance(plan, ExperimentPlan)
    assert len(runnable.calls) == 1
    assert isinstance(runnable.calls[0], str)
    assert "<research_objective>\nStudy signal quality" in runnable.calls[0]
    assert "<research_context>\nDaily data" in runnable.calls[0]


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (_include_raw(None), "no parsed"),
        (_include_raw(None, ValueError("bad JSON")), "could not be parsed"),
        (_include_raw({"name": "x"}), "failed ExperimentPlan validation"),
        (_include_raw(["not", "a", "plan"]), "expected ExperimentPlan or mapping"),
        ({"raw": object(), "parsed": None}, "invalid include_raw response"),
    ],
)
def test_invalid_structured_output_raises_plan_output_error(
    result: Any,
    message: str,
    fake_chat_prompt: type[_FakeChatPromptTemplate],
) -> None:
    with pytest.raises(PlanOutputError, match=message):
        PlanGenerator(_ChatModel(result=result)).generate(
            objective="Study signal quality", context="Daily data"
        )


def test_plan_validation_error_is_chained(
    fake_chat_prompt: type[_FakeChatPromptTemplate],
) -> None:
    payload = _plan_payload()
    payload["steps"][0]["step_id"] = "invalid id"
    with pytest.raises(PlanOutputError) as exc_info:
        PlanGenerator(_ChatModel(result=_include_raw(payload))).generate(
            objective="Study signal quality", context="Daily data"
        )

    assert isinstance(exc_info.value.__cause__, ValidationError)


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("provider unavailable"), TimeoutError("request timed out")],
)
def test_provider_and_timeout_failures_are_chained_without_retry(
    failure: Exception,
    fake_chat_prompt: type[_FakeChatPromptTemplate],
) -> None:
    model = _ChatModel(error=failure)
    with pytest.raises(PlanProviderError) as exc_info:
        PlanGenerator(model).generate(objective="Study signal quality", context="Daily data")

    assert exc_info.value.__cause__ is failure
    assert len(model.runnable.calls) == 1


def test_generation_has_no_execution_or_lifecycle_side_effects(
    fake_chat_prompt: type[_FakeChatPromptTemplate],
) -> None:
    model = _ChatModel(result=_include_raw(_plan_payload()))
    plan = PlanGenerator(model).generate(objective="Study signal quality", context="Daily data")

    # The only injected interaction is structured model invocation; the returned plan is data.
    assert isinstance(plan, ExperimentPlan)
    assert len(model.runnable.calls) == 1


def test_real_langchain_prompt_composes_with_a_fake_structured_runnable() -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.runnables import RunnableLambda

    seen: list[Any] = []

    class RunnableChatModel:
        def with_structured_output(self, schema: type, **kwargs: Any) -> Any:
            assert schema is ExperimentPlan
            assert kwargs == {"method": "json_schema", "include_raw": True}

            def return_validated_payload(prompt_value: Any) -> dict[str, Any]:
                seen.append(prompt_value)
                return _include_raw(_plan_payload())

            return RunnableLambda(return_validated_payload)

    plan = PlanGenerator(RunnableChatModel()).generate(
        objective="Study synthetic signal quality", context="Use synthetic daily rows only."
    )

    assert isinstance(plan, ExperimentPlan)
    assert len(seen) == 1
    messages = seen[0].to_messages()
    assert [message.type for message in messages] == ["system", "human"]
    assert "quantitative research experiment plans" in messages[0].content
    assert "Study synthetic signal quality" in messages[1].content
    assert "Use synthetic daily rows only." in messages[1].content


def test_real_chat_ollama_structured_output_constructs_without_a_request() -> None:
    pytest.importorskip("langchain_ollama")
    from langchain_core.runnables import Runnable
    from langchain_ollama import ChatOllama

    model = ChatOllama(
        model="qwen3:4b",
        base_url="http://localhost:11434",
        temperature=0,
        client_kwargs={"timeout": 1800},
    )
    structured = model.with_structured_output(
        ExperimentPlan, method="json_schema", include_raw=True
    )

    assert isinstance(structured, Runnable)
    generator = PlanGenerator(model)
    assert isinstance(generator._runnable, Runnable)


# ---- Migrated from test_plan_validator.py ----
"""Tests for plan preflight validation.

Copy to tests/unit/test_plan_validator.py in Project 2, then run:
    python -m pytest -q tests/unit/test_plan_validator.py
"""


def _handler(context, inputs):
    return {"result": 1}


def _registry(output_keys=frozenset({"result"})):
    registry = OperationRegistry()
    registry.register(
        OperationDefinition(
            name="test.operation",
            handler=_handler,
            required_inputs=frozenset(),
            optional_inputs=frozenset({"expression"}),
            description="Test operation",
            output_keys=output_keys,
        )
    )
    return registry


def _plan(inputs=None, operation="test.operation"):
    return ExperimentPlan(
        name="Validator test",
        research_question="Does preflight validation work?",
        dataset_id="test-dataset",
        steps=[
            {
                "step_id": "step1",
                "operation": operation,
                "inputs": inputs or {},
                "depends_on": [],
            }
        ],
        output_steps=["step1"],
    )


@pytest.fixture
def dataset():
    return pd.DataFrame({"feature_a": [1.0, 2.0], "target": [0, 1]})


def test_accepts_valid_plan(dataset):
    validate_plan(_plan(), _registry(), dataset=dataset, feature_columns=["feature_a"])


def test_structured_dataframe_inputs_require_a_typed_step_output_reference(dataset):
    registry = OperationRegistry()
    registry.register(OperationDefinition(
        name="test.make_frame",
        handler=lambda _context, _inputs: {"frame": dataset},
        output_keys=frozenset({"frame"}),
        output_types={"frame": "dataframe"},
    ))
    registry.register(OperationDefinition(
        name="test.consume_frame",
        handler=_handler,
        required_inputs=frozenset({"panel"}),
        input_types={"panel": "dataframe"},
        output_keys=frozenset({"result"}),
    ))

    def plan(panel_input):
        return ExperimentPlan(
            name="Typed data reference",
            research_question="Does a typed frame reference pass static plan validation?",
            dataset_id="test-dataset",
            steps=[
                {"step_id": "source", "operation": "test.make_frame", "inputs": {}},
                {"step_id": "consumer", "operation": "test.consume_frame",
                 "inputs": {"panel": panel_input}, "depends_on": ["source"]},
            ],
            output_steps=["consumer"],
        )

    valid = plan({"$ref": "source.frame"})
    validate_plan(valid, registry, dataset=dataset, feature_columns=["feature_a"])

    for literal in ("test-dataset", "panel"):
        with pytest.raises(PlanValidationError, match="expects a dataframe"):
            validate_plan(
                plan(literal), registry, dataset=dataset, feature_columns=["feature_a"]
            )


def test_mapping_typed_inputs_reject_string_values(dataset):
    registry = OperationRegistry()
    registry.register(OperationDefinition(
        name="test.mapping_input",
        handler=_handler,
        required_inputs=frozenset({"expression"}),
        input_types={"expression": "mapping"},
        output_keys=frozenset({"result"}),
    ))
    plan = ExperimentPlan(
        name="Mapping contract",
        research_question="Does a structured expression pass contract validation?",
        dataset_id="test-dataset",
        steps=[{"step_id": "step", "operation": "test.mapping_input",
                "inputs": {"expression": "momentum_5d"}}],
        output_steps=["step"],
    )

    with pytest.raises(PlanValidationError, match="expects a mapping"):
        validate_plan(plan, registry, dataset=dataset, feature_columns=["feature_a"])


def test_rejects_operation_with_no_declared_output_keys(dataset):
    with pytest.raises(PlanValidationError, match="declares no output contract"):
        validate_plan(
            _plan(),
            _registry(output_keys=frozenset()),
            dataset=dataset,
            feature_columns=["feature_a"],
        )


def test_rejects_unknown_operation(dataset):
    with pytest.raises(PlanValidationError, match="Step 'step1'"):
        validate_plan(
            _plan(operation="missing.operation"),
            _registry(),
            dataset=dataset,
            feature_columns=["feature_a"],
        )


def test_rejects_declared_feature_missing_from_dataset(dataset):
    with pytest.raises(PlanValidationError, match="Declared features missing"):
        validate_plan(
            _plan(),
            _registry(),
            dataset=dataset,
            feature_columns=["not_in_dataset"],
        )


def test_rejects_undeclared_feature_reference(dataset):
    plan = _plan({"expression": {"kind": "feature", "feature": "target"}})
    with pytest.raises(PlanValidationError, match="references features outside"):
        validate_plan(plan, _registry(), dataset=dataset, feature_columns=["feature_a"])


def test_accepts_declared_feature_reference(dataset):
    plan = _plan({"expression": {"kind": "feature", "feature": "feature_a"}})
    validate_plan(plan, _registry(), dataset=dataset, feature_columns=["feature_a"])


def test_rejects_nonpositive_max_steps(dataset):
    with pytest.raises(ValueError, match="max_steps must be positive"):
        validate_plan(
            _plan(),
            _registry(),
            dataset=dataset,
            feature_columns=["feature_a"],
            max_steps=0,
        )


def test_rejects_negative_max_steps(dataset):
    with pytest.raises(ValueError, match="max_steps must be positive"):
        validate_plan(
            _plan(),
            _registry(),
            dataset=dataset,
            feature_columns=["feature_a"],
            max_steps=-1,
        )
