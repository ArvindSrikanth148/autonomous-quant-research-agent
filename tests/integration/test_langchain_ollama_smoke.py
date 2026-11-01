from __future__ import annotations

import os
from typing import Any

import pandas as pd
import pytest

pytest.importorskip("langchain_ollama")
from langchain_ollama import ChatOllama

from quant_agent.research.dynamic_plan_composer import DynamicPlanComposer
from quant_agent.research.langchain_capabilities import create_research_capability_tool
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry
from quant_agent.research.plan_generator import PlanGenerator
from quant_agent.research.plan_validator import validate_plan
from quant_agent.schemas.execution import ExperimentPlan

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_OLLAMA_SMOKE") != "1",
        reason="set RUN_OLLAMA_SMOKE=1 to run live local Ollama integration tests",
    ),
]


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = "qwen3:4b"
REQUEST_TIMEOUT_SECONDS = 1800


def _chat_model(*, num_predict: int = 512) -> ChatOllama:
    return ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_HOST,
        temperature=0,
        seed=42,
        reasoning=False,
        num_predict=num_predict,
        keep_alive="5m",
        client_kwargs={"timeout": REQUEST_TIMEOUT_SECONDS},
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
            "allow_dynamic_output_keys": False,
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
