"""Compose and validate dynamic experiment plans without executing operations."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from quant_agent.research.langchain_capabilities import create_research_capability_tool
from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.research.plan_generator import (
    PlanGenerationError,
    PlanGenerator,
    PlanOutputError,
)
from quant_agent.research.plan_validator import PlanValidationError, validate_plan
from quant_agent.schemas.execution import ExperimentPlan

_COMPOSITION_INSTRUCTIONS = """Use only the registered operations and contracts supplied in the
capability metadata. Compose the requested workflow dynamically; do not select or assume a
predefined complete-experiment template. Use exact operation names, supply only declared input
names, provide all required inputs, and express dependencies with step IDs and $ref inputs that
match declared outputs. A reference is exactly one object like {{"$ref": "step_1.signal"}}; the
"$ref" value is a string in "step_id.output_key" form, never a nested object. Do not use a bare
step ID as an output reference. A step_id is a local identifier such as "step_1"; it is not an
operation name. The depends_on and output_steps fields contain local step IDs only, never operation
IDs. For example, depends_on is ["step_1"], while an input uses {{"$ref": "step_1.signal"}};
never put "step_1.signal" in depends_on. Use only operations returned by capability discovery,
and choose only those relevant to the research question. The dataset is supplied to the
application, not represented by a plan step:
never use dataset_id or a dataset name as an operation input or a $ref. Use the requested
dataset_id exactly. Return a plan, not a narrative; do not invent operations or contracts, and
never claim that the plan has been executed. Never use a column name or dataset identifier as a
DataFrame or Series value: those inputs must use a $ref to a prior step output with the declared
type. When an operation's contract supplies data from the execution context by default, omit that
optional input. If no registered producer can supply a required structured input, choose a
context-aware operation instead of inventing a data source. Use only columns listed in the trusted
execution dataset schema and keep the schema's dataset_id unchanged. required_capabilities must
contain exactly the operation IDs used by steps; do not include discovered but unused operations.
Use the smallest sufficient plan and do not add unrequested metrics or horizons."""

class DynamicPlanCompositionError(PlanGenerationError):
    """Base error for dynamic plan composition failures."""


class ToolInteractionError(DynamicPlanCompositionError):
    """Capability discovery failed or returned malformed metadata."""


class PlanRepairExhaustedError(DynamicPlanCompositionError):
    """The plan remained invalid after all configured repair attempts."""


class DynamicPlanComposer:
    """Search trusted operations, propose a plan, and validate it without execution.

    Capability lookup is a local read-only call against the live registry. The model composes
    from the request-relevant results, and ``max_repair_attempts`` counts retries after the
    initial proposal.
    """

    def __init__(
        self,
        model: Any,
        registry: OperationRegistry,
        *,
        max_tool_calls: int = 3,
        max_repair_attempts: int = 2,
    ) -> None:
        if not isinstance(registry, OperationRegistry):
            raise TypeError("registry must be an OperationRegistry")
        if not callable(getattr(model, "with_structured_output", None)):
            raise TypeError("model must provide with_structured_output() for plan generation")
        if (
            isinstance(max_tool_calls, bool)
            or not isinstance(max_tool_calls, int)
            or max_tool_calls < 1
        ):
            raise ValueError("max_tool_calls must be a positive integer")
        if (
            isinstance(max_repair_attempts, bool)
            or not isinstance(max_repair_attempts, int)
            or max_repair_attempts < 0
        ):
            raise ValueError("max_repair_attempts must be a non-negative integer")

        self._model = model
        self._registry = registry
        self._max_tool_calls = max_tool_calls
        self._max_repair_attempts = max_repair_attempts
        self._discovery_tool = create_research_capability_tool(registry)

    def compose(
        self,
        *,
        objective: str,
        context: str,
        dataset: pd.DataFrame,
        feature_columns: list[str],
        dataset_id: str,
    ) -> ExperimentPlan:
        """Discover capabilities and return a plan accepted by the trusted validator."""
        self._validate_request(objective, context, dataset, feature_columns, dataset_id)
        capabilities, discovery_summary = self._discover(objective, context)
        serialized_capabilities = json.dumps(capabilities, sort_keys=True, ensure_ascii=False)
        serialized_summary = json.dumps(discovery_summary, sort_keys=True, ensure_ascii=False)
        dataset_schema = json.dumps(
            {
                "dataset_id": dataset_id,
                "columns": [
                    {"name": str(column), "dtype": str(dataset[column].dtype)}
                    for column in dataset.columns
                ],
                "declared_feature_columns": feature_columns,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        plan_generator = PlanGenerator(self._model, system_instructions=_COMPOSITION_INSTRUCTIONS)

        repair_feedback = ""
        previous_plan: str | None = None
        last_error: PlanOutputError | PlanValidationError | None = None
        for attempt in range(self._max_repair_attempts + 1):
            current_plan: ExperimentPlan | None = None
            generation_context = (
                f"<caller_context>\n{context}\n</caller_context>\n"
                f"<trusted_execution_dataset_schema_json>\n{dataset_schema}\n"
                "</trusted_execution_dataset_schema_json>\n"
                f"<trusted_registry_capabilities_json>\n{serialized_capabilities}\n"
                "</trusted_registry_capabilities_json>\n"
                f"<discovery_tool_call_summary_json>\n{serialized_summary}\n"
                "</discovery_tool_call_summary_json>"
            )
            if repair_feedback:
                generation_context += f"\n<repair_feedback>\n{repair_feedback}\n</repair_feedback>"
            if previous_plan:
                generation_context += (
                    f"\n<previous_plan_json>\n{previous_plan}\n</previous_plan_json>"
                )
            try:
                plan = plan_generator.generate(objective=objective, context=generation_context)
                if not isinstance(plan, ExperimentPlan):
                    raise PlanOutputError("plan generator returned a non-ExperimentPlan result")
                current_plan = plan
                if plan.dataset_id != dataset_id:
                    raise PlanValidationError(
                        f"plan dataset_id {plan.dataset_id!r} does not match expected "
                        f"dataset_id {dataset_id!r}"
                    )
                validate_plan(
                    plan,
                    self._registry,
                    dataset=dataset,
                    feature_columns=feature_columns,
                )
                return plan
            except (PlanOutputError, PlanValidationError) as exc:
                last_error = exc
                if attempt >= self._max_repair_attempts:
                    raise PlanRepairExhaustedError(
                        f"plan remained invalid after {attempt} repair attempt(s): {exc}"
                    ) from exc
                repair_feedback = (
                    "Deterministic plan validation rejected the previous proposal. Correct this "
                    f"exact issue: {_repair_reason(exc)}. Return a complete replacement plan. "
                    "Keep operation IDs in steps[].operation; use local step IDs (such as step_1) "
                    "in depends_on and output_steps; use only {\"$ref\": \"step_id.output_key\"} "
                    "for references; match each selected operation's declared inputs and outputs. "
                    "Still satisfy the original research question and trusted contracts."
                )
                if current_plan is not None:
                    previous_plan = current_plan.model_dump_json()

        # The loop always returns or raises; this protects against accidental future changes.
        assert last_error is not None
        raise PlanRepairExhaustedError(
            "plan generation ended without a validated plan"
        ) from last_error

    def _discover(
        self, objective: str, context: str
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Search the current trusted registry with a query derived from the request."""
        self._discovery_tool = create_research_capability_tool(
            self._registry, query=objective
        )
        try:
            result = self._discovery_tool.invoke({"query": objective})
            encoded = json.dumps(result, sort_keys=True, ensure_ascii=False)
            capabilities = json.loads(encoded)
        except Exception as exc:
            raise ToolInteractionError("capability discovery failed") from exc
        if not isinstance(capabilities, list) or not all(
            isinstance(item, dict) for item in capabilities
        ):
            raise ToolInteractionError("discovery tool returned malformed capability metadata")
        if not capabilities:
            raise ToolInteractionError("no trusted operations match the research request")
        summary = {
            "completed": True,
            "tool_call_count": 1,
            "query": objective,
            "available_operation_count": len(self._registry.names()),
            "discovered_operation_names": sorted(item["name"] for item in capabilities),
        }
        return capabilities, summary

    @staticmethod
    def _validate_request(
        objective: str,
        context: str,
        dataset: pd.DataFrame,
        feature_columns: list[str],
        dataset_id: str,
    ) -> None:
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be a non-empty string")
        if not isinstance(context, str):
            raise TypeError("context must be a string")
        if not isinstance(dataset, pd.DataFrame):
            raise TypeError("dataset must be a pandas DataFrame")
        if dataset.empty:
            raise ValueError("dataset must not be empty")
        if not dataset.columns.is_unique:
            raise ValueError("dataset must not contain duplicate columns")
        if not isinstance(feature_columns, list) or any(
            not isinstance(column, str) for column in feature_columns
        ):
            raise TypeError("feature_columns must be a list of strings")
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise ValueError("dataset_id must be a non-empty string")


__all__ = [
    "DynamicPlanComposer",
    "DynamicPlanCompositionError",
    "PlanRepairExhaustedError",
    "ToolInteractionError",
]


def _repair_reason(error: BaseException, *, max_length: int = 1200) -> str:
    """Include the deepest useful validation detail while bounding prompt feedback."""
    chain: list[str] = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        detail = str(current).strip()
        if detail:
            chain.append(f"{type(current).__name__}: {detail}")
        current = current.__cause__ or current.__context__
    reason = " <- ".join(chain) or type(error).__name__
    if len(reason) > max_length:
        reason = "..." + reason[-(max_length - 3) :]
    return reason
