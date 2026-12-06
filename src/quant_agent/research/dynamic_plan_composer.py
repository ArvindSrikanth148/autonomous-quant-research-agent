"""Compose and validate dynamic experiment plans without executing operations."""
from __future__ import annotations

import inspect
import json
import re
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
from quant_agent.research.research_methodology import ResearchState, planner_guidance
from quant_agent.research.research_tracing import child_trace_config, invoke_runnable
from quant_agent.schemas.execution import ExperimentPlan


class DynamicPlanCompositionError(PlanGenerationError):
    """Base error for dynamic plan composition failures."""


class ToolInteractionError(DynamicPlanCompositionError):
    """Capability discovery failed or returned malformed metadata."""


class PlanRepairExhaustedError(DynamicPlanCompositionError):
    """The plan remained invalid after all configured repair attempts."""

    def __init__(self, message: str, *, planning_trace: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.planning_trace = json.loads(
            json.dumps(planning_trace or {}, ensure_ascii=False, allow_nan=False)
        )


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
        self._planning_trace: dict[str, Any] = {}

    @property
    def planning_trace(self) -> dict[str, Any]:
        """Return JSON-safe discovery and proposal/repair trace for lifecycle persistence."""
        return json.loads(json.dumps(self._planning_trace, ensure_ascii=False, allow_nan=False))

    def compose(
        self,
        *,
        objective: str,
        context: str,
        dataset: pd.DataFrame,
        feature_columns: list[str],
        dataset_id: str,
        timestamp_column: str = "timestamp",
        entity_column: str | None = "entity",
        target_column: str | None = None,
        planning_stage: str = "initial",
        research_state: ResearchState | None = None,
        config: dict[str, Any] | None = None,
    ) -> ExperimentPlan:
        """Discover capabilities and return a plan accepted by the trusted validator."""
        self._validate_request(objective, context, dataset, feature_columns, dataset_id)
        if planning_stage not in {"initial", "follow_up"}:
            raise ValueError("planning_stage must be 'initial' or 'follow_up'")
        if research_state is None:
            research_state = "initial" if planning_stage == "initial" else "inconclusive"
        if research_state not in {
            "initial", "successful", "inconclusive", "contradictory", "execution_failure"
        }:
            raise ValueError("unsupported research_state")
        if planning_stage == "initial" and research_state != "initial":
            raise ValueError("initial planning requires research_state='initial'")
        self._planning_trace = {
            "composition_objective": objective,
            "planning_context": context,
            "planning_research_state": research_state,
            "discovery": {},
            "capabilities": [],
            "proposal_attempts": [],
        }
        capabilities, discovery_summary = self._discover(objective, context, config=config)
        self._planning_trace.update(
            {"discovery": discovery_summary, "capabilities": capabilities}
        )
        serialized_capabilities = json.dumps(capabilities, sort_keys=True, ensure_ascii=False)
        serialized_summary = json.dumps(discovery_summary, sort_keys=True, ensure_ascii=False)
        dataset_summary: dict[str, Any] = {
            "dataset_id": dataset_id,
            "columns": [
                {
                    "name": str(column),
                    "dtype": str(dataset[column].dtype),
                    "missing_count": int(dataset[column].isna().sum()),
                }
                for column in dataset.columns
            ],
            "declared_feature_columns": feature_columns,
            "timestamp_column": timestamp_column,
            "entity_column": entity_column,
            "target_column": target_column,
            "observations": int(len(dataset)),
        }
        if entity_column in dataset.columns:
            dataset_summary["entity_count"] = int(dataset[entity_column].nunique(dropna=True))
        if timestamp_column in dataset.columns:
            dates = pd.to_datetime(dataset[timestamp_column], errors="coerce").dropna()
            if not dates.empty:
                dataset_summary["timestamp_min"] = dates.min().isoformat()
                dataset_summary["timestamp_max"] = dates.max().isoformat()
        dataset_schema = json.dumps(
            dataset_summary,
            sort_keys=True,
            ensure_ascii=False,
        )
        plan_generator = PlanGenerator(
            self._model,
            system_instructions=planner_guidance(planning_stage, research_state),
        )

        repair_feedback = ""
        previous_plan: str | None = None
        last_error: PlanOutputError | PlanValidationError | None = None
        for attempt in range(self._max_repair_attempts + 1):
            current_plan: ExperimentPlan | None = None
            generation_context = (
                f"<caller_context>\n{context}\n</caller_context>\n"
                f"<trusted_execution_dataset_schema_json>\n{dataset_schema}\n"
                "</trusted_execution_dataset_schema_json>\n"
                "<planning_contract>\n"
                "The dataset schema block is descriptive metadata, not a step, operation, or input value. "
                "Never put its label in a $ref. Omit optional dataset inputs when the trusted operation "
                "uses the execution-context dataset. For every $ref, use the exact output key declared "
                "by a producer step, and connect only compatible declared input/output types. A Series "
                "input requires a Series output; a DataFrame summary is not interchangeable.\n"
                "</planning_contract>\n"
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
                generation_kwargs = {"objective": objective, "context": generation_context}
                if _call_accepts_config(plan_generator.generate):
                    generation_kwargs["config"] = child_trace_config(
                        config,
                        run_name="experiment_plan_generation",
                        metadata={
                            "planning_stage": planning_stage,
                            "research_state": research_state,
                            "repair_attempt": attempt,
                            "discovered_operation_ids": [item["name"] for item in capabilities],
                            "research_session_id": _trace_session_id(config),
                        },
                    )
                plan = plan_generator.generate(**generation_kwargs)
                if not isinstance(plan, ExperimentPlan):
                    raise PlanOutputError("plan generator returned a non-ExperimentPlan result")
                reference_repairs: list[dict[str, str]] = []
                if attempt > 0:
                    plan, reference_repairs = _repair_unambiguous_typed_references(
                        plan, self._registry
                    )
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
                    timestamp_column=timestamp_column,
                )
                self._planning_trace["proposal_attempts"].append(
                    {
                        "attempt": attempt,
                        "plan": plan.model_dump(mode="json"),
                        "rendered_prompt": getattr(plan_generator, "last_prompt", None),
                        "result": "accepted",
                        "reference_repairs": reference_repairs,
                    }
                )
                return plan
            except (PlanOutputError, PlanValidationError) as exc:
                last_error = exc
                self._planning_trace["proposal_attempts"].append(
                    {
                        "attempt": attempt,
                        "plan": current_plan.model_dump(mode="json")
                        if current_plan is not None else None,
                        "rendered_prompt": getattr(plan_generator, "last_prompt", None),
                        "result": "rejected",
                        "error": _repair_reason(exc),
                        "raw_output": exc.raw_output
                        if isinstance(exc, PlanOutputError) else None,
                    }
                )
                if attempt >= self._max_repair_attempts:
                    raise PlanRepairExhaustedError(
                        f"plan remained invalid after {attempt} repair attempt(s): {exc}",
                        planning_trace=self.planning_trace,
                    ) from exc
                repair_feedback = (
                    "ROLE: quantitative experiment-plan correction specialist. This is a repair, "
                    "not a new research-design request. The exact validation error is: "
                    f"{_repair_reason(exc)}. Preserve the original research purpose, question, and "
                    "valid steps. Make the smallest correction supported by the schema, dataset, "
                    "and trusted registry. If no available registered operation can implement the "
                    "intended analysis, do not invent one. For a structured input error, use an "
                    "actually compatible producer from compatible_producers and a typed $ref, or "
                    "remove that consumer if no reachable producer exists. Return a complete "
                    "corrected plan. "
                    "Keep operation IDs in steps[].operation; use local step IDs (such as step_1) "
                    "in depends_on and output_steps; use only {\"$ref\": \"step_id.output_key\"} "
                    "for references; match each selected operation's declared inputs and outputs. "
                    "Still answer the original current research question and respect all supplied "
                    "dataset bounds and trusted contracts."
                )
                if isinstance(exc, PlanOutputError) and exc.raw_output:
                    repair_feedback += (
                        "\n\nRejected model proposal (diagnostic only; preserve its valid "
                        "research intent and correct its concrete schema/contract errors):\n"
                        + exc.raw_output[:4000]
                    )
                slash_reference = re.search(
                    r"unknown step ['\"]([^'\"]+/[^'\"]+)['\"]",
                    _repair_reason(exc),
                )
                if slash_reference:
                    malformed_reference = slash_reference.group(1)
                    producer_id, output_key = malformed_reference.split("/", 1)
                    repair_feedback += (
                        "\n\nReference syntax correction: the rejected reference "
                        f"{malformed_reference!r} uses a slash, which becomes part of an "
                        "unknown step ID. If this is intended to reference an output, write "
                        f"{producer_id}.{output_key} inside the $ref object, for example "
                        f'{{"$ref": "{producer_id}.{output_key}"}}. Keep the producer ID '
                        "in depends_on."
                    )
                if current_plan is not None:
                    previous_plan = current_plan.model_dump_json()

        # The loop always returns or raises; this protects against accidental future changes.
        assert last_error is not None
        raise PlanRepairExhaustedError(
            "plan generation ended without a validated plan",
            planning_trace=self.planning_trace,
        ) from last_error

    def _discover(
        self,
        objective: str,
        context: str,
        *,
        config: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Search the current trusted registry with a query derived from the request."""
        # Persisted packets can repeat operation names and overwhelm lexical ranking. Keep
        # caller framing bounded, but retain the interpreter's concise rationale and unresolved
        # questions: those are the evidence-driven terms that make follow-up capabilities
        # discoverable (for example, permutation inference after descriptive IC results).
        context_query = context.split("<persisted_research_context_json>", 1)[0]
        prior_query = _prior_interpretation_discovery_terms(context)
        context_query = context_query.split("<prior_interpretation_json>", 1)[0]
        context_query = ". ".join(re.split(r"(?<=[.!?])\s+", context_query)[:3])[:2000]
        context_query = f"{context_query}\n{prior_query}"[:3000]
        for operation_id in self._registry.names():
            context_query = re.sub(
                re.escape(operation_id), " ", context_query, flags=re.IGNORECASE
            )
        query = f"{objective}\n{context_query}"
        self._discovery_tool = create_research_capability_tool(
            self._registry, query=query
        )
        try:
            result = invoke_runnable(
                self._discovery_tool,
                {"query": query},
                config=child_trace_config(
                    config,
                    run_name="trusted_capability_discovery",
                    metadata={"research_session_id": _trace_session_id(config)},
                ),
            )
            encoded = json.dumps(result, sort_keys=True, ensure_ascii=False)
            capabilities = json.loads(encoded)
        except Exception as exc:
            raise ToolInteractionError("capability discovery failed") from exc
        if not isinstance(capabilities, list) or not all(
            isinstance(item, dict) for item in capabilities
        ):
            raise ToolInteractionError("discovery tool returned malformed capability metadata")
        summary = {
            "completed": True,
            "tool_call_count": 1,
            "query": query,
            "available_operation_count": len(self._registry.names()),
            "discovered_operation_names": sorted(item["name"] for item in capabilities),
            "full_registry_fallback": False,
        }
        if not capabilities:
            # A lexical miss is not evidence that the trusted registry lacks the operation.
            # Expose the live registry for model selection rather than failing or fabricating.
            try:
                capabilities = invoke_runnable(create_research_capability_tool(
                    self._registry, query="*"
                ), {"query": "*"}, config=child_trace_config(
                    config,
                    run_name="trusted_capability_registry_fallback",
                    metadata={"research_session_id": _trace_session_id(config)},
                ))
            except Exception as exc:
                raise ToolInteractionError("full-registry capability discovery failed") from exc
            if not isinstance(capabilities, list) or not capabilities:
                raise ToolInteractionError("the live trusted registry is empty")
            summary.update(
                {
                    "tool_call_count": 2,
                    "full_registry_fallback": True,
                    "discovered_operation_names": sorted(
                        item["name"] for item in capabilities
                    ),
                }
            )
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


def _prior_interpretation_discovery_terms(context: str) -> str:
    """Project only concise evidence-driven fields from the prior interpretation packet."""
    match = re.search(
        r"<prior_interpretation_json>\s*(.*?)\s*</prior_interpretation_json>",
        context,
        flags=re.DOTALL,
    )
    if match is None:
        return ""
    try:
        value = json.loads(match.group(1))
    except (TypeError, ValueError):
        return ""
    if not isinstance(value, dict):
        return ""
    terms: list[str] = []
    for key in ("next_research_question", "rationale"):
        item = value.get(key)
        if isinstance(item, str) and item.strip():
            terms.append(item.strip())
    questions = value.get("unresolved_questions")
    if isinstance(questions, list):
        terms.extend(item.strip() for item in questions if isinstance(item, str) and item.strip())
    return " ".join(terms)[:1000]


__all__ = [
    "DynamicPlanComposer",
    "DynamicPlanCompositionError",
    "PlanRepairExhaustedError",
    "ToolInteractionError",
]


def _trace_session_id(config: dict[str, Any] | None) -> str | None:
    metadata = config.get("metadata") if isinstance(config, dict) else None
    if isinstance(metadata, dict):
        value = metadata.get("research_session_id")
        return value if isinstance(value, str) else None
    return None


def _repair_unambiguous_typed_references(
    plan: ExperimentPlan, registry: OperationRegistry
) -> tuple[ExperimentPlan, list[dict[str, str]]]:
    """Repair bare refs only when a typed consumer and declared producer make them unambiguous.

    This runs only after the first model proposal has been rejected. Dotted string parameters
    remain literals because they are converted only for declared dataframe/series/mapping inputs.
    """
    prior_steps: dict[str, Any] = {}
    repaired_steps = []
    repairs: list[dict[str, str]] = []
    known_step_ids = {step.step_id for step in plan.steps}
    for step in plan.steps:
        try:
            definition = registry.get(step.operation)
        except ValueError:
            definition = None
        inputs = dict(step.inputs)
        referenced_steps = {
            reference.split(".", 1)[0]
            for value in inputs.values()
            for reference in _structured_references(value)
            if "." in reference and reference.split(".", 1)[0] in known_step_ids
        }
        missing_dependencies = referenced_steps - set(step.depends_on)
        dependencies = [*step.depends_on, *sorted(missing_dependencies)]
        for dependency_id in sorted(missing_dependencies):
            repairs.append(
                {
                    "step_id": step.step_id,
                    "dependency": dependency_id,
                    "reason": "added dependency declared by a step-output $ref",
                }
            )
        if definition is not None:
            for input_name in definition.required_inputs - set(inputs):
                expected_type = definition.input_types.get(input_name)
                if expected_type not in {"dataframe", "series", "mapping"}:
                    continue
                candidates = [
                    (dependency_id, output_key)
                    for dependency_id in step.depends_on
                    for dependency in [prior_steps.get(dependency_id)]
                    if dependency is not None
                    for output_key in dependency.output_keys
                    if dependency.output_types.get(output_key) == expected_type
                ]
                if len(candidates) == 1:
                    dependency_id, output_key = candidates[0]
                    reference = f"{dependency_id}.{output_key}"
                    inputs[input_name] = {"$ref": reference}
                    repairs.append(
                        {
                            "step_id": step.step_id,
                            "input": input_name,
                            "reference": reference,
                            "reason": "missing required input with one compatible dependency output",
                        }
                    )
        for input_name, value in tuple(inputs.items()):
            expected_type = (
                definition.input_types.get(input_name) if definition is not None else None
            )
            if expected_type not in {"dataframe", "series", "mapping"}:
                continue
            if (
                input_name in definition.optional_inputs
                and expected_type in {"dataframe", "series"}
                and isinstance(value, str)
            ):
                # Structured inputs cannot be supplied as textual dataset/column names.
                # When the contract marks the input optional, omission lets the trusted
                # handler use its documented execution-context/default source.
                inputs.pop(input_name)
                repairs.append(
                    {
                        "step_id": step.step_id,
                        "input": input_name,
                        "reason": "omitted invalid string for an optional structured input",
                    }
                )
                continue
            is_bare_reference = isinstance(value, str)
            if is_bare_reference:
                reference = value
            elif isinstance(value, dict) and set(value) == {"$ref"} and isinstance(
                value["$ref"], str
            ):
                reference = value["$ref"]
            else:
                continue
            producer_id, separator, output_key = reference.partition(".")
            producer = prior_steps.get(producer_id) if separator else None
            if (
                producer is not None
                and producer_id in step.depends_on
                and output_key in producer.output_keys
                and producer.output_types.get(output_key) == expected_type
            ):
                if is_bare_reference:
                    inputs[input_name] = {"$ref": reference}
                    repairs.append(
                        {"step_id": step.step_id, "input": input_name, "reference": reference}
                    )
                continue

            if is_bare_reference:
                compatible_outputs = [
                    (dependency_id, prior_steps.get(dependency_id))
                    for dependency_id in step.depends_on
                ]
                compatible_outputs = [
                    (dependency_id, dependency)
                    for dependency_id, dependency in compatible_outputs
                    if dependency is not None
                    for output_key in dependency.output_keys
                    if dependency.output_types.get(output_key) == expected_type
                ]
                named_outputs = [
                    (dependency_id, key) for dependency_id, dependency in compatible_outputs
                    for key in [reference.split(".", 1)[-1]]
                    if key in dependency.output_keys
                    and dependency.output_types.get(key) == expected_type
                ]
                if len(named_outputs) == 1:
                    dependency_id, output_key = named_outputs[0]
                    corrected_reference = f"{dependency_id}.{output_key}"
                    inputs[input_name] = {"$ref": corrected_reference}
                    repairs.append(
                        {
                            "step_id": step.step_id,
                            "input": input_name,
                            "reference": reference,
                            "corrected_reference": corrected_reference,
                        }
                    )
                    continue
                if len(compatible_outputs) == 1:
                    dependency_id, dependency = compatible_outputs[0]
                    output_key = next(
                        key for key in dependency.output_keys
                        if dependency.output_types.get(key) == expected_type
                    )
                    corrected_reference = f"{dependency_id}.{output_key}"
                    inputs[input_name] = {"$ref": corrected_reference}
                    repairs.append(
                        {
                            "step_id": step.step_id,
                            "input": input_name,
                            "reference": reference,
                            "corrected_reference": corrected_reference,
                        }
                    )
                    continue

            if producer is not None and producer_id in step.depends_on:
                corrected_key = (
                    output_key.removeprefix("output.")
                    if output_key.startswith("output.")
                    else output_key.removeprefix("output_")
                    if output_key.startswith("output_")
                    else ""
                )
                if (
                    corrected_key
                    and corrected_key in producer.output_keys
                    and producer.output_types.get(corrected_key) == expected_type
                ):
                    corrected_reference = f"{producer_id}.{corrected_key}"
                    inputs[input_name] = {"$ref": corrected_reference}
                    repairs.append(
                        {
                            "step_id": step.step_id,
                            "input": input_name,
                            "reference": reference,
                            "corrected_reference": corrected_reference,
                        }
                    )
                    continue

            # Small models sometimes emit the common placeholder "output.key". Repair it only
            # when there is exactly one declared dependency and exactly one compatible output.
            if producer_id not in {"output", "result"} or not separator:
                continue
            dependencies = [prior_steps.get(item) for item in step.depends_on]
            dependencies = [item for item in dependencies if item is not None]
            if len(dependencies) != 1:
                continue
            compatible_keys = [
                key for key in dependencies[0].output_keys
                if dependencies[0].output_types.get(key) == expected_type
            ]
            if len(compatible_keys) != 1 or compatible_keys[0] != output_key:
                continue
            corrected_reference = f"{step.depends_on[0]}.{output_key}"
            inputs[input_name] = {"$ref": corrected_reference}
            repairs.append(
                {
                    "step_id": step.step_id,
                    "input": input_name,
                    "reference": reference,
                    "corrected_reference": corrected_reference,
                }
            )
        repaired_steps.append(
            step.model_copy(update={"inputs": inputs, "depends_on": dependencies})
        )
        prior_steps[step.step_id] = definition
    if not repairs:
        return plan, repairs
    return plan.model_copy(update={"steps": repaired_steps}), repairs


def _structured_references(value: Any) -> list[str]:
    """Return only explicit ``{"$ref": ...}`` references, never dotted literals."""
    if isinstance(value, dict):
        if set(value) == {"$ref"} and isinstance(value["$ref"], str):
            return [value["$ref"]]
        return [reference for child in value.values() for reference in _structured_references(child)]
    if isinstance(value, list):
        return [reference for child in value for reference in _structured_references(child)]
    return []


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


def _call_accepts_config(method: Any) -> bool:
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        parameter.name == "config" or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
