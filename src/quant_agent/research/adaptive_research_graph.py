"""Bounded LangGraph loop for lifecycle-backed adaptive quantitative research."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NotRequired
from uuid import NAMESPACE_URL, uuid5

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing_extensions import TypedDict

from quant_agent.research.experiment_executor import ExecutionContext
from quant_agent.research.research_lifecycle import (
    ResearchExecutionError,
    ResearchLifecycleError,
)
from quant_agent.research.research_request_service import (
    PreparedResearchPlan,
    ResearchRequestService,
)
from quant_agent.schemas.execution import ExperimentPlan
from quant_agent.schemas.research_records import (
    ResearchActionRecord,
    ResearchDecisionRecord,
    ResearchSessionRecord,
)

MAX_GRAPH_ITERATIONS = 5


class ResearchInterpretation(BaseModel):
    """Evidence-grounded interpretation and typed proposal for the next graph action."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: Literal["continue", "revise", "stop"]
    rationale: str = Field(min_length=10, max_length=4000)
    evidence_ids: list[str] = Field(min_length=1, max_length=1000)
    unresolved_questions: list[str] = Field(default_factory=list, max_length=500)
    next_research_question: str = Field(min_length=10, max_length=2000)
    next_context: str = Field(min_length=1, max_length=8000)


class AdaptiveResearchInput(TypedDict):
    """Serializable initial request; the data frame is supplied as runtime context."""

    session_id: str
    objective: str
    context: str
    hypothesis_ids: list[str]
    assumptions: NotRequired[list[str]]
    max_iterations: int


class AdaptiveResearchState(AdaptiveResearchInput, total=False):
    """Checkpoint-safe graph state. Large frames and runtime services are deliberately absent."""

    initialized: bool
    request_fingerprint: str
    iteration: int
    status: Literal["running", "completed", "stopped", "failed", "uncertain"]
    current_objective: str
    original_context: str
    current_context: str
    current_plan_json: str
    dataset_fingerprint: str
    registry_fingerprint: str
    idempotency_key: str
    active_action_id: str
    graph_thread_id: str
    last_experiment_id: str
    last_execution_status: str
    last_session_version: int
    remaining_execution_budget: int
    session_lifecycle_status: str
    interpretation_json: str
    stop_reason: str
    error: str


class AdaptiveResearchRuntime(TypedDict):
    """Non-checkpointed run dependencies; callers must supply them again on resume."""

    execution_context: ExecutionContext


class InterpretationError(RuntimeError):
    """The structured interpreter returned invalid or ungrounded output."""


_INTERPRETATION_SYSTEM = """Interpret only the persisted experiment and evidence records supplied.
Execution status and successful completion are not scientific validation. Lifecycle evidence
with stance inconclusive remains inconclusive; never upgrade it to support or contradiction.
Do not invent metric values, artifacts, or evidence IDs. Cite only supplied evidence IDs.
Choose continue to investigate the same question, revise to change the question/design, or stop.
Return a concise rationale, unresolved questions, and useful context for a different next plan.
The next plan will be composed from trusted registered operations and validated separately."""


def _request_fingerprint(state: AdaptiveResearchInput) -> str:
    payload = {
        "session_id": state["session_id"],
        "objective": state["objective"],
        "context": state["context"],
        "hypothesis_ids": state["hypothesis_ids"],
        "assumptions": state.get("assumptions", []),
        "max_iterations": state["max_iterations"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _session_snapshot(service: ResearchRequestService, session_id: str) -> ResearchSessionRecord:
    return service.lifecycle.validate_session(session_id)


def _planning_context(
    base_context: str,
    session: ResearchSessionRecord,
    interpretation_json: str | None,
) -> str:
    """Include bounded valid JSON while retaining the latest outcome and its evidence."""
    latest = session.experiments[-1] if session.experiments else None
    current_evidence_ids = set(latest.evidence_ids) if latest is not None else set()
    selected_experiments = list(session.experiments[-8:])
    selected_evidence = [
        item for item in session.evidence if item.evidence_id in current_evidence_ids
    ]
    selected_evidence_ids = {item.evidence_id for item in selected_evidence}
    for item in session.evidence[-16:]:
        if item.evidence_id not in selected_evidence_ids:
            selected_evidence.append(item)
            selected_evidence_ids.add(item.evidence_id)

    prior_interpretation = json.loads(interpretation_json) if interpretation_json else None
    instruction = (
        "Use these persisted results to design a substantively informed next plan. "
        "Do not repeat an unchanged plan merely because the previous execution succeeded."
    )
    wrapper_length = len("\n<persisted_research_context_json>\n</persisted_research_context_json>")
    max_total_chars = 24000

    while True:
        context = {
            "session_objective": session.objective,
            "hypotheses": [item.model_dump(mode="json") for item in session.hypotheses],
            "persisted_experiments": [
                {
                    "experiment_id": experiment.experiment_id,
                    "objective": experiment.objective,
                    "plan": experiment.plan.model_dump(mode="json"),
                    "status": experiment.execution_status,
                    "metrics": experiment.metrics,
                    "outputs": experiment.outputs,
                    "failure_details": experiment.failure_details,
                    "input_dataset_ids": experiment.input_dataset_ids,
                    "output_artifacts": [
                        reference.model_dump(mode="json")
                        for reference in experiment.output_artifacts
                    ],
                    "evidence_ids": experiment.evidence_ids,
                }
                for experiment in selected_experiments
            ],
            "persisted_evidence": [item.model_dump(mode="json") for item in selected_evidence],
            "prior_interpretation": prior_interpretation,
            "instruction": instruction,
        }
        encoded = json.dumps(context, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if len(base_context) + wrapper_length + len(encoded) <= max_total_chars:
            return (
                f"{base_context}\n<persisted_research_context_json>\n{encoded}\n"
                "</persisted_research_context_json>"
            )

        # Remove only older, nonessential history. The latest experiment and its linked
        # evidence (including failure details) are never dropped or cut mid-JSON.
        if len(selected_experiments) > 1:
            selected_experiments.pop(0)
            continue
        removable = next(
            (
                index
                for index, item in enumerate(selected_evidence)
                if item.evidence_id not in current_evidence_ids
            ),
            None,
        )
        if removable is not None:
            selected_evidence.pop(removable)
            continue
        raise ValueError(
            "objective context and current persisted outcome exceed the planning context limit"
        )


def _interpretation_runnable(model: Any) -> Any:
    structured = model.with_structured_output(
        ResearchInterpretation,
        method="json_schema",
        include_raw=True,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _INTERPRETATION_SYSTEM),
            ("human", "Persisted outcome packet:\n{outcome_packet}"),
        ]
    )
    return prompt | structured


def _stable_record_id(prefix: str, *parts: str) -> str:
    identity = "|".join(parts)
    return f"{prefix}-{uuid5(NAMESPACE_URL, f'quant-agent:{identity}').hex}"


def _record_thread_id(thread_id: str) -> str:
    """Persist a stable thread identity without storing arbitrary external thread text."""
    return f"thread-{hashlib.sha256(thread_id.encode('utf-8')).hexdigest()}"


def _record_initial_request_action(
    service: ResearchRequestService,
    state: AdaptiveResearchInput,
    thread_id: str,
    dataset_id: str,
) -> str:
    """Persist the user's initial authorization as a decision/action without fake evidence."""
    graph_thread_id = _record_thread_id(thread_id)
    request_hash = _request_fingerprint(state)
    decision_id = _stable_record_id(
        "decision", state["session_id"], graph_thread_id, "0", "user-request"
    )
    action_id = _stable_record_id("action", decision_id, "execute_plan")
    now = datetime.now(UTC)
    idempotency_key = f"adaptive:{thread_id}:{state['session_id']}:iteration:0"
    decision = ResearchDecisionRecord(
        decision_id=decision_id,
        research_session_id=state["session_id"],
        graph_thread_id=graph_thread_id,
        graph_iteration=0,
        origin="user_request",
        decision="continue",
        status="accepted",
        rationale=(
            f"Accepted the caller's request to investigate {state['objective']!r}; "
            f"request fingerprint {request_hash}."
        ),
        evidence_ids=[],
        unresolved_questions=[],
        next_research_question=state["objective"],
        next_context=(
            "Caller context fingerprint "
            f"{hashlib.sha256(state['context'].encode('utf-8')).hexdigest()}; "
            f"dataset_id={dataset_id}."
        ),
        chosen_action_id=action_id,
        proposed_at=now,
        accepted_at=now,
    )
    action = ResearchActionRecord(
        action_id=action_id,
        research_session_id=state["session_id"],
        decision_id=decision_id,
        graph_thread_id=graph_thread_id,
        graph_iteration=0,
        action_type="execute_plan",
        status="accepted",
        idempotency_key=idempotency_key,
        created_at=now,
        updated_at=now,
    )
    service.lifecycle.accept_decision_action(state["session_id"], decision, action)
    return action_id


def _record_interpretation_decision(
    service: ResearchRequestService,
    interpretation: ResearchInterpretation,
    *,
    session_id: str,
    thread_id: str,
    iteration: int,
) -> tuple[str, ResearchSessionRecord]:
    """Persist proposal then accepted routed action with deterministic identities."""
    graph_thread_id = _record_thread_id(thread_id)
    decision_id = _stable_record_id(
        "decision", session_id, graph_thread_id, str(iteration), "interpretation"
    )
    action_type = "stop" if interpretation.decision == "stop" else "execute_plan"
    action_id = _stable_record_id("action", decision_id, action_type)
    now = datetime.now(UTC)
    decision = ResearchDecisionRecord(
        decision_id=decision_id,
        research_session_id=session_id,
        graph_thread_id=graph_thread_id,
        graph_iteration=iteration,
        origin="interpretation",
        decision=interpretation.decision,
        status="proposed",
        rationale=interpretation.rationale,
        evidence_ids=interpretation.evidence_ids,
        unresolved_questions=interpretation.unresolved_questions,
        next_research_question=interpretation.next_research_question,
        next_context=interpretation.next_context,
        proposed_at=now,
    )
    service.lifecycle.record_decision_proposal(session_id, decision)
    accepted = ResearchDecisionRecord.model_validate(
        decision.model_dump(mode="python")
        | {"status": "accepted", "chosen_action_id": action_id, "accepted_at": now}
    )
    action = ResearchActionRecord(
        action_id=action_id,
        research_session_id=session_id,
        decision_id=decision_id,
        graph_thread_id=graph_thread_id,
        graph_iteration=iteration,
        action_type=action_type,
        status="accepted",
        idempotency_key=(
            f"adaptive:{thread_id}:{session_id}:iteration:{iteration}"
            if action_type == "execute_plan"
            else None
        ),
        created_at=now,
        updated_at=now,
    )
    session = service.lifecycle.accept_decision_action(session_id, accepted, action)
    return action_id, session


def build_adaptive_research_graph(
    service: ResearchRequestService,
    interpretation_model: Any,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    interrupt_before: list[str] | None = None,
    interrupt_after: list[str] | None = None,
):
    """Build a real StateGraph; execution is delegated only to the lifecycle-backed service."""
    if not isinstance(service, ResearchRequestService):
        raise TypeError("service must be a ResearchRequestService")
    if not callable(getattr(interpretation_model, "with_structured_output", None)):
        raise TypeError("interpretation_model must provide with_structured_output()")

    graph = StateGraph(
        AdaptiveResearchState,
        context_schema=AdaptiveResearchRuntime,
        input_schema=AdaptiveResearchInput,
    )
    interpretation = _interpretation_runnable(interpretation_model)

    def load_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
        config: RunnableConfig,
    ) -> dict[str, Any]:
        execution_context = runtime.context["execution_context"]
        if not isinstance(execution_context, ExecutionContext):
            return {"status": "failed", "error": "runtime execution_context is invalid"}
        if (
            not isinstance(state.get("max_iterations"), int)
            or isinstance(state.get("max_iterations"), bool)
            or state["max_iterations"] < 1
        ):
            return {"status": "failed", "error": "max_iterations must be a positive integer"}
        if state["max_iterations"] > MAX_GRAPH_ITERATIONS:
            return {
                "status": "failed",
                "error": f"max_iterations cannot exceed {MAX_GRAPH_ITERATIONS}",
            }
        if not state.get("session_id") or not state.get("objective"):
            return {"status": "failed", "error": "session_id and objective are required"}
        thread_id = config.get("configurable", {}).get("thread_id")
        if not isinstance(thread_id, str) or not thread_id:
            return {"status": "failed", "error": "a non-empty LangGraph thread_id is required"}
        request_hash = _request_fingerprint(state)
        if state.get("initialized"):
            if state.get("request_fingerprint") != request_hash:
                return {
                    "status": "failed",
                    "error": "checkpoint thread is bound to a different research request",
                }
            if state.get("status") != "running":
                return {}
            try:
                session = _session_snapshot(service, state["session_id"])
            except Exception as exc:
                return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            try:
                service.lifecycle.ensure_executable(
                    state["session_id"], state.get("hypothesis_ids", [])
                )
            except ResearchLifecycleError as exc:
                session = service.lifecycle.get(state["session_id"])
                return {
                    "status": "stopped",
                    "stop_reason": session.stopping_reason or str(exc),
                    "session_lifecycle_status": session.lifecycle_status,
                    "remaining_execution_budget": session.remaining_execution_budget,
                    "last_session_version": session.state_version,
                }
            return {
                "session_lifecycle_status": session.lifecycle_status,
                "remaining_execution_budget": session.remaining_execution_budget,
                "last_session_version": session.state_version,
                "graph_thread_id": _record_thread_id(thread_id),
            }

        try:
            session = _session_snapshot(service, state["session_id"])
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        if execution_context.dataset_id not in {
            item.dataset_id for item in session.dataset_references
        }:
            return {"status": "failed", "error": "runtime dataset is not declared by the session"}
        known_hypotheses = {item.hypothesis_id for item in session.hypotheses}
        if not state.get("hypothesis_ids") or not set(state["hypothesis_ids"]).issubset(
            known_hypotheses
        ):
            return {"status": "failed", "error": "request must reference known session hypotheses"}
        try:
            service.lifecycle.ensure_executable(state["session_id"], state["hypothesis_ids"])
        except ResearchLifecycleError as exc:
            session = service.lifecycle.get(state["session_id"])
            return {
                "status": "stopped",
                "stop_reason": session.stopping_reason or str(exc),
                "session_lifecycle_status": session.lifecycle_status,
                "remaining_execution_budget": session.remaining_execution_budget,
                "last_session_version": session.state_version,
            }
        try:
            active_action_id = _record_initial_request_action(
                service, state, thread_id, execution_context.dataset_id
            )
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        return {
            "initialized": True,
            "request_fingerprint": request_hash,
            "iteration": 0,
            "status": "running",
            "current_objective": state["objective"],
            "original_context": state["context"],
            "current_context": state["context"],
            "session_lifecycle_status": session.lifecycle_status,
            "remaining_execution_budget": session.remaining_execution_budget,
            "last_session_version": session.state_version,
            "active_action_id": active_action_id,
            "graph_thread_id": _record_thread_id(thread_id),
        }

    def plan_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
        config: RunnableConfig,
    ) -> dict[str, Any]:
        try:
            thread_id = config.get("configurable", {}).get("thread_id")
            if not isinstance(thread_id, str) or not thread_id:
                raise ValueError("a non-empty LangGraph thread_id is required")
            execution_context = runtime.context["execution_context"]
            session = _session_snapshot(service, state["session_id"])
            planning_context = _planning_context(
                state.get("current_context", state["original_context"]),
                session,
                state.get("interpretation_json"),
            )
            iteration = state.get("iteration", 0)
            idempotency_key = f"adaptive:{thread_id}:{state['session_id']}:iteration:{iteration}"
            prepared = service.prepare_plan(
                state["session_id"],
                objective=state.get("current_objective", state["objective"]),
                context=planning_context,
                execution_context=execution_context,
                idempotency_key=idempotency_key,
            )
            if state.get("active_action_id"):
                plan_fingerprint = hashlib.sha256(
                    prepared.plan.model_dump_json().encode("utf-8")
                ).hexdigest()
                bound_session = service.lifecycle.bind_action_plan(
                    state["session_id"],
                    state["active_action_id"],
                    plan_fingerprint=plan_fingerprint,
                    idempotency_key=idempotency_key,
                )
            else:
                bound_session = session
            return {
                "current_plan_json": prepared.plan.model_dump_json(),
                "dataset_fingerprint": prepared.dataset_fingerprint,
                "registry_fingerprint": prepared.registry_fingerprint,
                "idempotency_key": idempotency_key,
                "last_execution_status": "",
                "last_experiment_id": "",
                "status": "running",
                "error": "",
                "last_session_version": bound_session.state_version,
            }
        except Exception as exc:
            _reject_accepted_action(
                service,
                state["session_id"],
                state.get("active_action_id"),
                f"plan composition failed: {type(exc).__name__}: {exc}",
            )
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def validate_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
    ) -> dict[str, Any]:
        try:
            plan = ExperimentPlan.model_validate_json(state["current_plan_json"])
            prepared = PreparedResearchPlan(
                plan=plan,
                dataset_fingerprint=state["dataset_fingerprint"],
                registry_fingerprint=state["registry_fingerprint"],
            )
            service.validate_prepared_plan(
                state["session_id"], prepared, runtime.context["execution_context"]
            )
            return {"status": "running", "error": ""}
        except Exception as exc:
            _reject_accepted_action(
                service,
                state["session_id"],
                state.get("active_action_id"),
                f"plan validation failed: {type(exc).__name__}: {exc}",
            )
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def execute_node(
        state: AdaptiveResearchState,
        runtime: Runtime[AdaptiveResearchRuntime],
    ) -> dict[str, Any]:
        plan = ExperimentPlan.model_validate_json(state["current_plan_json"])
        prepared = PreparedResearchPlan(
            plan=plan,
            dataset_fingerprint=state["dataset_fingerprint"],
            registry_fingerprint=state["registry_fingerprint"],
        )
        try:
            session = service.execute_prepared_plan(
                state["session_id"],
                prepared,
                runtime.context["execution_context"],
                hypothesis_ids=state["hypothesis_ids"],
                objective=state.get("current_objective", state["objective"]),
                assumptions=state.get("assumptions", []),
                idempotency_key=state["idempotency_key"],
            )
            record = _find_experiment(session, str(plan.experiment_id))
            if record is None:
                return {
                    "status": "failed",
                    "error": "lifecycle returned without the submitted experiment record",
                }
            state_update = _execution_state_update(state, session, record)
            state_update.update(_reconcile_action_outcome(service, state, session, record))
            return state_update
        except ResearchExecutionError as exc:
            state_update = _reload_failed_execution(service, state, str(exc.experiment_id), exc)
            return _reconcile_action_state(service, state, state_update)
        except ResearchLifecycleError as exc:
            state_update = _reload_failed_execution(service, state, str(plan.experiment_id), exc)
            return _reconcile_action_state(service, state, state_update)
        except Exception as exc:
            state_update = _reload_failed_execution(service, state, str(plan.experiment_id), exc)
            return _reconcile_action_state(service, state, state_update)

    def interpret_node(state: AdaptiveResearchState) -> dict[str, Any]:
        try:
            session = _session_snapshot(service, state["session_id"])
            if not state.get("last_experiment_id"):
                raise InterpretationError("graph has no persisted experiment to interpret")
            experiment = _find_experiment(session, state["last_experiment_id"])
            if experiment is None:
                raise InterpretationError("persisted experiment is missing from its session")
            evidence = [
                item.model_dump(mode="json")
                for item in session.evidence
                if item.originating_experiment_id == experiment.experiment_id
            ]
            outcome_packet = {
                "experiment": experiment.model_dump(mode="json"),
                "evidence": evidence,
                "session_lifecycle_status": session.lifecycle_status,
                "remaining_execution_budget": session.remaining_execution_budget,
                "iteration": state.get("iteration", 0),
                "max_iterations": state["max_iterations"],
            }
            result = interpretation.invoke(
                {
                    "outcome_packet": json.dumps(
                        outcome_packet, sort_keys=True, ensure_ascii=False, allow_nan=False
                    )
                }
            )
            if not isinstance(result, dict) or set(result) != {"raw", "parsed", "parsing_error"}:
                raise InterpretationError("structured interpreter returned an invalid response")
            if result["parsing_error"] is not None:
                raise InterpretationError(
                    f"structured interpretation parsing failed: {result['parsing_error']}"
                ) from result["parsing_error"]
            parsed = result["parsed"]
            if isinstance(parsed, ResearchInterpretation):
                interpretation_value = parsed
            elif isinstance(parsed, dict):
                interpretation_value = ResearchInterpretation.model_validate(parsed)
            else:
                raise InterpretationError("structured interpreter returned no typed interpretation")
            experiment_evidence = {item["evidence_id"] for item in evidence}
            if not interpretation_value.evidence_ids:
                raise InterpretationError(
                    "interpretation must cite persisted evidence for the current experiment"
                )
            if not set(interpretation_value.evidence_ids).issubset(experiment_evidence):
                raise InterpretationError(
                    "interpretation cited evidence not linked to the current experiment"
                )
            if (
                experiment.execution_status == "failed"
                and interpretation_value.decision == "continue"
            ):
                raise InterpretationError(
                    "a failed execution cannot be interpreted as a successful continuation"
                )
            if experiment.execution_status == "uncertain":
                raise InterpretationError(
                    "an uncertain execution must be reconciled before interpretation"
                )
            if interpretation_value.decision == "continue" and any(
                item["stance"] == "contradicts" for item in evidence
            ):
                interpretation_value = interpretation_value.model_copy(
                    update={
                        "decision": "revise",
                        "next_context": (
                            f"{interpretation_value.next_context}\n"
                            "Persisted contradictory evidence requires reassessing the "
                            "hypothesis or experiment design before further continuation."
                        ),
                    }
                )
            return {
                "interpretation_json": interpretation_value.model_dump_json(),
                "current_objective": (
                    interpretation_value.next_research_question
                    if interpretation_value.decision == "revise"
                    else state.get("current_objective", state["objective"])
                ),
                "current_context": _next_context(state, interpretation_value),
                "remaining_execution_budget": session.remaining_execution_budget,
                "session_lifecycle_status": session.lifecycle_status,
                "last_session_version": session.state_version,
                "status": "running",
            }
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def persist_decision_node(
        state: AdaptiveResearchState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        try:
            interpretation_value = ResearchInterpretation.model_validate_json(
                state["interpretation_json"]
            )
            thread_id = config.get("configurable", {}).get("thread_id")
            if not isinstance(thread_id, str) or not thread_id:
                raise InterpretationError("a non-empty LangGraph thread_id is required")
            action_id, session = _record_interpretation_decision(
                service,
                interpretation_value,
                session_id=state["session_id"],
                thread_id=thread_id,
                iteration=state.get("iteration", 0),
            )
            return {
                "active_action_id": action_id,
                "graph_thread_id": _record_thread_id(thread_id),
                "last_session_version": session.state_version,
                "session_lifecycle_status": session.lifecycle_status,
            }
        except Exception as exc:
            return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def stop_node(state: AdaptiveResearchState) -> dict[str, Any]:
        session = _session_snapshot(service, state["session_id"])
        reason = state.get("stop_reason") or "interpreter selected stop"
        if session.lifecycle_status == "active":
            session = service.lifecycle.stop(state["session_id"], reason)
        action_id = state.get("active_action_id")
        if action_id:
            action = next((item for item in session.actions if item.action_id == action_id), None)
            if action is not None and action.status == "accepted" and action.action_type == "stop":
                session = service.lifecycle.update_action(
                    state["session_id"], action_id, "completed", recovery_note=reason
                )
        return {
            "status": "stopped",
            "stop_reason": reason,
            "session_lifecycle_status": session.lifecycle_status,
            "remaining_execution_budget": session.remaining_execution_budget,
            "last_session_version": session.state_version,
        }

    def finish_node(state: AdaptiveResearchState) -> dict[str, Any]:
        reason = state.get("stop_reason") or "adaptive loop bound or lifecycle budget reached"
        _reject_accepted_action(
            service,
            state["session_id"],
            state.get("active_action_id"),
            f"action was not executed because the graph finished: {reason}",
        )
        # Graph termination at its iteration bound does not stop the research session.
        session = _session_snapshot(service, state["session_id"])
        return {
            "status": "stopped" if session.lifecycle_status != "active" else "completed",
            "stop_reason": reason,
            "session_lifecycle_status": session.lifecycle_status,
            "remaining_execution_budget": session.remaining_execution_budget,
            "last_session_version": session.state_version,
        }

    graph.add_node("load", load_node)
    graph.add_node("plan", plan_node)
    graph.add_node("validate", validate_node)
    graph.add_node("execute", execute_node)
    graph.add_node("interpret", interpret_node)
    graph.add_node("persist_decision", persist_decision_node)
    graph.add_node("stop", stop_node)
    graph.add_node("finish", finish_node)
    graph.add_edge(START, "load")
    graph.add_conditional_edges("load", _load_route, {"plan": "plan", "end": END})
    graph.add_conditional_edges("plan", _status_route, {"continue": "validate", "end": END})
    graph.add_conditional_edges("validate", _status_route, {"continue": "execute", "end": END})
    graph.add_conditional_edges("execute", _execute_route, {"interpret": "interpret", "end": END})
    graph.add_conditional_edges(
        "interpret",
        lambda state: "persist" if state.get("status") == "running" else "end",
        {"persist": "persist_decision", "end": END},
    )
    graph.add_conditional_edges(
        "persist_decision",
        lambda state: _interpret_route(state, service),
        {"plan": "plan", "stop": "stop", "finish": "finish", "end": END},
    )
    graph.add_edge("stop", END)
    graph.add_edge("finish", END)
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
        interrupt_after=interrupt_after,
    )


def _load_route(state: AdaptiveResearchState) -> str:
    return "plan" if state.get("status") == "running" else "end"


def _status_route(state: AdaptiveResearchState) -> str:
    return "continue" if state.get("status") == "running" else "end"


def _execute_route(state: AdaptiveResearchState) -> str:
    try:
        current_plan = ExperimentPlan.model_validate_json(state["current_plan_json"])
    except (KeyError, ValidationError):
        return "end"
    has_matching_record = state.get("last_experiment_id") == str(current_plan.experiment_id)
    return (
        "interpret"
        if has_matching_record
        and state.get("last_execution_status") in {"succeeded", "partial", "failed"}
        else "end"
    )


def _interpret_route(state: AdaptiveResearchState, service: ResearchRequestService) -> str:
    if state.get("status") != "running":
        return "end"
    try:
        interpretation_value = ResearchInterpretation.model_validate_json(
            state["interpretation_json"]
        )
    except (KeyError, ValidationError):
        return "end"
    if interpretation_value.decision == "stop":
        return "stop"
    if state.get("iteration", 0) >= state["max_iterations"]:
        return "finish"
    session = _session_snapshot(service, state["session_id"])
    if session.lifecycle_status != "active" or session.remaining_execution_budget <= 0:
        return "finish"
    return "plan"


def _find_experiment(session: ResearchSessionRecord, experiment_id: str):
    return next((item for item in session.experiments if item.experiment_id == experiment_id), None)


def _execution_state_update(
    state: AdaptiveResearchState,
    session: ResearchSessionRecord,
    record: Any,
) -> dict[str, Any]:
    return {
        "iteration": state.get("iteration", 0) + 1,
        "last_experiment_id": record.experiment_id,
        "last_execution_status": record.execution_status,
        "last_session_version": session.state_version,
        "remaining_execution_budget": session.remaining_execution_budget,
        "session_lifecycle_status": session.lifecycle_status,
        "status": "uncertain" if record.execution_status == "uncertain" else "running",
        "error": record.failure_details or "",
    }


def _reject_accepted_action(
    service: ResearchRequestService,
    session_id: str,
    action_id: str | None,
    reason: str,
) -> ResearchSessionRecord | None:
    if not action_id:
        return None
    session = _session_snapshot(service, session_id)
    action = next((item for item in session.actions if item.action_id == action_id), None)
    if action is None or action.status != "accepted":
        return session
    return service.lifecycle.update_action(
        session_id,
        action_id,
        "rejected",
        error=reason[:5000],
    )


def _reconcile_action_outcome(
    service: ResearchRequestService,
    state: AdaptiveResearchState,
    session: ResearchSessionRecord,
    experiment: Any,
) -> dict[str, Any]:
    action_id = state.get("active_action_id")
    if not action_id:
        return {}
    action = next((item for item in session.actions if item.action_id == action_id), None)
    if action is None:
        raise ResearchLifecycleError("execution action is missing from persisted session")
    if action.experiment_id not in {None, experiment.experiment_id}:
        raise ResearchLifecycleError("execution action is linked to a different experiment")
    action_status = action.status
    terminal_status = {
        "succeeded": "completed",
        "partial": "partial",
        "failed": "failed",
        "uncertain": "uncertain",
    }.get(experiment.execution_status)
    terminal_action_states = {
        "rejected",
        "completed",
        "partial",
        "failed",
        "interrupted",
        "uncertain",
    }
    if action_status in terminal_action_states:
        if terminal_status and action_status != terminal_status:
            raise ResearchLifecycleError(
                "terminal execution action status conflicts with persisted experiment"
            )
    elif terminal_status:
        session = service.lifecycle.update_action(
            state["session_id"],
            action_id,
            terminal_status,
            experiment_id=experiment.experiment_id,
            error=experiment.failure_details,
            recovery_note=(
                "Reconciled against the persisted experiment record."
                if experiment.execution_status == "failed" and not experiment.failure_details
                else None
            ),
        )
    return {
        "last_session_version": session.state_version,
        "session_lifecycle_status": session.lifecycle_status,
        "remaining_execution_budget": session.remaining_execution_budget,
    }


def _reconcile_action_state(
    service: ResearchRequestService,
    state: AdaptiveResearchState,
    graph_update: dict[str, Any],
) -> dict[str, Any]:
    experiment_id = graph_update.get("last_experiment_id")
    execution_status = graph_update.get("last_execution_status")
    if experiment_id and execution_status in {"succeeded", "partial", "failed", "uncertain"}:
        session = _session_snapshot(service, state["session_id"])
        experiment = _find_experiment(session, experiment_id)
        if experiment is not None:
            graph_update.update(_reconcile_action_outcome(service, state, session, experiment))
            return graph_update
    try:
        _reject_accepted_action(
            service,
            state["session_id"],
            state.get("active_action_id"),
            graph_update.get("error", "execution was rejected before an experiment was persisted"),
        )
    except Exception as action_error:
        graph_update["error"] = (
            f"{graph_update.get('error', 'execution failed')}; "
            f"action reconciliation failed: {type(action_error).__name__}: {action_error}"
        )
    return graph_update


def _reload_failed_execution(
    service: ResearchRequestService,
    state: AdaptiveResearchState,
    experiment_id: str,
    error: BaseException,
) -> dict[str, Any]:
    """Reconcile execute exceptions with lifecycle records before routing onward."""
    try:
        session = _session_snapshot(service, state["session_id"])
        record = _find_experiment(session, experiment_id)
        if record is not None and record.execution_status == "running":
            session = service.lifecycle.recover_incomplete(
                state["session_id"], experiment_id=experiment_id
            )
            record = _find_experiment(session, experiment_id)
        if record is not None and record.execution_status in {
            "failed",
            "succeeded",
            "partial",
            "uncertain",
        }:
            update = _execution_state_update(state, session, record)
            update["error"] = f"{type(error).__name__}: {error}"
            return update
        return {
            "status": "stopped" if session.lifecycle_status != "active" else "failed",
            "stop_reason": session.stopping_reason or "execution was rejected before reservation",
            "error": f"{type(error).__name__}: {error}",
            "last_execution_status": "",
            "last_experiment_id": "",
            "session_lifecycle_status": session.lifecycle_status,
            "remaining_execution_budget": session.remaining_execution_budget,
            "last_session_version": session.state_version,
        }
    except Exception as reconciliation_error:
        return {
            "status": "failed",
            "error": (
                f"{type(error).__name__}: {error}; lifecycle reconciliation failed: "
                f"{type(reconciliation_error).__name__}: {reconciliation_error}"
            ),
        }


def _next_context(
    state: AdaptiveResearchState, interpretation_value: ResearchInterpretation
) -> str:
    packet = {
        "previous_research_question": state.get("current_objective", state["objective"]),
        "decision": interpretation_value.decision,
        "rationale": interpretation_value.rationale,
        "evidence_ids": interpretation_value.evidence_ids,
        "unresolved_questions": interpretation_value.unresolved_questions,
        "next_context": interpretation_value.next_context,
    }
    encoded = json.dumps(packet, sort_keys=True, ensure_ascii=False, allow_nan=False)
    base = state.get("current_context", state["context"])
    wrapper_length = len("\n<prior_interpretation_json>\n</prior_interpretation_json>")
    if len(base) + len(encoded) + wrapper_length > 24000:
        raise ValueError(
            "prior interpretation and caller context exceed the planning context limit"
        )
    return f"{base}\n<prior_interpretation_json>\n{encoded}\n</prior_interpretation_json>"


@contextmanager
def sqlite_checkpointer(path: str | Path):
    """Yield the supported durable SQLite saver; keep it open while using the compiled graph."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        saver.setup()
        yield saver


__all__ = [
    "AdaptiveResearchInput",
    "AdaptiveResearchRuntime",
    "AdaptiveResearchState",
    "InterpretationError",
    "ResearchInterpretation",
    "build_adaptive_research_graph",
    "sqlite_checkpointer",
]
