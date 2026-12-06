"""Read-only tool-assisted discovery followed by structured scientific intent output."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_agent.research.capability_discovery import (
    get_operation_details, inspect_dataset, search_capabilities,
)
from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.schemas.llm_research_intent import (
    LLMIntentUnsupportedError,
    LLMResearchIntent,
    normalize_llm_intent,
)
from quant_agent.schemas.research_intent import IntentSource, ResearchPlanIntent
from quant_agent.schemas.planning_outcomes import (
    NonReadyPlanningOutcome, PlanningDiagnostic, ReadyPlanningOutcome,
)
from quant_agent.research.intent_validator import validate_research_intent
from quant_agent.research.operation_verification import verify_research_operations


class IntentPlanningError(RuntimeError):
    """A bounded planning attempt did not produce a valid, registry-backed intent."""

    def __init__(self, message: str, *, trace: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.planning_trace = trace or {}
        self.outcome = _failure_outcome(message, self.planning_trace)
        self.planning_trace.setdefault("planning_outcome", self.outcome.model_dump(mode="json"))


@dataclass(frozen=True)
class IntentPlanningResult:
    intent: ResearchPlanIntent
    trace: dict[str, Any]
    compilation: Any | None = None
    outcome: Any | None = None


class SourceClarification(BaseModel):
    """Minimal model-authored patch constrained to compiler-supplied candidates."""
    model_config = ConfigDict(extra="forbid")
    selected_candidate: str | None = Field(default=None, min_length=1, max_length=256)
    unable_to_decide: bool = False

    @model_validator(mode="after")
    def choice_is_unambiguous(self) -> SourceClarification:
        if (self.selected_candidate is None) == (not self.unable_to_decide):
            raise ValueError("provide exactly one selected_candidate or unable_to_decide=true")
        return self


class OperationIdRepair(BaseModel):
    """Field-level choice among exact registered candidates or explicit decline."""

    model_config = ConfigDict(extra="forbid")
    operation_alias: str = Field(min_length=1, max_length=64)
    operation_id: str | None = Field(default=None, min_length=3, max_length=160)
    decline: bool = False

    @model_validator(mode="after")
    def one_outcome(self) -> OperationIdRepair:
        if (self.operation_id is None) == (not self.decline):
            raise ValueError("choose exactly one registered operation_id or decline=true")
        return self


class OperationIdRepairBatch(BaseModel):
    """One bounded response carrying exact choices for all invalid ID fields."""

    model_config = ConfigDict(extra="forbid")
    patches: list[OperationIdRepair] = Field(min_length=1, max_length=5)


def _failure_outcome(message: str, trace: dict[str, Any]) -> NonReadyPlanningOutcome:
    existing_outcome = trace.get("planning_outcome")
    if isinstance(existing_outcome, dict) and existing_outcome.get("status") in {
        "NEEDS_CLARIFICATION", "INSUFFICIENT_DATA", "UNSUPPORTED", "INVALID",
    }:
        try:
            return NonReadyPlanningOutcome.model_validate(existing_outcome)
        except Exception:
            pass
    diagnostics = []
    for attempt in trace.get("structured_attempts", []):
        for item in attempt.get("diagnostics", []):
            diagnostics.append(PlanningDiagnostic(
                code=str(item.get("code", "INVALID")),
                message=str(item.get("message", message))[:2000],
                field=str(item.get("input_name") or item.get("field") or "") or None,
                corrective_action=str(item.get("corrective_action") or "Revise the reported field using registered contracts.")[:2000],
            ))
    compilation = trace.get("compilation", {})
    for group in ("ambiguities", "missing_prerequisites", "errors"):
        for item in compilation.get(group, []):
            diagnostics.append(PlanningDiagnostic(
                code=str(item.get("code", group.upper())),
                message=str(item.get("reason", message))[:2000],
                field=item.get("port"),
                corrective_action=str(item.get("next_action", "Resolve the compiler diagnostic."))[:2000],
            ))
    if not diagnostics:
        diagnostics = [PlanningDiagnostic(
            code="PLANNING_FAILED", message=message[:2000],
            corrective_action="Inspect planning diagnostics and provide missing data or a supported registered capability.",
        )]
    codes = {item.code for item in diagnostics}
    compilation_status = compilation.get("status")
    if compilation_status == "NEEDS_CLARIFICATION" or any("AMBIGUOUS" in code or "CLARIFICATION" in code for code in codes):
        status = "NEEDS_CLARIFICATION"
    elif compilation_status == "INSUFFICIENT_EVIDENCE" or any("MISSING_DATA" in code or "UNKNOWN_FEATURE" in code or "MISSING_DATASET" in code for code in codes):
        status = "INSUFFICIENT_DATA"
    elif "unsupported" in message.lower() or "no suitable registered" in message.lower():
        status = "UNSUPPORTED"
    else:
        status = "INVALID"
    rejected = trace.get("structured_attempts", [{}])[-1].get("raw") if trace.get("structured_attempts") else None
    return NonReadyPlanningOutcome(status=status, diagnostics=diagnostics[:100],
                                   rejected_proposal={"raw": rejected} if rejected else None)


_TOOLS = [
    {"type": "function", "function": {"name": "search_capabilities", "description": "Search registered research operations. Retrieval only; it never proves compatibility.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, "required": ["query"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "get_operation_details", "description": "Inspect declared ports and constraints for registered operation IDs.", "parameters": {"type": "object", "properties": {"operation_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 12}}, "required": ["operation_ids"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "inspect_dataset", "description": "Inspect trusted dataset schema and bounded missingness metadata; returns no values.", "parameters": {"type": "object", "properties": {"detail_level": {"type": "string", "enum": ["summary", "columns"]}}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "verify_research_operations", "description": "Read-only registry and contract check for proposed operations or a complete intent. Never executes handlers or substitutes operations.", "parameters": {"type": "object", "properties": {"operations": {"type": "array", "items": {"type": "object", "properties": {"alias": {"type": "string"}, "operation_id": {"type": "string"}, "parameters": {"type": "object"}, "sources": {"type": "object"}}, "required": ["alias", "operation_id"], "additionalProperties": False}}, "intent": {"type": "object"}}, "additionalProperties": False}}},
]


def _system_prompt(registry: OperationRegistry) -> str:
    """Concise operational instructions with examples verified against this registry."""
    examples: list[dict[str, Any]] = []
    names = set(registry.names())
    if "signal.evaluate" in names:
        examples.append({
            "alias": "reversal_signal", "operation_id": "signal.evaluate",
            "parameters": {"expression": {"kind": "feature", "feature": "<declared_feature>"}},
        })
    if "stats.cross_sectional_ic" in names and "signal.evaluate" in names:
        examples.append({
            "alias": "association", "operation_id": "stats.cross_sectional_ic",
            "sources": {"signal": {"kind": "operation_output", "operation": "reversal_signal", "output": "signal"}},
        })
    if "stats.permutation_test" in names:
        examples.append({
            "alias": "null_test", "operation_id": "stats.permutation_test",
            "sources": {"signal": {"kind": "operation_output", "operation": "reversal_signal", "output": "signal"}},
        })
    example_json = json.dumps({"planning_status": "ready", "research_question": "Measure a declared signal's relationship to its target.",
                               "operations": examples}, ensure_ascii=False, separators=(",", ":"))
    return (
        "Choose scientific methods from the registered operation catalog. Use each exact registered operation ID; "
        "aliases are labels only. Initial candidates below are retrieval suggestions, not a whitelist; search, "
        "inspect operation details, and inspect the dataset when useful. Never invent an operation ID, input, "
        "parameter, source, or output port. Required inputs marked kind=source belong in sources; kind=parameter "
        "belong in parameters. Optional parameter names are listed separately. Never put the literal \"infer\" in parameters. "
        "If a chosen operation's exact input/output contract or parameter values are not shown, call get_operation_details "
        "before using it; do not infer a port from a DataFrame's contents. "
        "Copy prior_evidence_ids only from the supplied list; if it is empty, return an empty list. "
        "feature_choices contains predictor features only; do not put the declared target column there. "
        "Record a chosen feature on the operation that directly consumes it; do not repeat it in downstream consumers when their source explicitly selects that producer. "
        "The dataset target is supplied separately by execution context unless an operation explicitly declares a target input. "
        "Use only a declared output port shown in scientific_outputs. Select a known producer explicitly with its alias and declared output. "
        "Use \"infer\" only when no producer is selected and the compiler can resolve one unique safe source; it cannot override missing runtime evidence. Do not write executable DAG "
        "Before finalizing a proposed operation set, use verify_research_operations when you need to check IDs, inputs, sources, or ports; apply its exact diagnostics without changing the scientific method. The application also verifies every complete intent automatically. A static verification may leave runtime lineage obligations, which the trusted executor must still confirm. "
        "syntax (no step IDs, $ref, depends_on, or output_steps). Do not assert significance, robustness, or "
        "profitability without suitable evidence. Return the compact LLMResearchIntent schema. Example shape "
        "(feature placeholder must be replaced only by a declared feature): " + example_json
    )


class ToolAssistedIntentPlanner:
    """Orchestrate read-only capability calls, then validate one structured intent.

    Model/client construction and configuration stay with the caller. The tool loop
    cannot invoke operation handlers and is bounded by calls, bytes, duration, and
    structured-output attempts.
    """

    def __init__(self, model: Any, *, max_tool_calls: int = 10,
                 max_model_invocations: int = 12, max_tool_response_bytes: int = 24_000,
                 max_duration_seconds: float = 120.0, max_structured_repairs: int = 1,
                 max_operation_id_repairs: int = 1) -> None:
        if not callable(getattr(model, "bind_tools", None)) or not callable(getattr(model, "with_structured_output", None)):
            raise TypeError("model must support bind_tools() and with_structured_output()")
        if max_tool_calls < 0 or max_model_invocations < 1 or max_tool_response_bytes < 1:
            raise ValueError("planning budgets must be positive (tool calls may be zero)")
        if max_duration_seconds <= 0 or max_structured_repairs < 0 or max_operation_id_repairs < 0:
            raise ValueError("duration must be positive and repair count non-negative")
        self.model = model
        self.max_tool_calls = max_tool_calls
        self.max_model_invocations = max_model_invocations
        self.max_tool_response_bytes = max_tool_response_bytes
        self.max_duration_seconds = max_duration_seconds
        self.max_structured_repairs = max_structured_repairs
        self.max_operation_id_repairs = max_operation_id_repairs

    def plan(self, *, objective: str, context: str, registry: OperationRegistry,
             execution_context: Any, prior_evidence_ids: list[str] | None = None) -> IntentPlanningResult:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

        started = time.monotonic()
        trace: dict[str, Any] = {
            "planning_mode": "intent_compiler",
            "orchestration": "deterministic_initial_search_then_tool_discovery_then_structured_intent",
            "model": getattr(self.model, "model", getattr(self.model, "model_name", None)),
            "tool_calls": [], "invocations": [], "structured_repairs": 0,
            "tool_response_bytes": 0,
        }
        try:
            retrieval_objective = objective
            primary_candidates = search_capabilities(registry, retrieval_objective, limit=6)
            # A second, data-schema-grounded retrieval pass counters lexical domination
            # by a long natural-language objective. It adds source/feature capabilities
            # without choosing a method or filtering the registry.
            features = list(getattr(execution_context, "feature_columns", ()) or ())
            target = getattr(execution_context, "target_column", None)
            schema_terms = " ".join(str(item) for item in [*features, target] if item)
            schema_query = "feature signal target dataset " + schema_terms
            schema_candidates = search_capabilities(registry, schema_query, limit=6) if schema_terms else {"operations": []}
            signal_candidates = search_capabilities(registry, "feature signal expression", limit=6)
            association_query = "predictive signal association target metric"
            association_candidates = search_capabilities(registry, association_query, limit=6)
            merged: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            retrieval_sets = [primary_candidates, schema_candidates, signal_candidates, association_candidates]
            # Reserve small slots across distinct retrieval queries to avoid one
            # lexical theme crowding out all other capability families. This only
            # assembles suggestions; it never chooses the model's scientific plan.
            for result_set, quota in zip(retrieval_sets, (2, 1, 1, 2)):
                for item in result_set.get("operations", [])[:quota]:
                    if item["id"] not in seen_ids:
                        merged.append(item)
                        seen_ids.add(item["id"])
            for index in range(6):
                for result_set in retrieval_sets:
                    operations = result_set.get("operations", [])
                    if index < len(operations) and operations[index]["id"] not in seen_ids:
                        merged.append(operations[index])
                        seen_ids.add(operations[index]["id"])
            initial_candidates = {
                "operations": merged[:6],
                "total_registry_operations": primary_candidates["total_registry_operations"],
                "relevant_operation_count": len(seen_ids),
                "no_relevant_match": not merged,
            }
            initial_candidates["response_bytes"] = len(
                json.dumps(initial_candidates, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            )
        except Exception as exc:
            trace["initial_discovery_error"] = {"type": type(exc).__name__, "message": str(exc)[:2000]}
            trace["duration_seconds"] = time.monotonic() - started
            raise IntentPlanningError(f"initial capability discovery failed: {exc}", trace=trace) from exc
        compact_candidates = initial_candidates["operations"]
        candidate_json = json.dumps(initial_candidates, ensure_ascii=False, separators=(",", ":"))
        candidate_bytes = len(candidate_json.encode("utf-8"))
        trace.update({
            "initial_candidates": compact_candidates,
            "initial_candidate_payload_bytes": candidate_bytes,
            "initial_relevant_candidate_count": len(compact_candidates),
            "registry_operation_count": initial_candidates["total_registry_operations"],
            "initial_candidates_empty": not bool(compact_candidates),
            "initial_retrieval_queries": [
                retrieval_objective, *( [schema_query] if schema_terms else []),
                "feature signal expression", association_query,
            ],
        })
        system = _system_prompt(registry)
        user_payload = {
            "objective": objective,
            "research_context": context,
            "prior_evidence_ids": prior_evidence_ids or [],
            "dataset_id": getattr(execution_context, "dataset_id", None),
            "available_feature_columns": list(getattr(execution_context, "feature_columns", ()) or ()),
            "dataset_target_column": getattr(execution_context, "target_column", None),
            "initial_operation_candidates": initial_candidates,
            "instruction_if_candidates_empty": (
                "No lexically relevant candidate was found. Search for another method; if unsupported, return planning_status=unsupported."
                if not compact_candidates else None
            ),
        }
        messages: list[Any] = [
            SystemMessage(content=system),
            HumanMessage(content=json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))),
        ]
        trace.update({
            "initial_prompt_bytes": _message_bytes(messages),
            "system_prompt_bytes": len(system.encode("utf-8")),
            "initial_human_message_bytes": len(messages[1].content.encode("utf-8")),
            "tool_schema_bytes": len(json.dumps(_TOOLS, ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
            "llm_intent_schema_bytes": len(json.dumps(LLMResearchIntent.model_json_schema(), separators=(",", ":")).encode("utf-8")),
        })
        bound = self.model.bind_tools(_TOOLS)
        detail_cache: dict[tuple[str, ...], dict[str, Any]] = {}
        search_seen: set[str] = set()
        invocation_count = 0
        tool_count = 0
        final_message: Any = None
        try:
            while True:
                self._check_budget(started, invocation_count, trace)
                if invocation_count >= self.max_model_invocations:
                    raise IntentPlanningError("planning model-invocation budget exhausted", trace=trace)
                invocation_count += 1
                call_started = time.monotonic()
                message = bound.invoke(messages)
                calls = list(getattr(message, "tool_calls", ()) or ())
                content_calls = False
                if not calls:
                    calls = _tool_calls_from_content(getattr(message, "content", ""))
                    content_calls = bool(calls)
                if content_calls:
                    # Some local chat-model versions serialize declared calls as tagged JSON
                    # instead of populating AIMessage.tool_calls. Normalize only this strict,
                    # whitelisted tool-call envelope; never interpret arbitrary text as code.
                    messages.append(AIMessage(content="", tool_calls=calls))
                    trace["tool_call_transport"] = "tagged_json_content"
                else:
                    messages.append(message)
                trace["invocations"].append({"phase": "discovery", "message_count": len(messages),
                    "context_bytes": _message_bytes(messages),
                    "latency_seconds": time.monotonic() - call_started})
                if not calls:
                    final_message = message
                    break
                for call in calls:
                    if tool_count >= self.max_tool_calls:
                        raise IntentPlanningError("planning tool-call budget exhausted", trace=trace)
                    tool_count += 1
                    name = call.get("name") or call.get("function", {}).get("name")
                    args = call.get("args") or call.get("function", {}).get("arguments", {})
                    cache_hit = False
                    try:
                        if isinstance(args, str):
                            args = json.loads(args)
                        if name == "get_operation_details" and isinstance(args, dict):
                            cache_key = tuple(sorted(set(args.get("operation_ids", []))))
                            cache_hit = cache_key in detail_cache
                        result = self._run_tool(name, args, registry, execution_context, detail_cache, search_seen)
                    except Exception as exc:
                        result = {"tool_error": f"{type(exc).__name__}: {exc}"}
                    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
                    size = len(encoded.encode("utf-8"))
                    if trace["tool_response_bytes"] + size > self.max_tool_response_bytes:
                        raise IntentPlanningError("cumulative tool-response byte budget exhausted", trace=trace)
                    trace["tool_response_bytes"] += size
                    trace["tool_calls"].append({"name": name, "arguments": args,
                                                 "response": encoded, "response_bytes": size,
                                                 "cache_hit": cache_hit})
                    call_id = call.get("id", f"call_{tool_count}")
                    messages.append(ToolMessage(content=encoded, tool_call_id=call_id, name=name or "unknown"))
            from langchain_core.messages import HumanMessage
            messages.append(HumanMessage(content=(
                "Capability discovery is complete for now. Do not request or describe more tool calls. "
                "Return only LLMResearchIntent. Use exact registered operation IDs. Use source value \"infer\" "
                "without extra fields, or the compact explicit-source object forms from the schema."
            )))
            structured = self.model.with_structured_output(LLMResearchIntent, method="json_schema", include_raw=True)
            for attempt in range(self.max_structured_repairs + 1):
                self._check_budget(started, invocation_count, trace)
                if invocation_count >= self.max_model_invocations:
                    raise IntentPlanningError("planning model-invocation budget exhausted", trace=trace)
                call_started = time.monotonic()
                result = structured.invoke(messages)
                invocation_count += 1
                trace["invocations"].append({"phase": "structured_intent", "message_count": len(messages),
                    "context_bytes": _message_bytes(messages),
                    "latency_seconds": time.monotonic() - call_started})
                if not isinstance(result, dict) or set(result) != {"raw", "parsed", "parsing_error"}:
                    raise IntentPlanningError("structured-output runnable returned malformed include_raw envelope", trace=trace)
                parsed = result["parsed"]
                error = result["parsing_error"]
                trace.setdefault("structured_attempts", []).append({
                    "attempt": attempt + 1,
                    "error": str(error)[:2000] if error else None,
                    "raw": _message_text(result["raw"]),
                })
                if error is None and parsed is not None:
                    try:
                        compact = parsed if isinstance(parsed, LLMResearchIntent) else LLMResearchIntent.model_validate(parsed)
                        intent = normalize_llm_intent(compact)
                    except LLMIntentUnsupportedError as exc:
                        trace["unsupported_reason"] = str(exc)
                        raise IntentPlanningError(f"research request is unsupported: {exc}", trace=trace) from exc
                    except Exception as exc:
                        if attempt >= self.max_structured_repairs:
                            raise IntentPlanningError(
                                f"model output could not be normalized as a canonical research intent: {exc}",
                                trace=trace,
                            ) from exc
                        trace["structured_repairs"] += 1
                        messages.append(HumanMessage(content=(
                            "Repair the compact intent representation only. Sources must be \"infer\", \"dataset\", "
                            "{\"kind\":\"operation_output\",\"operation\":\"alias\",\"output\":\"port\"}, "
                            "{\"kind\":\"dataset_feature|dataset_target|dataset_column|context_resource\",\"name\":\"...\"}, "
                            "or {\"kind\":\"unresolved\",\"reason\":\"...\"}. Do not add canonical mode/source_kind fields. "
                            f"Validation error: {exc}"
                        )))
                        continue
                    unknown_ids = set(intent.prior_evidence_ids) - set(prior_evidence_ids or [])
                    unknown_operations = [item for item in intent.operations if item.operation_id not in set(registry.names())]
                    if unknown_operations:
                        unknown_diagnostics = [{
                            "code": "UNKNOWN_OPERATION", "severity": "error",
                            "operation_alias": item.alias,
                            "operation_id": item.operation_id,
                            "message": f"operation {item.operation_id!r} is not registered",
                        } for item in unknown_operations]
                        trace["structured_attempts"].append({
                            "attempt": attempt + 1,
                            "error": "unknown operation IDs",
                            "diagnostics": unknown_diagnostics,
                            "raw": _message_text(result["raw"]),
                        })
                        if trace.get("operation_id_repair_count", 0) >= self.max_operation_id_repairs:
                            raise IntentPlanningError("operation ID repair budget exhausted", trace=trace)
                        # Repair only the invalid operation_id field; the model must
                        # choose among exact registered candidates or decline.
                        repaired, invocation_count = self._repair_operation_ids(
                            intent=intent, invalid_operations=unknown_operations,
                            objective=objective, registry=registry,
                            initial_candidates=compact_candidates, messages=messages,
                            trace=trace, started=started, invocation_count=invocation_count,
                            repair_budget=self.max_operation_id_repairs,
                        )
                        intent = repaired
                        trace["operation_id_repairs"] = trace.get("operation_id_repairs", 0) + len(unknown_operations)
                    intent, redundant_feature_choices = _remove_redundant_linked_feature_choices(
                        intent, target_column=getattr(execution_context, "target_column", None)
                    )
                    if redundant_feature_choices:
                        trace["redundant_linked_feature_choices_removed"] = redundant_feature_choices
                    validation = validate_research_intent(intent, registry)
                    diagnostics = [item for item in validation.diagnostics if item["severity"] == "error"]
                    if unknown_ids:
                        diagnostics.append({"code": "UNKNOWN_PRIOR_EVIDENCE", "severity": "error",
                                            "message": f"unavailable evidence IDs: {sorted(unknown_ids)}"})
                    verification = None
                    compilation = None
                    if not diagnostics:
                        from quant_agent.research.intent_compiler import CompilerContext
                        verification = verify_research_operations(
                            intent, registry, CompilerContext.from_execution_context(execution_context)
                        )
                        compilation = verification.compilation
                        trace.setdefault("automatic_verifications", []).append(verification.model_dump())
                        if verification.status == "INVALID":
                            diagnostics.extend({
                                "code": item.get("code", "CONTRACT_INVALID"),
                                "severity": "error", "message": item.get("message", "contract verification failed"),
                                "operation_alias": item.get("operation_alias"),
                                "input_name": item.get("field"), "provided": item.get("provided"),
                                "expected_contract": item.get("expected_contract"),
                                "corrective_action": item.get("corrective_action"),
                            } for item in verification.diagnostics)
                    if diagnostics:
                        trace.setdefault("structured_attempts", []).append({
                            "attempt": attempt + 1, "error": "intent validation failed",
                            "diagnostics": diagnostics,
                            "raw": _message_text(result["raw"]),
                        })
                        if attempt >= self.max_structured_repairs or trace["structured_repairs"] >= self.max_structured_repairs:
                            raise IntentPlanningError("structured intent failed registry validation", trace=trace)
                        trace["structured_repairs"] += 1
                        repair_guidance = _validation_repair_guidance(
                            diagnostics, intent, registry, prior_evidence_ids or []
                        )
                        messages.append(HumanMessage(content=(
                            "Repair only the invalid intent fields. Preserve every already-valid scientific choice. "
                            "Use exact registered operation IDs and declared input/parameter names; never invent a replacement. "
                            "If unsupported, return planning_status=unsupported with a reason. Diagnostics: "
                            + json.dumps(diagnostics, ensure_ascii=False)
                            + " Declared repair facts: " + json.dumps(repair_guidance, ensure_ascii=False)
                        )))
                        continue
                    trace.update({"intent_bytes": len(intent.model_dump_json().encode()),
                                  "duration_seconds": time.monotonic() - started,
                                  "cumulative_context_bytes": _message_bytes(messages),
                                  "invocation_count": invocation_count})
                    from quant_agent.research.intent_compiler import CompilationStatus
                    if compilation is None or (
                        compilation.status is CompilationStatus.COMPILABLE
                        and compilation.plan is not None
                    ):
                        outcome = ReadyPlanningOutcome(intent=intent)
                    else:
                        status = (
                            "NEEDS_CLARIFICATION" if compilation.status is CompilationStatus.NEEDS_CLARIFICATION
                            else "INSUFFICIENT_DATA" if (
                                compilation.status is CompilationStatus.INSUFFICIENT_EVIDENCE
                                or (verification is not None and verification.status == "INSUFFICIENT_EVIDENCE")
                            )
                            else "INVALID"
                        )
                        diagnostics_out = [PlanningDiagnostic(
                            code=item.code, message=item.reason, field=item.port,
                            corrective_action=item.next_action,
                        ) for item in [*compilation.ambiguities, *compilation.missing_prerequisites, *compilation.errors]]
                        if not diagnostics_out:
                            diagnostics_out = [PlanningDiagnostic(
                                code=compilation.status.value, message="Compilation requires additional information.",
                                corrective_action="Resolve compiler diagnostics before execution.",
                            )]
                        outcome = NonReadyPlanningOutcome(status=status, diagnostics=diagnostics_out)
                    trace["planning_outcome"] = outcome.model_dump(mode="json")
                    return IntentPlanningResult(intent=intent, trace=trace, compilation=compilation, outcome=outcome)
                if attempt >= self.max_structured_repairs:
                    raise IntentPlanningError("model did not produce a valid ResearchPlanIntent", trace=trace) from error
                trace["structured_repairs"] += 1
                messages.append(HumanMessage(content=(
                    "Repair only the LLMResearchIntent schema error. Keep all valid scientific choices unchanged. "
                    "For inferred sources use exactly the string \"infer\"; do not add source_kind or other source fields. "
                    f"Schema diagnostic: {error}"
                )))
        except IntentPlanningError:
            trace.setdefault("duration_seconds", time.monotonic() - started)
            raise
        except Exception as exc:
            trace.setdefault("duration_seconds", time.monotonic() - started)
            trace["provider_error"] = {"type": type(exc).__name__, "message": str(exc)[:3000]}
            raise IntentPlanningError(f"tool-assisted planning failed: {exc}", trace=trace) from exc
        raise IntentPlanningError("planner exited without a structured intent", trace=trace)

    def _repair_operation_ids(
        self, *, intent: ResearchPlanIntent, invalid_operations: list[Any], objective: str,
        registry: OperationRegistry, initial_candidates: list[dict[str, Any]],
        messages: list[Any], trace: dict[str, Any], started: float, invocation_count: int,
        repair_budget: int,
    ) -> tuple[ResearchPlanIntent, int]:
        from langchain_core.messages import HumanMessage, SystemMessage

        if trace.get("operation_id_repair_count", 0) >= repair_budget:
            raise IntentPlanningError("operation ID repair budget exhausted", trace=trace)
        if len(invalid_operations) > 5:
            raise IntentPlanningError("operation ID repair batch exceeds five invalid fields", trace=trace)
        allowed_by_alias: dict[str, list[dict[str, str]]] = {}
        for invalid in invalid_operations:
            discovered = search_capabilities(
                registry, f"{objective} {invalid.operation_id}", limit=6
            )["operations"]
            candidates_by_id = {item["id"]: item for item in [*initial_candidates, *discovered]}
            candidates = [{"id": item["id"], "purpose": item["purpose"]}
                          for item in candidates_by_id.values()]
            if not candidates:
                raise IntentPlanningError("invalid operation ID has no registered repair candidates", trace=trace)
            allowed_by_alias[invalid.alias] = candidates
        if invocation_count >= self.max_model_invocations:
            raise IntentPlanningError("planning model-invocation budget exhausted", trace=trace)
        patch_messages = [
            SystemMessage(content=(
                "Repair only the listed operation_id fields. Return one exact allowed ID per alias, or decline. "
                "Preserve aliases, parameters, sources and every other field. Never infer by name similarity."
            )),
            HumanMessage(content=json.dumps({
                "research_objective": objective,
                "invalid_operation_fields": [
                    {"operation_alias": item.alias, "invalid_operation_id": item.operation_id,
                     "allowed_candidates": allowed_by_alias[item.alias]}
                    for item in invalid_operations
                ],
            }, ensure_ascii=False, separators=(",", ":"))),
        ]
        schema = self.model.with_structured_output(
            OperationIdRepairBatch, method="json_schema", include_raw=True,
        )
        call_started = time.monotonic()
        patch_result = schema.invoke(patch_messages)
        invocation_count += 1
        trace["invocations"].append({
            "phase": "operation_id_repair", "message_count": len(patch_messages),
            "context_bytes": _message_bytes(patch_messages),
            "latency_seconds": time.monotonic() - call_started,
        })
        if (not isinstance(patch_result, dict) or patch_result.get("parsing_error") is not None
                or patch_result.get("parsed") is None):
            raise IntentPlanningError("operation ID repair returned an invalid patch", trace=trace)
        try:
            batch = (patch_result["parsed"] if isinstance(patch_result["parsed"], OperationIdRepairBatch)
                     else OperationIdRepairBatch.model_validate(patch_result["parsed"]))
        except Exception as exc:
            raise IntentPlanningError(f"operation ID repair patch is invalid: {exc}", trace=trace) from exc
        patches = {item.operation_alias: item for item in batch.patches}
        expected_aliases = {item.alias for item in invalid_operations}
        if len(patches) != len(batch.patches) or set(patches) != expected_aliases:
            raise IntentPlanningError("operation ID repair must patch every invalid alias exactly once", trace=trace)
        known_ids = set(registry.names())
        updated = []
        for operation in intent.operations:
            patch = patches.get(operation.alias)
            if patch is None:
                updated.append(operation)
                continue
            candidate_ids = {item["id"] for item in allowed_by_alias[operation.alias]}
            if patch.decline:
                raise IntentPlanningError("model declined to select a registered operation", trace=trace)
            if patch.operation_id not in candidate_ids or patch.operation_id not in known_ids:
                raise IntentPlanningError("model selected an operation outside the registered candidate set", trace=trace)
            updated.append(operation.model_copy(update={"operation_id": patch.operation_id}))
            trace.setdefault("operation_id_repair_attempts", []).append({
                "operation_alias": operation.alias, "selected_operation_id": patch.operation_id,
                "candidates": allowed_by_alias[operation.alias],
                "patch_context_bytes": _message_bytes(patch_messages),
                "outcome": "selected exact registered ID",
            })
        trace["operation_id_repair_count"] = trace.get("operation_id_repair_count", 0) + 1
        return intent.model_copy(update={"operations": updated}), invocation_count

    def _run_tool(self, name: str, args: Any, registry: OperationRegistry, execution_context: Any,
                  detail_cache: dict[tuple[str, ...], dict[str, Any]], search_seen: set[str]) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ValueError("tool arguments must be an object")
        if name == "search_capabilities":
            result = search_capabilities(registry, **args)
            ids = [item["id"] for item in result["operations"]]
            result["operations"] = [item for item in result["operations"] if item["id"] not in search_seen]
            search_seen.update(ids)
            result["response_bytes"] = len(json.dumps(result, separators=(",", ":")).encode("utf-8"))
            return result
        if name == "get_operation_details":
            ids = tuple(sorted(set(args.get("operation_ids", []))))
            if ids not in detail_cache:
                from quant_agent.research.intent_compiler import CompilerContext
                compiler_context = CompilerContext.from_execution_context(execution_context)
                detail_cache[ids] = get_operation_details(registry, list(ids), compiler_context)
            return detail_cache[ids]
        if name == "inspect_dataset":
            return inspect_dataset(execution_context, **args)
        if name == "verify_research_operations":
            from quant_agent.research.intent_compiler import CompilerContext
            proposal = args.get("intent", {"operations": args.get("operations", [])})
            result = verify_research_operations(
                proposal, registry, CompilerContext.from_execution_context(execution_context)
            )
            return result.model_dump()
        raise ValueError(f"unknown read-only tool {name!r}")

    def clarify_source(self, *, intent: ResearchPlanIntent, diagnostic: dict[str, Any],
                       candidates: list[str], trace: dict[str, Any]) -> ResearchPlanIntent:
        """Ask once to choose only among deterministic compiler candidates."""
        from langchain_core.messages import HumanMessage, SystemMessage
        if not candidates:
            raise IntentPlanningError("source clarification has no registered candidates", trace=trace)
        runnable = self.model.with_structured_output(SourceClarification, method="json_schema", include_raw=True)
        messages = [
            SystemMessage(content="Resolve only the supplied source ambiguity. Choose one exact candidate, or state unable_to_decide. Do not invent candidates or change operations/parameters."),
            HumanMessage(content=json.dumps({"intent": intent.model_dump(mode="json"),
                "ambiguity": diagnostic, "allowed_candidates": candidates}, ensure_ascii=False)),
        ]
        result = runnable.invoke(messages)
        trace.setdefault("clarifications", []).append({
            "diagnostic": diagnostic, "candidates": list(candidates),
            "context_bytes": _message_bytes(messages),
        })
        trace["clarification_attempt_count"] = len(trace["clarifications"])
        if not isinstance(result, dict) or result.get("parsing_error") is not None or result.get("parsed") is None:
            raise IntentPlanningError("source clarification did not return the patch schema", trace=trace)
        patch = result["parsed"]
        patch = patch if isinstance(patch, SourceClarification) else SourceClarification.model_validate(patch)
        if patch.unable_to_decide:
            raise IntentPlanningError("model could not resolve the source ambiguity", trace=trace)
        if patch.selected_candidate not in candidates:
            raise IntentPlanningError("model selected a source outside the compiler candidate set", trace=trace)
        ambiguity = diagnostic
        alias, port = ambiguity.get("operation_alias"), ambiguity.get("port")
        if not alias or not port:
            raise IntentPlanningError("compiler ambiguity lacks an operation alias/input", trace=trace)
        selected = patch.selected_candidate
        if selected.startswith("$context:"):
            source = IntentSource(mode="selected", source_kind="context_resource",
                                  field_name=selected.split(":", 1)[1])
        elif selected.startswith("dataset-column:"):
            source = IntentSource(mode="selected", source_kind="dataset_column",
                                  field_name=selected.split(":", 1)[1])
        else:
            producer, dot, output_key = selected.partition(".")
            if not dot:
                raise IntentPlanningError("compiler candidate is not a supported source port", trace=trace)
            source = IntentSource(mode="selected", source_kind="operation_output",
                                  operation_alias=producer, output_key=output_key)
        operations = []
        found = False
        for operation in intent.operations:
            if operation.alias == alias:
                sources = dict(operation.sources)
                sources[port] = source
                operation = operation.model_copy(update={"sources": sources})
                found = True
            operations.append(operation)
        if not found:
            raise IntentPlanningError("compiler ambiguity references an unknown operation alias", trace=trace)
        return intent.model_copy(update={"operations": operations})

    def _check_budget(self, started: float, invocations: int, trace: dict[str, Any]) -> None:
        if time.monotonic() - started > self.max_duration_seconds:
            raise IntentPlanningError("planning duration budget exhausted", trace=trace)


def _validation_repair_guidance(
    diagnostics: list[dict[str, Any]], intent: ResearchPlanIntent,
    registry: OperationRegistry, allowed_evidence_ids: list[str],
) -> dict[str, Any]:
    """Expose exact registered facts for a bounded field repair; never choose for the model."""
    aliases = {operation.alias: operation for operation in intent.operations}
    operations: dict[str, dict[str, Any]] = {}
    for diagnostic in diagnostics:
        alias = diagnostic.get("operation_alias")
        operation = aliases.get(alias)
        if operation is None or operation.operation_id not in registry.names():
            continue
        definition = registry.get(operation.operation_id)
        entry = operations.setdefault(operation.alias, {"operation_id": operation.operation_id})
        if diagnostic.get("code") == "UNKNOWN_OUTPUT":
            entry["declared_output_ports"] = sorted(
                definition.compiler_output_keys() - definition.wrapper_output_keys
            )
        if diagnostic.get("code") == "INVALID_PARAMETER":
            entry["required_inputs"] = sorted(definition.required_inputs)
            entry["optional_inputs"] = sorted(definition.optional_inputs)
            entry["input_models"] = sorted(definition.input_models)
    return {
        "operation_contracts": operations,
        "allowed_prior_evidence_ids": list(allowed_evidence_ids),
        "instruction": "Select only from these declared names and evidence IDs; preserve all other fields.",
    }


def _remove_redundant_linked_feature_choices(
    intent: ResearchPlanIntent, *, target_column: str | None = None,
) -> tuple[ResearchPlanIntent, dict[str, list[str]]]:
    """Drop target columns and downstream copies already represented by explicit sources.

    The selected target remains in ExecutionContext; an upstream feature remains on its
    selected expression. This removes only annotations that have no consumer port.
    No source or feature is selected or inferred here.
    """
    by_alias = {operation.alias: operation for operation in intent.operations}
    updated = []
    removed: dict[str, list[str]] = {}
    for operation in intent.operations:
        source_features: set[str] = set()
        for source in operation.sources.values():
            if source.mode != "selected" or source.source_kind != "operation_output":
                continue
            producer = by_alias.get(source.operation_alias or "")
            if producer is None:
                continue
            source_features.update(producer.feature_choices)
            expression = producer.parameters.get("expression")
            if isinstance(expression, dict) and expression.get("kind") == "feature":
                feature = expression.get("feature")
                if isinstance(feature, str):
                    source_features.add(feature)
        redundant = [
            feature for feature in operation.feature_choices
            if feature in source_features or (target_column is not None and feature == target_column)
        ]
        if redundant:
            remaining = [feature for feature in operation.feature_choices if feature not in set(redundant)]
            operation = operation.model_copy(update={"feature_choices": remaining})
            removed[operation.alias] = redundant
        updated.append(operation)
    if not removed:
        return intent, removed
    return intent.model_copy(update={"operations": updated}), removed


def _message_bytes(messages: list[Any]) -> int:
    return len(json.dumps([{"type": type(m).__name__, "content": getattr(m, "content", ""),
                           "tool_calls": getattr(m, "tool_calls", [])} for m in messages],
                          ensure_ascii=False, default=str).encode("utf-8"))


def _message_text(value: Any) -> str:
    text = getattr(value, "content", None)
    if text is None:
        text = str(value)
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, default=str)
    return text[:4000]


def _tool_calls_from_content(content: Any) -> list[dict[str, Any]]:
    """Normalize a tagged JSON tool request emitted as content by some Ollama models."""
    if not isinstance(content, str) or len(content) > 16_000:
        return []
    match = re.search(
        r"<research_plan_intent>\s*(\{.*?\})\s*</research_plan_intent>",
        content, flags=re.DOTALL,
    )
    if not match:
        return []
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return []
    raw_calls = payload.get("tool_calls") if isinstance(payload, dict) else None
    if not isinstance(raw_calls, list) or not raw_calls:
        return []
    allowed = {item["function"]["name"] for item in _TOOLS}
    calls = []
    for index, call in enumerate(raw_calls, 1):
        if not isinstance(call, dict) or set(call) - {"name", "args", "arguments", "id"}:
            return []
        name = call.get("name")
        args = call.get("args", call.get("arguments"))
        if name not in allowed or not isinstance(args, dict):
            return []
        calls.append({"name": name, "args": args,
                      "id": str(call.get("id") or f"content_tool_{index}"),
                      "type": "tool_call"})
    return calls


__all__ = ["IntentPlanningError", "IntentPlanningResult", "ToolAssistedIntentPlanner"]
