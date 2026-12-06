"""Application boundary joining dynamic planning to the trusted research lifecycle."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import pandas as pd

from quant_agent.research.dynamic_plan_composer import DynamicPlanComposer
from quant_agent.research.experiment_executor import ExecutionContext
from quant_agent.research.langchain_capabilities import create_research_capability_tool
from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.research.plan_validator import validate_plan
from quant_agent.research.research_lifecycle import (
    ResearchLifecycle,
    ResearchLifecycleError,
)
from quant_agent.research.research_methodology import ResearchState
from quant_agent.research.research_tracing import child_trace_config, invoke_runnable
from quant_agent.research.runtime_lineage import resource_fingerprint
from quant_agent.schemas.execution import ExperimentPlan
from quant_agent.schemas.research_records import ResearchSessionRecord


@dataclass(frozen=True)
class PreparedResearchPlan:
    """A plan plus consistency digests captured against the compose-time inputs."""

    plan: ExperimentPlan
    dataset_fingerprint: str
    registry_fingerprint: str
    planning_trace: dict[str, Any] = field(default_factory=dict)
    artifact_context_resources: dict[str, Any] = field(default_factory=dict)


class ResearchRequestService:
    """Compose plans against session inputs and submit only through its lifecycle."""

    def __init__(
        self,
        lifecycle: ResearchLifecycle,
        model: Any,
        *,
        max_tool_calls: int = 3,
        max_repair_attempts: int = 2,
        planning_mode: str = "direct_dag",
        max_intent_tool_calls: int = 10,
        max_intent_model_invocations: int = 12,
        max_intent_tool_response_bytes: int = 24_000,
        max_intent_duration_seconds: float = 120.0,
        max_intent_structured_repairs: int = 1,
        max_source_clarifications: int = 1,
        max_research_design_context_chars: int = 6000,
        max_research_design_memory_chars: int = 5000,
        max_research_design_prompt_bytes: int = 24000,
        scientific_reasoner: Any | None = None,
        method_composer: Any | None = None,
        ambiguity_resolver: Any | None = None,
        decomposed_template_registry: Any | None = None,
    ) -> None:
        if not isinstance(lifecycle, ResearchLifecycle):
            raise TypeError("lifecycle must be a ResearchLifecycle")
        self._lifecycle = lifecycle
        self._model = model
        self._scientific_reasoner = scientific_reasoner if scientific_reasoner is not None else model
        self._method_composer = method_composer if method_composer is not None else model
        self._ambiguity_resolver = ambiguity_resolver if ambiguity_resolver is not None else model
        self._decomposed_template_registry = decomposed_template_registry
        self._max_tool_calls = max_tool_calls
        self._max_repair_attempts = max_repair_attempts
        if planning_mode not in {"direct_dag", "intent_compiler", "research_design", "decomposed_research_design"}:
            raise ValueError("planning_mode must be 'direct_dag', 'intent_compiler', 'research_design', or 'decomposed_research_design'")
        if max_source_clarifications not in {0, 1}:
            raise ValueError("max_source_clarifications is currently bounded to 0 or 1")
        self._planning_mode = planning_mode
        self._max_intent_tool_calls = max_intent_tool_calls
        self._max_intent_model_invocations = max_intent_model_invocations
        self._max_intent_tool_response_bytes = max_intent_tool_response_bytes
        self._max_intent_duration_seconds = max_intent_duration_seconds
        self._max_intent_structured_repairs = max_intent_structured_repairs
        self._max_source_clarifications = max_source_clarifications
        if min(max_research_design_context_chars, max_research_design_memory_chars,
               max_research_design_prompt_bytes) <= 0:
            raise ValueError("research-design context and prompt budgets must be positive")
        self._max_research_design_context_chars = max_research_design_context_chars
        self._max_research_design_memory_chars = max_research_design_memory_chars
        self._max_research_design_prompt_bytes = max_research_design_prompt_bytes

    @property
    def lifecycle(self) -> ResearchLifecycle:
        """Expose the execution boundary for graph nodes; never expose executor dispatch."""
        return self._lifecycle

    def prepare_plan(
        self,
        session_id: str,
        *,
        objective: str,
        context: str,
        execution_context: ExecutionContext,
        idempotency_key: str | None = None,
        planning_stage: str = "initial",
        research_state: ResearchState | None = None,
        config: dict[str, Any] | None = None,
    ) -> PreparedResearchPlan:
        """Compose against a defensive dataset snapshot without executing or persisting."""
        self._validate_request(
            session_id=session_id,
            objective=objective,
            context=context,
            execution_context=execution_context,
            hypothesis_ids=None,
            idempotency_key=idempotency_key,
        )
        session = self._lifecycle.get(session_id)
        self._ensure_session_dataset(session, execution_context)
        registry = self._trusted_registry()
        snapshot = _snapshot_execution_context(execution_context)
        if self._planning_mode == "direct_dag":
            composer = DynamicPlanComposer(
                self._model,
                registry,
                max_tool_calls=self._max_tool_calls,
                max_repair_attempts=self._max_repair_attempts,
            )
            plan = composer.compose(
                objective=objective,
                context=context,
                dataset=snapshot.dataset,
                feature_columns=snapshot.feature_columns,
                dataset_id=snapshot.dataset_id,
                timestamp_column=snapshot.timestamp_column,
                entity_column=snapshot.entity_column,
                target_column=snapshot.target_column,
                planning_stage=planning_stage,
                research_state=research_state,
                config=config,
            )
            planning_trace = getattr(composer, "planning_trace", {})
        elif self._planning_mode == "intent_compiler":
            from quant_agent.research.intent_compiler import (
                CompilationStatus, CompilerContext, compile_research_intent,
            )
            from quant_agent.research.intent_planner import (
                IntentPlanningError, ToolAssistedIntentPlanner,
            )

            session_evidence_ids = {item.evidence_id for item in session.evidence}
            planner = ToolAssistedIntentPlanner(
                self._model, max_tool_calls=self._max_intent_tool_calls,
                max_model_invocations=self._max_intent_model_invocations,
                max_tool_response_bytes=self._max_intent_tool_response_bytes,
                max_duration_seconds=self._max_intent_duration_seconds,
                max_structured_repairs=self._max_intent_structured_repairs,
            )
            try:
                result = planner.plan(
                    objective=objective,
                    context=(context + "\n\nPersisted research knowledge (validated session state):\n"
                             + json.dumps(session.research_knowledge.model_dump(mode="json"),
                                          ensure_ascii=False, sort_keys=True)),
                    registry=registry,
                    execution_context=snapshot, prior_evidence_ids=sorted(session_evidence_ids),
                )
            except IntentPlanningError as exc:
                self._persist_blocked_proposal(session_id, objective, str(exc), exc.planning_trace)
                raise
            outcome_requires_stop = result.outcome is not None and result.outcome.status not in {
                "READY", "NEEDS_CLARIFICATION"
            }
            if outcome_requires_stop:
                error = IntentPlanningError(
                    f"planning outcome is {result.outcome.status}", trace=result.trace
                )
                self._persist_blocked_proposal(session_id, objective, str(error), result.trace)
                raise error
            compiler_context = CompilerContext.from_execution_context(snapshot)
            intent = result.intent
            compilation = result.compilation or compile_research_intent(intent, registry, compiler_context)
            clarification_attempts: list[dict[str, Any]] = []
            source_ambiguity_codes = {
                "AMBIGUOUS_SOURCE", "AMBIGUOUS_SOURCE_PORT", "AMBIGUOUS_POTENTIAL_SOURCES",
            }
            if (self._max_source_clarifications > 0
                    and compilation.status is CompilationStatus.NEEDS_CLARIFICATION
                    and len(compilation.ambiguities) == 1
                    and compilation.ambiguities[0].code in source_ambiguity_codes):
                diagnostic = compilation.ambiguities[0].model_dump()
                candidates = list(diagnostic.get("candidate_sources", []))
                before = intent.model_dump(mode="json")
                intent = planner.clarify_source(
                    intent=intent, diagnostic=diagnostic, candidates=candidates,
                    trace=result.trace,
                )
                compilation = compile_research_intent(intent, registry, compiler_context)
                clarification_attempts.append({
                    "diagnostic": diagnostic, "intent_before": before,
                    "intent_after": intent.model_dump(mode="json"),
                    "retry_status": compilation.status.value,
                })
            planning_trace = {
                **result.trace,
                "planning_mode": "intent_compiler",
                "research_intent": intent.model_dump(mode="json"),
                "intent_schema_version": intent.schema_version,
                "clarification_attempts": clarification_attempts,
                "compilation": compilation.model_dump(),
            }
            if compilation.status is not CompilationStatus.COMPILABLE or compilation.plan is None:
                error = IntentPlanningError(
                    f"intent compilation ended with {compilation.status.value}", trace=planning_trace
                )
                self._persist_blocked_proposal(session_id, objective, str(error), planning_trace)
                raise error
            plan = compilation.plan
        elif self._planning_mode == "decomposed_research_design":
            from quant_agent.research.decomposed_scientific_planner import DecomposedScientificPlanner
            from quant_agent.research.research_memory import render_research_memory
            from quant_agent.research.scientific_templates import ScientificTemplateRegistry
            from quant_agent.schemas.scientific_artifacts import ScientificGraphBinding
            from quant_agent.research.research_lifecycle import _artifact_row_domain, _frame_fingerprint

            if len(context) > self._max_research_design_context_chars:
                raise ResearchLifecycleError("decomposed planning user context exceeds the configured character budget")
            template_catalog = self._decomposed_template_registry or ScientificTemplateRegistry()
            artifact_candidates = self._lifecycle.discover_scientific_artifacts(
                session_id, dataset_id=snapshot.dataset_id
            )
            packet = render_research_memory(
                session.research_knowledge, objective,
                max_chars=self._max_research_design_memory_chars,
                experiments=session.experiments, evidence=session.evidence,
                artifacts=artifact_candidates,
            )
            candidate_by_id = {item["reference"].artifact_id: item for item in artifact_candidates}
            artifact_bindings: dict[str, dict[str, Any]] = {}
            artifact_context_resources: dict[str, Any] = {}
            artifact_descriptions: list[dict[str, Any]] = []
            for alias, artifact_id in packet.artifact_references.items():
                item = candidate_by_id[artifact_id]
                metadata, descriptor = item["metadata"], item["descriptor"]
                resource_name = f"scientific_artifact_{alias}"
                status = item["status"]
                if metadata.dataset_id != snapshot.dataset_id:
                    status = "incompatible_dataset"
                binding = ScientificGraphBinding(
                    reference=f"@artifact:{alias}", structural_type=metadata.structural_type,
                    semantic_role=metadata.semantic_role, dataset_id=metadata.dataset_id,
                    dataset_fingerprint=metadata.dataset_fingerprint,
                    alignment_key=metadata.row_domain_identity,
                    row_alignment="exact" if metadata.semantic_role == "predictive_signal" else "dataset",
                    target_identity=metadata.target_identity, prediction_horizon=metadata.prediction_horizon,
                    partition_provenance=metadata.partition_provenance,
                    signal_identity=metadata.signal_identity,
                    availability_assumption=metadata.availability_assumption,
                )
                artifact_bindings[alias] = {"resource_name": resource_name, "binding": binding,
                    "descriptor": descriptor, "metadata": metadata, "status": status}
                artifact_descriptions.append({"reference": f"@artifact:{alias}",
                    "logical_name": descriptor.logical_name, "semantic_role": metadata.semantic_role,
                    "structural_type": metadata.structural_type, "columns": list(descriptor.columns),
                    "target_identity": metadata.target_identity, "prediction_horizon": metadata.prediction_horizon,
                    "availability_status": status})
                if status == "available":
                    artifact_context_resources[resource_name] = item["payload"]
            snapshot = _execution_context_with_resources(snapshot, artifact_context_resources)
            planner = DecomposedScientificPlanner(
                self._scientific_reasoner, self._method_composer, self._ambiguity_resolver,
                template_registry=template_catalog,
                max_expanded_steps=max(1, int((config or {}).get("max_expanded_steps", 30))),
                max_methods=max(1, int((config or {}).get("max_scientific_methods", 12))),
            )
            try:
                result = planner.plan(
                    objective=objective, research_question=objective,
                    context=context, dataset=snapshot.dataset, dataset_id=snapshot.dataset_id,
                    feature_columns=snapshot.feature_columns, target_column=snapshot.target_column,
                    timestamp_column=snapshot.timestamp_column, entity_column=snapshot.entity_column,
                    registry=registry, artifact_descriptions=artifact_descriptions,
                    artifact_bindings=artifact_bindings, memory_text=packet.text,
                    memory_reference_ids=set(packet.references),
                    computational_budget={"remaining_experiments": session.remaining_execution_budget},
                    compile_kwargs={"dataset_fingerprint": _frame_fingerprint(snapshot.dataset),
                        "prediction_horizon": (str(snapshot.dataset.attrs.get("prediction_horizon"))
                            if snapshot.dataset.attrs.get("prediction_horizon") is not None else None),
                        "dataset_row_domain_identity": _artifact_row_domain(snapshot.dataset, snapshot)},
                    config=child_trace_config(config, run_name="decomposed_research_design", metadata={
                        "planning_mode": "decomposed_research_design", "research_session_id": session_id}),
                )
                plan, planning_trace = result.compilation.plan, result.trace
                planning_trace["memory_reference_map"] = packet.references
                planning_trace["artifact_reference_map"] = packet.artifact_references
                planning_trace["planning_mode"] = "decomposed_research_design"
                planning_trace["artifact_bindings"] = artifact_descriptions
            except Exception as exc:
                trace = getattr(exc, "planning_trace", {})
                trace = {**trace, "planning_mode": "decomposed_research_design",
                         "error": f"{type(exc).__name__}: {exc}",
                         "classification": getattr(exc, "classification", "planning_failure")}
                self._persist_blocked_proposal(session_id, objective, str(exc), trace)
                raise ResearchLifecycleError(f"decomposed scientific planning failed: {exc}") from exc
        else:
            from quant_agent.research.research_design_compiler import compile_research_design
            from quant_agent.research.research_memory import design_fingerprint, render_research_memory
            from quant_agent.research.scientific_templates import ScientificTemplateRegistry
            from quant_agent.schemas.scientific_artifacts import ScientificGraphBinding
            from quant_agent.schemas.research_design import ResearchDesign

            from quant_agent.research.research_lifecycle import _artifact_row_domain, _frame_fingerprint
            artifact_candidates = self._lifecycle.discover_scientific_artifacts(
                session_id, dataset_id=snapshot.dataset_id
            )
            packet = render_research_memory(
                session.research_knowledge, objective,
                max_chars=self._max_research_design_memory_chars,
                experiments=session.experiments, evidence=session.evidence,
                artifacts=artifact_candidates,
            )
            candidate_by_id = {item["reference"].artifact_id: item for item in artifact_candidates}
            artifact_bindings: dict[str, dict[str, Any]] = {}
            artifact_context_resources: dict[str, Any] = {}
            for alias, artifact_id in packet.artifact_references.items():
                item = candidate_by_id[artifact_id]
                metadata = item["metadata"]
                descriptor = item["descriptor"]
                resource_name = f"scientific_artifact_{alias}"
                status = item["status"]
                if metadata.dataset_id != snapshot.dataset_id:
                    status = "incompatible_dataset"
                binding = ScientificGraphBinding(
                    reference=f"@artifact:{alias}", structural_type=metadata.structural_type,
                    semantic_role=metadata.semantic_role, dataset_id=metadata.dataset_id,
                    dataset_fingerprint=metadata.dataset_fingerprint,
                    alignment_key=metadata.row_domain_identity,
                    row_alignment="exact" if metadata.semantic_role == "predictive_signal" else "dataset",
                    target_identity=metadata.target_identity,
                    prediction_horizon=metadata.prediction_horizon,
                    partition_provenance=metadata.partition_provenance,
                    signal_identity=metadata.signal_identity,
                    availability_assumption=metadata.availability_assumption,
                )
                artifact_bindings[alias] = {
                    "resource_name": resource_name, "binding": binding,
                    "descriptor": descriptor, "metadata": metadata, "status": status,
                }
                if status == "available":
                    artifact_context_resources[resource_name] = item["payload"]
            snapshot = _execution_context_with_resources(snapshot, artifact_context_resources)
            if len(context) > self._max_research_design_context_chars:
                raise ResearchLifecycleError(
                    "research-design user context exceeds the configured character budget; "
                    "provide a shorter scientific summary"
                )
            templates = [{
                "key": item.key, "purpose": item.description,
                "parameters": dict(item.parameters), "assumptions": list(item.assumptions),
                "input_ports": {name: port.model_dump(mode="json") for name, port in item.input_ports.items()},
                "output_ports": {name: port.model_dump(mode="json") for name, port in item.output_ports.items()},
            } for item in ScientificTemplateRegistry().all()]
            system = (
                "Design one quantitative experiment that advances the session objective, using only the "
                "supplied templates and trusted feature transforms. The experiment question may be narrower "
                "than the session objective, but must remain in scope. Return the ResearchDesign schema. "
                "You may propose a novel signal only "
                "as a bounded SignalExpression tree; never provide code, operation IDs, executor step IDs, "
                "or invented data sources. Keep the experiment question within the session objective's scope. "
                "Cite relevant memory using M# references. Reuse a listed scientific output by binding an input port to its invocation-local @artifact:A# reference. "
                "A requested unavailable prerequisite must be stated in the design question/hypothesis and "
                "must not be fabricated."
            )
            human = json.dumps({
                "objective": objective,
                "user_context": context,
                "dataset_schema": {
                    "columns": [{"name": str(column), "dtype": str(snapshot.dataset[column].dtype)}
                                for column in snapshot.dataset.columns],
                    "feature_columns": snapshot.feature_columns,
                    "target_column": snapshot.target_column,
                    "timestamp_column": snapshot.timestamp_column,
                    "entity_column": snapshot.entity_column,
                },
                "allowed_feature_transforms": ["returns", "volume", "volatility"],
                "analysis_sources": ["dataset", "discovery_partition", "validation_partition"],
                "composition_rule": (
                    "Give each analysis an optional unique label. Bind an input port to @dataset, @features, @signal, @artifact:A#, "
                    "@signal, or a prior node's semantic output as label.output_role. Python topologically "
                    "orders nodes and resolves the roles; never provide operation names or executor references. "
                    "A temporal_partition must precede any node that references its partition output role."
                ),
                "allowed_signal_operators": {
                    "unary": ["negate", "absolute", "rank", "zscore", "log"],
                    "binary": ["add", "subtract", "multiply", "divide"],
                    "rolling": ["mean", "std", "sum", "min", "max"],
                },
                "templates": templates,
                "persisted_memory": packet.text,
                "artifact_reference_syntax": "@artifact:A# from the supplied reusable scientific outputs list",
                "artifacts": [{"reference": alias, "description": candidate_by_id[artifact_id]["descriptor"].logical_name,
                               "semantic_role": candidate_by_id[artifact_id]["metadata"].semantic_role,
                               "structural_type": candidate_by_id[artifact_id]["metadata"].structural_type,
                               "dataset_compatibility": candidate_by_id[artifact_id]["descriptor"].compatibility,
                               "status": artifact_bindings[alias]["status"]}
                              for alias, artifact_id in packet.artifact_references.items()],
            }, ensure_ascii=False, sort_keys=True, default=str)
            schema_bytes = len(json.dumps(ResearchDesign.model_json_schema(), sort_keys=True).encode("utf-8"))
            system_bytes = len(system.encode("utf-8"))
            human_bytes = len(human.encode("utf-8"))
            prompt_bytes = system_bytes + human_bytes
            if prompt_bytes > self._max_research_design_prompt_bytes:
                raise ResearchLifecycleError(
                    "research-design prompt exceeds the configured byte budget; reduce data description "
                    "or raise the explicit budget"
                )
            try:
                structured = self._model.with_structured_output(
                    ResearchDesign, method="json_schema", include_raw=True,
                )
                raw = invoke_runnable(
                    structured, [("system", system), ("human", human)],
                    config=child_trace_config(config, run_name="research_design", metadata={
                        "planning_mode": "research_design",
                        "research_session_id": session_id,
                    }),
                )
                if not isinstance(raw, dict) or set(raw) != {"raw", "parsed", "parsing_error"}:
                    raise ValueError("structured design output returned a malformed envelope")
                if raw["parsing_error"] is not None or raw["parsed"] is None:
                    raise ValueError(f"structured design output failed parsing: {raw['parsing_error']}")
                design = raw["parsed"] if isinstance(raw["parsed"], ResearchDesign) else ResearchDesign.model_validate(raw["parsed"])
                unknown_refs = set(design.memory_references) - set(packet.references)
                if unknown_refs:
                    raise ValueError(f"design cites unknown memory references: {sorted(unknown_refs)}")
                compilation = compile_research_design(
                    design, registry, dataset=snapshot.dataset, dataset_id=snapshot.dataset_id,
                    feature_columns=snapshot.feature_columns, target_column=snapshot.target_column,
                    timestamp_column=snapshot.timestamp_column, entity_column=snapshot.entity_column,
                    artifact_bindings=artifact_bindings,
                    dataset_fingerprint=_frame_fingerprint(snapshot.dataset),
                    prediction_horizon=(str(snapshot.dataset.attrs.get("prediction_horizon"))
                                        if snapshot.dataset.attrs.get("prediction_horizon") is not None else None),
                    dataset_row_domain_identity=_artifact_row_domain(snapshot.dataset, snapshot),
                )
                plan = compilation.plan
                planning_trace = {
                    "planning_mode": "research_design",
                    "model_invocations": 1,
                    "prompt_bytes": prompt_bytes,
                    "system_prompt_bytes": system_bytes,
                    "human_context_bytes": human_bytes,
                    "output_schema_bytes": schema_bytes,
                    "opaque_operation_ids_exposed": 0,
                    "persistent_infrastructure_ids_exposed": 0,
                    "model_visible_template_count": len(templates),
                    "model_visible_artifact_count": len(packet.artifact_references),
                    "model_visible_prior_evidence_record_count": packet.selected_count,
                    "context_limits": {
                        "user_context_chars": self._max_research_design_context_chars,
                        "memory_chars": self._max_research_design_memory_chars,
                        "prompt_bytes": self._max_research_design_prompt_bytes,
                    },
                    "research_design": design.model_dump(mode="json"),
                    "design_fingerprint": design_fingerprint(design, dataset_id=snapshot.dataset_id),
                    "memory_reference_map": packet.references,
                    "artifact_reference_map": packet.artifact_references,
                    "consumed_scientific_artifacts": [
                        {"artifact_id": packet.artifact_references[ref.removeprefix("@artifact:")],
                         "local_reference": ref, "input_role": role,
                         "producing_experiment_id": artifact_bindings[ref.removeprefix("@artifact:")]["metadata"].producing_experiment_id}
                        for analysis in design.analyses for role, ref in analysis.inputs.items()
                        if ref.startswith("@artifact:")
                    ],
                    "selected_templates": list(compilation.selected_templates),
                    "required_operations": list(compilation.required_operations),
                    "assumptions": list(compilation.assumptions),
                    "plan": plan.model_dump(mode="json"),
                }
            except Exception as exc:
                trace = {"planning_mode": "research_design", "error": f"{type(exc).__name__}: {exc}"}
                if getattr(exc, "code", None):
                    trace["composition_diagnostic"] = {
                        "code": exc.code, "node": getattr(exc, "node", None),
                        "message": str(exc),
                    }
                self._persist_blocked_proposal(session_id, objective, str(exc), trace)
                raise ResearchLifecycleError(f"research design could not be compiled: {exc}") from exc
        prepared = PreparedResearchPlan(
            plan=plan,
            dataset_fingerprint=fingerprint_execution_context(snapshot),
            registry_fingerprint=fingerprint_registry(registry),
            planning_trace=planning_trace,
            artifact_context_resources=artifact_context_resources if self._planning_mode in {"research_design", "decomposed_research_design"} else {},
        )
        return PreparedResearchPlan(
            plan=_with_idempotency_identity(prepared.plan, session_id, idempotency_key),
            dataset_fingerprint=prepared.dataset_fingerprint,
            registry_fingerprint=prepared.registry_fingerprint,
            planning_trace=prepared.planning_trace,
            artifact_context_resources=prepared.artifact_context_resources,
        )

    def validate_prepared_plan(
        self,
        session_id: str,
        prepared: PreparedResearchPlan,
        execution_context: ExecutionContext,
    ) -> None:
        """Recheck compose-time dataset and registry identity before lifecycle submission."""
        if not isinstance(prepared, PreparedResearchPlan):
            raise TypeError("prepared must be a PreparedResearchPlan")
        if not isinstance(execution_context, ExecutionContext):
            raise TypeError("execution_context must be an ExecutionContext")
        session = self._lifecycle.get(session_id)
        self._ensure_session_dataset(session, execution_context)
        registry = self._trusted_registry()
        effective_context = _execution_context_with_resources(execution_context, prepared.artifact_context_resources)
        if fingerprint_execution_context(effective_context) != prepared.dataset_fingerprint:
            raise ResearchLifecycleError(
                "execution dataset or feature contract changed after plan composition"
            )
        if fingerprint_registry(registry) != prepared.registry_fingerprint:
            raise ResearchLifecycleError(
                "trusted operation registry changed after plan composition"
            )
        if prepared.plan.dataset_id != execution_context.dataset_id:
            raise ResearchLifecycleError(
                "prepared plan dataset_id does not match execution dataset"
            )
        validate_plan(
            prepared.plan,
            registry,
            dataset=effective_context.dataset,
            feature_columns=effective_context.feature_columns,
            timestamp_column=effective_context.timestamp_column,
            target_column=effective_context.target_column,
            context_resource_types=effective_context.context_resource_types(),
        )

    def execute_prepared_plan(
        self,
        session_id: str,
        prepared: PreparedResearchPlan,
        execution_context: ExecutionContext,
        *,
        hypothesis_ids: list[str],
        objective: str,
        assumptions: list[str] | None = None,
        idempotency_key: str | None = None,
        planning_trace: dict[str, Any] | None = None,
        parent_experiment_ids: list[str] | None = None,
    ) -> ResearchSessionRecord:
        """Submit an already composed plan through lifecycle.execute, with safe recovery.

        A repeated key never dispatches a second execution. An existing terminal experiment is
        returned from session state; a lingering running record is reconciled through the
        lifecycle's recovery API and returned as failed.
        """
        self._validate_request(
            session_id=session_id,
            objective=objective,
            context="",
            execution_context=execution_context,
            hypothesis_ids=hypothesis_ids,
            idempotency_key=idempotency_key,
        )
        self.validate_prepared_plan(session_id, prepared, execution_context)
        # Research-design hypotheses are registered deterministically at the lifecycle
        # boundary. The model supplies only a statement; Python owns canonical IDs.
        trace = planning_trace or prepared.planning_trace
        design_payload = (trace.get("research_design") or trace.get("final_research_design")) if isinstance(trace, dict) else None
        proposed_statement = design_payload.get("hypothesis") if isinstance(design_payload, dict) else None
        effective_hypothesis_ids = list(hypothesis_ids)
        if isinstance(proposed_statement, str) and proposed_statement.strip():
            session, registered_id = self._lifecycle.register_proposed_hypothesis(
                session_id, proposed_statement
            )
            if registered_id not in effective_hypothesis_ids:
                effective_hypothesis_ids.append(registered_id)
        self._validate_request(
            session_id=session_id,
            objective=objective,
            context="",
            execution_context=execution_context,
            hypothesis_ids=effective_hypothesis_ids,
            idempotency_key=idempotency_key,
        )
        plan = _with_idempotency_identity(prepared.plan, session_id, idempotency_key)
        if plan.experiment_id != prepared.plan.experiment_id:
            raise ResearchLifecycleError(
                "prepared plan experiment identity does not match idempotency key"
            )

        current = self._lifecycle.get(session_id)
        existing = next(
            (item for item in current.experiments if item.experiment_id == str(plan.experiment_id)),
            None,
        )
        if existing is not None:
            if (
                existing.plan.model_dump(mode="json") != plan.model_dump(mode="json")
                or existing.objective != objective
                or existing.hypothesis_ids != effective_hypothesis_ids
                or existing.input_dataset_ids != [execution_context.dataset_id]
                or existing.parent_experiment_ids != list(parent_experiment_ids or [])
            ):
                raise ResearchLifecycleError(
                    "idempotency key already belongs to a different experiment request"
                )
            if existing.execution_status == "running":
                return self._lifecycle.recover_incomplete(
                    session_id, experiment_id=existing.experiment_id
                )
            return current

        return self._lifecycle.execute(
            session_id,
            plan,
            _snapshot_execution_context(_execution_context_with_resources(
                execution_context, prepared.artifact_context_resources
            )),
            hypothesis_ids=effective_hypothesis_ids,
            objective=objective,
            assumptions=assumptions,
            planning_trace=planning_trace or prepared.planning_trace,
            parent_experiment_ids=parent_experiment_ids,
        )

    def compose_and_execute(
        self,
        session_id: str,
        *,
        objective: str,
        context: str,
        execution_context: ExecutionContext,
        hypothesis_ids: list[str],
        assumptions: list[str] | None = None,
        idempotency_key: str | None = None,
    ) -> ResearchSessionRecord:
        """Backward-compatible compose-and-submit convenience method."""
        self._validate_request(
            session_id=session_id,
            objective=objective,
            context=context,
            execution_context=execution_context,
            hypothesis_ids=hypothesis_ids,
            idempotency_key=idempotency_key,
        )
        prepared = self.prepare_plan(
            session_id,
            objective=objective,
            context=context,
            execution_context=execution_context,
            idempotency_key=idempotency_key,
        )
        return self.execute_prepared_plan(
            session_id,
            prepared,
            execution_context,
            hypothesis_ids=hypothesis_ids,
            objective=objective,
            assumptions=assumptions,
            idempotency_key=idempotency_key,
        )

    def _trusted_registry(self) -> OperationRegistry:
        registry = self._lifecycle.operation_registry
        if not isinstance(registry, OperationRegistry):
            raise ResearchLifecycleError("lifecycle executor has no trusted operation registry")
        return registry

    def _persist_blocked_proposal(
        self, session_id: str, objective: str, reason: str, trace: dict[str, Any]
    ) -> None:
        """Append a stable non-executable planning failure to session knowledge."""
        from hashlib import sha256
        from quant_agent.schemas.research_knowledge import (
            BlockedExperimentProposal, ResearchKnowledgeUpdate,
        )

        trace_json = json.dumps(trace, sort_keys=True, default=str)
        proposal_id = "blocked-" + sha256(f"{objective}|{trace_json}".encode("utf-8")).hexdigest()[:24]
        diagnostics = [
            item for report in trace.get("automatic_verifications", [])
            for item in report.get("diagnostics", [])
        ]
        compilation = trace.get("compilation", {})
        for key in ("ambiguities", "missing_prerequisites", "errors"):
            diagnostics.extend(compilation.get(key, []))
        proposal = BlockedExperimentProposal(
            proposal_id=proposal_id, research_question=objective[:2000], reason=reason[:2000],
            missing_prerequisites=[str(item.get("message", item.get("reason", item.get("code", ""))))[:500]
                                   for item in diagnostics[:50]],
            constraints=[str(item.get("code", "planning_validation")) for item in diagnostics[:50]],
            retry_conditions=["Retry after correcting the reported contract fields or supplying missing data."],
        )
        self._lifecycle.update_research_knowledge(
            session_id, ResearchKnowledgeUpdate(blocked_proposals=[proposal])
        )

    def discover_capabilities(
        self,
        query: str,
        *,
        config: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return read-only, live registry metadata relevant to a research question."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("capability query must be a non-empty string")
        result = invoke_runnable(
            create_research_capability_tool(self._trusted_registry(), query=query),
            {"query": query},
            config=child_trace_config(
                config,
                run_name="interpretation_capability_discovery",
                metadata={"discovery_question": query[:1000]},
            ),
        )
        if not isinstance(result, list) or not all(isinstance(item, dict) for item in result):
            raise ResearchLifecycleError("trusted capability discovery returned malformed metadata")
        return result

    @staticmethod
    def _ensure_session_dataset(
        session: ResearchSessionRecord, execution_context: ExecutionContext
    ) -> None:
        if execution_context.dataset_id not in {
            reference.dataset_id for reference in session.dataset_references
        }:
            raise ResearchLifecycleError(
                "execution dataset is not declared by the requested research session"
            )

    @staticmethod
    def _validate_request(
        *,
        session_id: str,
        objective: str,
        context: str,
        execution_context: ExecutionContext,
        hypothesis_ids: list[str] | None,
        idempotency_key: str | None,
    ) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if not isinstance(objective, str) or len(objective.strip()) < 10:
            raise ValueError("objective must contain at least 10 non-whitespace characters")
        if not isinstance(context, str):
            raise TypeError("context must be a string")
        if not isinstance(execution_context, ExecutionContext):
            raise TypeError("execution_context must be an ExecutionContext")
        if hypothesis_ids is not None and (
            not isinstance(hypothesis_ids, list) or not hypothesis_ids
        ):
            raise ValueError("hypothesis_ids must be a non-empty list")
        if idempotency_key is not None and (
            not isinstance(idempotency_key, str) or not idempotency_key.strip()
        ):
            raise ValueError("idempotency_key must be a non-empty string when supplied")


def _snapshot_execution_context(context: ExecutionContext) -> ExecutionContext:
    return ExecutionContext(
        dataset=context.dataset.copy(deep=True),
        dataset_id=context.dataset_id,
        feature_columns=list(context.feature_columns),
        target_column=context.target_column,
        timestamp_column=context.timestamp_column,
        entity_column=context.entity_column,
        metadata=deepcopy(context.metadata),
        context_resources=deepcopy(dict(context.context_resources)),
    )


def _execution_context_with_resources(
    context: ExecutionContext, additional: dict[str, Any]
) -> ExecutionContext:
    resources = dict(context.context_resources)
    for name, value in additional.items():
        if name in resources and resource_fingerprint(resources[name]) != resource_fingerprint(value):
            raise ResearchLifecycleError(f"scientific artifact resource name collision: {name}")
        resources[name] = value
    return ExecutionContext(
        dataset=context.dataset, dataset_id=context.dataset_id,
        feature_columns=list(context.feature_columns), target_column=context.target_column,
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
        metadata=deepcopy(context.metadata), context_resources=resources,
    )


def fingerprint_execution_context(context: ExecutionContext) -> str:
    """Fingerprint dataset values and their execution contract without checkpointing the frame."""
    try:
        row_hash = pd.util.hash_pandas_object(context.dataset, index=True, categorize=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("execution dataset must contain hashable scalar values") from exc
    contract = {
        "dataset_id": context.dataset_id,
        "columns": [str(column) for column in context.dataset.columns],
        "dtypes": [str(dtype) for dtype in context.dataset.dtypes],
        "index_dtype": str(context.dataset.index.dtype),
        "feature_columns": context.feature_columns,
        "target_column": context.target_column,
        "timestamp_column": context.timestamp_column,
        "entity_column": context.entity_column,
        "context_resources": {
            name: resource_fingerprint(value)
            for name, value in sorted(context.context_resources.items())
        },
    }
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode("utf-8"))
    digest.update(row_hash.to_numpy().tobytes())
    return digest.hexdigest()


def fingerprint_registry(registry: OperationRegistry) -> str:
    """Fingerprint current registered names, contracts, and handler identities."""
    definitions = []
    for name in registry.names():
        definition = registry.get(name)
        handler = definition.handler
        definitions.append(
            {
                "name": definition.name,
                "description": definition.description,
                "required_inputs": sorted(definition.required_inputs),
                "optional_inputs": sorted(definition.optional_inputs),
                "output_keys": sorted(definition.output_keys),
                "wrapper_output_keys": sorted(definition.wrapper_output_keys),
                "stable_output_keys": sorted(definition.compiler_output_keys()),
                "conditional_output_keys": dict(definition.conditional_output_keys),
                "input_types": dict(sorted(definition.input_types.items())),
                "input_schemas": {
                    key: definition.input_models[key].model_json_schema()
                    for key in sorted(definition.input_models)
                },
                "output_types": dict(sorted(definition.output_types.items())),
                "input_contracts": repr(definition.input_contracts),
                "output_contracts": repr(definition.output_contracts),
                "lineage_policy": repr(definition.lineage_policy),
                "allow_dynamic_output_keys": definition.allow_dynamic_output_keys,
                "handler": [
                    getattr(handler, "__module__", type(handler).__module__),
                    getattr(handler, "__qualname__", type(handler).__qualname__),
                ],
            }
        )
    payload = json.dumps(definitions, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _with_idempotency_identity(
    plan: ExperimentPlan, session_id: str, idempotency_key: str | None
) -> ExperimentPlan:
    if idempotency_key is None:
        return plan
    return plan.model_copy(
        update={"experiment_id": _idempotency_experiment_id(session_id, idempotency_key)}
    )


def _idempotency_experiment_id(session_id: str, idempotency_key: str) -> UUID:
    experiment_id = uuid5(
        NAMESPACE_URL,
        f"quant-agent:{session_id}:{idempotency_key.strip()}",
    )
    return experiment_id


__all__ = [
    "PreparedResearchPlan",
    "ResearchRequestService",
    "fingerprint_execution_context",
    "fingerprint_registry",
]
