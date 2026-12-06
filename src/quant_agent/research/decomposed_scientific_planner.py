"""Opt-in staged scientific planning and contract-driven ResearchDesign assembly."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd

from langchain_core.messages import HumanMessage, SystemMessage

from quant_agent.research.expression_translation import ExpressionTranslationError, translate_signal_formula
from quant_agent.research.research_design_compiler import ResearchDesignCompilation, compile_research_design
from quant_agent.research.research_tracing import invoke_runnable
from quant_agent.research.scientific_templates import ScientificTemplateRegistry
from quant_agent.schemas.decomposed_planning import (
    LogicalInputBinding, LogicalMethodGraph, ScientificDecisionResolution, ScientificHandoff,
)
from quant_agent.schemas.research_design import ResearchAnalysis, ResearchDesign, ResearchFeatureTransform


class DecomposedPlanningError(ValueError):
    def __init__(self, message: str, *, classification: str, trace: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.classification = classification
        self.planning_trace = trace or {}


class StructuredStageError(ValueError):
    def __init__(self, message: str, *, prompt: str, raw_summary: str = "") -> None:
        super().__init__(message)
        self.prompt = prompt
        self.raw_summary = raw_summary[:2000]


@dataclass(frozen=True)
class DecomposedPlanningResult:
    design: ResearchDesign
    compilation: ResearchDesignCompilation
    trace: dict[str, Any]


def _schema_invoke(model: Any, schema: type, system: str, human: str, config: Mapping[str, Any] | None) -> tuple[Any, str]:
    prompt = f"SYSTEM\n{system}\nHUMAN\n{human}"
    raw: Any = None
    try:
        structured = model.with_structured_output(schema, method="json_schema", include_raw=False)
        messages = [SystemMessage(content=system), HumanMessage(content=human)]
        raw = invoke_runnable(structured, messages, config=config)
        if isinstance(raw, schema):
            parsed = raw
        elif isinstance(raw, dict) and set(raw) == {"raw", "parsed", "parsing_error"}:
            if raw["parsing_error"] is not None or raw["parsed"] is None:
                raise ValueError(f"structured response parse failure: {raw['parsing_error']}")
            parsed = schema.model_validate(raw["parsed"])
        else:
            parsed = schema.model_validate(raw)
        return parsed, prompt
    except Exception as exc:
        safe_message = re.sub(r"(?i)(api[_ -]?key|authorization|bearer)\s*[:=]?\s*[^\s,;]+", r"\1=[redacted]", str(exc))
        raise StructuredStageError(f"{type(exc).__name__}: {safe_message}", prompt=prompt,
                                   raw_summary=repr(raw)) from exc


class DecomposedScientificPlanner:
    """Three independently injected reasoning roles with deterministic binding between them."""

    def __init__(
        self,
        scientific_reasoner: Any,
        method_composer: Any,
        ambiguity_resolver: Any,
        *,
        template_registry: ScientificTemplateRegistry | None = None,
        max_methods: int = 12,
        max_expanded_steps: int = 30,
        max_feature_transforms: int = 8,
        max_signal_nodes: int = 64,
        max_prompt_bytes: int = 48_000,
    ) -> None:
        if min(max_methods, max_expanded_steps, max_feature_transforms, max_signal_nodes, max_prompt_bytes) <= 0:
            raise ValueError("decomposed planning limits must be positive")
        self.reasoner, self.composer, self.resolver = scientific_reasoner, method_composer, ambiguity_resolver
        self.catalog = template_registry or ScientificTemplateRegistry()
        self.max_methods, self.max_steps = max_methods, max_expanded_steps
        self.max_transforms, self.max_signal_nodes = max_feature_transforms, max_signal_nodes
        self.max_prompt_bytes = max_prompt_bytes

    def plan(
        self,
        *,
        objective: str,
        research_question: str,
        context: str,
        dataset: Any,
        dataset_id: str,
        feature_columns: list[str],
        target_column: str,
        timestamp_column: str,
        entity_column: str | None,
        registry: Any,
        artifact_descriptions: list[dict[str, Any]] | None = None,
        artifact_bindings: Mapping[str, Mapping[str, Any]] | None = None,
        memory_text: str = "",
        memory_reference_ids: set[str] | None = None,
        computational_budget: dict[str, Any] | None = None,
        compile_kwargs: dict[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> DecomposedPlanningResult:
        trace: dict[str, Any] = {"planning_mode": "decomposed_research_design", "stages": [], "model_invocations": 0}
        prompt_bytes = 0
        active = self.catalog.all()
        capabilities = self._capability_overview(active, registry)
        capabilities["enforced_experiment_complexity_limits"] = self._complexity_limits()
        dataset_variables = [{"name": str(c), "dtype": str(dataset[c].dtype)} for c in dataset.columns]
        date_bounds = None
        if timestamp_column in dataset.columns:
            parsed_dates = pd.to_datetime(dataset[timestamp_column], errors="coerce").dropna()
            if not parsed_dates.empty:
                date_bounds = {"start": parsed_dates.min().isoformat(), "end": parsed_dates.max().isoformat()}
        stage1_input = {
            "session_objective": objective, "current_research_question": research_question,
            "user_context": context, "dataset": {
                "id": dataset_id, "variables": dataset_variables, "date_boundaries": date_bounds,
                "feature_columns": feature_columns, "target": target_column,
                "time": timestamp_column, "entity": entity_column,
                "known_limitations": (dataset.attrs or {}).get("known_limitations", []),
            }, "relevant_evidence_and_artifacts": artifact_descriptions or [],
            "validated_session_memory": memory_text, "active_capability_overview": capabilities,
            "computational_budget": {**(computational_budget or {}), "enforced_limits": self._complexity_limits()},
        }
        s1_system = (
            "You are the scientific reasoning stage of a quantitative research planner. Address one focused, "
            "in-scope question. Propose the smallest informative investigation, state why, and provide concise "
            "ordered scientific actions. Respect available data/capabilities. Never invent missing prerequisites. "
            "Return unsupported or needs_prerequisite when execution is not scientifically justified. Do not name "
            "operations, executor ports, references, or AST schemas."
        )
        try:
            handoff, p1 = _schema_invoke(self.reasoner, ScientificHandoff, s1_system,
                                         json.dumps(stage1_input, ensure_ascii=False, sort_keys=True, default=str), config)
        except StructuredStageError as exc:
            trace["model_invocations"] += 1
            trace["stages"].append({"name": "scientific_reasoning", "prompt": exc.prompt,
                "output_summary": exc.raw_summary, "validation": "invalid", "error": str(exc)})
            raise DecomposedPlanningError(str(exc), classification="invalid_representation", trace=trace) from exc
        prompt_bytes += len(p1.encode("utf-8"))
        if prompt_bytes > self.max_prompt_bytes: raise DecomposedPlanningError("decomposed prompt budget exceeded", classification="invalid_representation", trace=trace)
        trace["model_invocations"] += 1
        trace["stages"].append({"name": "scientific_reasoning", "prompt": p1,
            "output": handoff.model_dump(mode="json"), "validation": "valid"})
        if handoff.status != "ready":
            trace["outcome"] = handoff.status
            raise DecomposedPlanningError(
                f"scientific reasoning ended with {handoff.status}: {handoff.unresolved_prerequisites}",
                classification="unclear_scientific_intent" if handoff.status == "needs_prerequisite" else "unsupported_capability",
                trace=trace)

        method_contracts = []
        for template in active:
            method_contracts.append({"id": template.key, "purpose": template.description,
                "family": template.family, "inputs": {k: {"type": p.structural_type, "role": p.semantic_role,
                    "accepted_roles": list(p.accepted_semantic_roles)} for k, p in template.input_ports.items()},
                "outputs": {k: {"type": p.structural_type, "role": p.semantic_role,
                    "accepted_roles": list(p.accepted_semantic_roles)} for k, p in template.output_ports.items()},
                "parameters": dict(template.parameter_schema.get("properties", {})),
                "required_parameters": list(template.parameter_schema.get("required", [])),
                "assumptions": list(template.assumptions)})
        artifact_summaries = [{k: item.get(k) for k in ("reference", "logical_name", "semantic_role", "structural_type", "columns", "target_identity", "prediction_horizon", "availability_status") if k in item}
                             for item in (artifact_descriptions or [])]
        step_records = [{"id": f"S{index + 1}", "description": step}
                        for index, step in enumerate(handoff.steps)]
        stage2_handoff = handoff.model_dump(mode="json")
        stage2_handoff["steps"] = step_records
        stage2_input = {"scientific_handoff": stage2_handoff,
            "method_contracts": method_contracts,
            "dataset_resources": self._dataset_resources(dataset, dataset_id, feature_columns,
                target_column, timestamp_column, entity_column),
            "feature_signal_capabilities": self._feature_signal_capabilities(),
            "available_artifacts": artifact_summaries}
        s2_system = (
            "Map the scientific actions to supported methods and create a minimal logical method graph. "
            "Use exact template IDs. Preserve scientific choices and mathematical formulas. Node IDs are local "
            "labels only; do not generate operation IDs, executor step IDs, $ref values, or canonical artifact "
            "reference strings. Use input bindings with kind dataset/signal/artifact/method_output; a method_output "
            "names a producer node and may omit output only when no meaningful output choice remains. Provide exact "
            "parameters and exact formulas when specified. Report unsupported requirements instead of substituting. "
            "For every scientific step ID, provide step_implementations listing the method IDs, transform references "
            "(transform:N), and/or signal names that implement it. Preserve every explicit formula and parameter "
            "constraint in the handoff exactly."
        )
        try:
            graph, p2 = _schema_invoke(self.composer, LogicalMethodGraph, s2_system,
                                       json.dumps(stage2_input, ensure_ascii=False, sort_keys=True, default=str), config)
        except StructuredStageError as exc:
            trace["model_invocations"] += 1
            trace["stages"].append({"name": "method_composition", "prompt": exc.prompt,
                "output_summary": exc.raw_summary, "validation": "invalid", "error": str(exc)})
            raise DecomposedPlanningError(str(exc), classification="invalid_representation", trace=trace) from exc
        prompt_bytes += len(p2.encode("utf-8"))
        if prompt_bytes > self.max_prompt_bytes: raise DecomposedPlanningError("decomposed prompt budget exceeded", classification="invalid_representation", trace=trace)
        trace["model_invocations"] += 1
        trace["stages"].append({"name": "method_composition", "prompt": p2,
            "output": graph.model_dump(mode="json"), "validation": "valid"})
        if graph.status != "ready":
            trace["outcome"] = graph.status
            raise DecomposedPlanningError(f"method graph ended with {graph.status}: {graph.unsupported_requirements}",
                classification="unsupported_capability", trace=trace)
        if len(graph.methods) > self.max_methods or len(graph.feature_transforms) > self.max_transforms:
            raise DecomposedPlanningError("logical graph exceeds configured method or feature-transform budget",
                classification="invalid_representation", trace=trace)

        self._validate_step_coverage(graph, handoff, trace)

        if graph.signals and any(node.template == "long_short_portfolio" for node in graph.methods):
            raise DecomposedPlanningError("generated SignalExpression cannot currently bind to the portfolio template; an existing panel signal column is required",
                classification="unsupported_capability", trace=trace)

        reserved_columns = {target_column, timestamp_column} | ({entity_column} if entity_column else set())
        decisions = self._resolve(graph, dataset, artifact_descriptions or {}, artifact_bindings or {}, handoff,
                                  reserved_columns=reserved_columns, dataset_id=dataset_id,
                                  dataset_fingerprint=(compile_kwargs or {}).get("dataset_fingerprint"))
        trace["deterministic_resolution"] = decisions["report"]
        self._validate_explicit_constraints(handoff, graph, trace)
        if decisions["unresolved"]:
            unresolved = decisions["unresolved"]
            stage3_system = (
                "Resolve only the listed scientifically meaningful decisions. Use the supplied scientific intent, "
                "candidate entities and constraints. Return exact candidate values, or cannot_resolve with a reason. "
                "Do not redesign the experiment, add methods, or provide a complete ResearchDesign."
            )
            stage3_input = {"question": handoff.question, "relevant_steps": handoff.steps,
                "unresolved_decisions": unresolved}
            try:
                resolution, p3 = _schema_invoke(self.resolver, ScientificDecisionResolution, stage3_system,
                                               json.dumps(stage3_input, ensure_ascii=False, sort_keys=True, default=str), config)
            except StructuredStageError as exc:
                trace["model_invocations"] += 1
                trace["stages"].append({"name": "conditional_scientific_resolution", "prompt": exc.prompt,
                    "output_summary": exc.raw_summary, "validation": "invalid", "error": str(exc)})
                trace["llm3"] = {"invoked": True, "reason": "unresolved scientific decision required conditional resolution"}
                raise DecomposedPlanningError(str(exc), classification="invalid_representation", trace=trace) from exc
            prompt_bytes += len(p3.encode("utf-8"))
            if prompt_bytes > self.max_prompt_bytes: raise DecomposedPlanningError("decomposed prompt budget exceeded", classification="invalid_representation", trace=trace)
            trace["model_invocations"] += 1
            trace["stages"].append({"name": "conditional_scientific_resolution", "prompt": p3,
                "output": resolution.model_dump(mode="json"), "validation": "valid"})
            if resolution.status != "resolved":
                raise DecomposedPlanningError(f"unresolved scientific decisions: {resolution.reason}",
                    classification="scientific_ambiguity", trace=trace)
            unresolved_ids = {item["id"] for item in unresolved}
            if set(resolution.choices) != unresolved_ids:
                raise DecomposedPlanningError("LLM 3 must resolve exactly the supplied decisions",
                    classification="invalid_representation", trace=trace)
            for decision in unresolved:
                key = decision["id"]
                selected = resolution.choices.get(key)
                if selected not in decision["candidates"]:
                    raise DecomposedPlanningError(f"LLM 3 choice for {key!r} is not an offered candidate",
                        classification="invalid_representation", trace=trace)
            decisions = self._resolve(graph, dataset, artifact_descriptions or {}, artifact_bindings or {}, handoff,
                                      choices=resolution.choices, reserved_columns=reserved_columns,
                                      dataset_id=dataset_id,
                                      dataset_fingerprint=(compile_kwargs or {}).get("dataset_fingerprint"))
            if decisions["unresolved"]:
                raise DecomposedPlanningError("scientific resolution left additional required decisions unresolved",
                    classification="scientific_ambiguity", trace=trace)
            trace["llm3"] = {"invoked": True, "reason": "scientifically meaningful graph binding/parameter choice remained ambiguous"}
        else:
            trace["llm3"] = {"invoked": False, "reason": "all required bindings and parameters were explicit or mechanically derivable"}

        signal_models: dict[str, Any] = {}
        available = set(map(str, dataset.columns)) | set(feature_columns)
        for transform in decisions["feature_transforms"]:
            parameters = transform["parameters"]
            if transform["template"] == "returns":
                periods = parameters.get("periods", [1, 2, 3, 5, 10])
                available.update({"return_1d", "log_return_1d"})
                if isinstance(periods, list): available.update(f"return_{n}d" for n in periods if type(n) is int)
            elif transform["template"] == "volume": available.add("volume_ratio")
            elif transform["template"] == "volatility":
                windows = parameters.get("windows", [5, 10, 20])
                if isinstance(windows, list):
                    for n in windows:
                        if type(n) is int:
                            available.update({f"rolling_volatility_{n}", f"rolling_variance_{n}", f"return_zscore_{n}"})
        if any(node.template == "liquidity_features" for node in graph.methods):
            available.update({"dollar_volume", "average_dollar_volume", "amihud_illiquidity", "rolling_amihud"})
        for item in graph.signals:
            try:
                signal_models[item.name] = translate_signal_formula(item.formula,
                    available_features=available, max_nodes=self.max_signal_nodes)
            except ExpressionTranslationError as exc:
                raise DecomposedPlanningError(str(exc), classification="invalid_representation", trace=trace) from exc
        analyses = []
        for method in graph.methods:
            template = self.catalog.get(method.template)
            resolved = decisions["inputs"].get(method.id, {})
            parameters = decisions["parameters"].get(method.id, dict(method.parameters))
            analyses.append(ResearchAnalysis(template=method.template, label=method.id,
                parameters=parameters, inputs=resolved))
        memory_refs = [ref for ref in handoff.evidence_references
                       if ref in (memory_reference_ids or set()) and re.fullmatch(r"M[1-9][0-9]*", ref)]
        if len(signal_models) == 1:
            signal_name, expression = next(iter(signal_models.items()))
            design_signal = None
            signal_definitions = {signal_name: expression}
        elif signal_models:
            design_signal, signal_definitions = None, signal_models
        else:
            design_signal, signal_definitions = None, {}
        try:
            design = ResearchDesign(question=handoff.question, hypothesis=handoff.hypothesis,
                signal=design_signal, signal_definitions=signal_definitions,
                feature_transforms=[ResearchFeatureTransform(template=x["template"], parameters=x["parameters"])
                                   for x in decisions["feature_transforms"]],
                memory_references=memory_refs, analyses=analyses, name=handoff.question[:157] if len(handoff.question)>157 else handoff.question)
        except Exception as exc:
            raise DecomposedPlanningError(f"canonical ResearchDesign validation failed: {exc}",
                classification="invalid_representation", trace=trace) from exc
        trace["final_research_design"] = design.model_dump(mode="json")
        trace["prompt_bytes_total"] = prompt_bytes
        try:
            compilation = compile_research_design(design, registry, dataset=dataset, dataset_id=dataset_id,
                feature_columns=feature_columns, target_column=target_column, timestamp_column=timestamp_column,
                entity_column=entity_column, template_registry=self.catalog,
                artifact_bindings=artifact_bindings, **(compile_kwargs or {}))
        except Exception as exc:
            raise DecomposedPlanningError(f"ResearchDesign compilation failed: {exc}",
                classification="invalid_representation", trace=trace) from exc
        if len(compilation.plan.steps) > self.max_steps:
            raise DecomposedPlanningError(f"compiled graph has {len(compilation.plan.steps)} steps; limit is {self.max_steps}",
                classification="invalid_representation", trace=trace)
        trace["compilation"] = {"status": "compiled", "selected_templates": list(compilation.selected_templates),
            "required_operations": list(compilation.required_operations), "expanded_step_count": len(compilation.plan.steps),
            "plan": compilation.plan.model_dump(mode="json")}
        return DecomposedPlanningResult(design, compilation, trace)

    def _complexity_limits(self) -> dict[str, int]:
        return {"method_nodes": self.max_methods, "feature_transforms": self.max_transforms,
                "expression_nodes_per_signal": self.max_signal_nodes, "expanded_execution_steps": self.max_steps,
                "cumulative_prompt_bytes": self.max_prompt_bytes}

    @staticmethod
    def _capability_overview(active: tuple[Any, ...], registry: Any) -> dict[str, Any]:
        methods = []
        for item in active:
            methods.append({"name": item.description, "scientific_family": item.family,
                "required_scientific_inputs": [{"role": port.semantic_role, "type": port.structural_type}
                    for port in item.input_ports.values()],
                "scientific_prerequisites": list(item.preconditions) + list(item.assumptions),
                "parameter_choices": dict(item.parameter_schema.get("properties", {})),
                "composition_outputs": [{"role": port.semantic_role, "type": port.structural_type}
                    for port in item.output_ports.values()]})
        registered = set(registry.names()) if callable(getattr(registry, "names", None)) else set()
        unavailable = []
        for item in active:
            absent = sorted(set(item.operation_ids) - registered)
            if absent:
                unavailable.append({"scientific_method": item.description,
                    "reason": "one or more trusted implementation capabilities are unavailable"})
        active_keys = {item.key for item in active}
        if "long_short_portfolio" not in active_keys:
            unavailable.append({"scientific_method": "Portfolio construction from a signal and return convention",
                "reason": "not exposed in the active scientific template catalog"})
        if "transaction_cost_analysis" not in active_keys:
            unavailable.append({"scientific_method": "Transaction-cost and net-return analysis",
                "reason": "not exposed in the active scientific template catalog"})
        return {"supported_methods": methods,
            "supported_feature_engineering": DecomposedScientificPlanner._feature_signal_capabilities(),
            "composition_restrictions": [
                "Operations compose only where declared scientific input/output roles and alignment contracts match.",
                "Temporal partitions cannot currently follow transformed panels because split-aware warmup is unsupported.",
                "Generated signal expressions cannot currently bind to the portfolio-construction template; it requires an existing panel signal column.",
                "Scientific artifacts from a different dataset identity/fingerprint cannot be joined in this planning mode."],
            "unavailable_capabilities": unavailable + [
                "No generic feature-selection or arbitrary Python transformation search.",
                "No generic model scoring, rolling-fold orchestration, or source-timestamp leakage audit."],
            "enforced_experiment_complexity_limits": {}}

    def _dataset_resources(self, dataset: Any, dataset_id: str, feature_columns: list[str],
                           target_column: str, timestamp_column: str,
                           entity_column: str | None) -> dict[str, Any]:
        parsed_dates = pd.to_datetime(dataset[timestamp_column], errors="coerce").dropna() if timestamp_column in dataset else pd.Series(dtype="datetime64[ns]")
        return {"dataset_id": dataset_id,
            "columns": [{"name": str(column), "dtype": str(dataset[column].dtype)} for column in dataset.columns],
            "declared_roles": {"features": list(feature_columns), "target": target_column,
                "timestamp": timestamp_column, "entity": entity_column},
            "date_boundaries": ({"start": parsed_dates.min().isoformat(), "end": parsed_dates.max().isoformat()}
                if not parsed_dates.empty else None),
            "known_limitations": (dataset.attrs or {}).get("known_limitations", [])}

    @staticmethod
    def _feature_signal_capabilities() -> dict[str, Any]:
        return {"transforms": {
            "returns": {"parameters": {"price_column": {"type": "existing numeric data column", "required": True},
                    "periods": {"type": "non-empty integer list [1,252]", "default": [1,2,3,5,10]},
                    "date_column": {"type": "existing timestamp column", "default": "session timestamp"},
                    "group_column": {"type": "existing entity column", "default": "session entity"}},
                "generated_features": ["return_1d", "log_return_1d", "return_{period}d for each period > 1"]},
            "volume": {"parameters": {"volume_column": {"type": "existing numeric data column", "default": "Volume"},
                    "window": {"type": "positive integer", "default": 20}, "volume_threshold": {"type": "positive number", "default": 1.5},
                    "exclude_current_from_average": {"type": "boolean", "default": False}},
                "generated_features": ["average_volume", "volume_ratio", "log_volume", "volume_zscore", "volume_regime"]},
            "volatility": {"parameters": {"return_column": {"type": "existing return column", "default": "log_return_1d"},
                    "windows": {"type": "non-empty unique integer list [2,252]", "default": [20]},
                    "annualize": {"type": "boolean", "default": True}, "periods_per_year": {"type": "positive integer", "default": 252},
                    "lag_state": {"type": "boolean", "default": False}},
                "generated_features": ["rolling_volatility_{window}", "rolling_variance_{window}", "return_zscore_{window}"]}},
            "signal_formula_syntax": {"features_and_constants": True, "unary": ["-", "+", "abs", "log", "rank", "zscore"],
                "binary": ["+", "-", "*", "/"], "rolling": {"functions": ["mean", "std", "sum", "min", "max"], "window_range": [2,252]},
                "limits": {"formula_characters": 500, "nodes": 64, "depth": 16}, "arbitrary_code": False}}

    @staticmethod
    def _validate_step_coverage(graph: LogicalMethodGraph, handoff: ScientificHandoff,
                                trace: dict[str, Any]) -> None:
        required = {f"S{index + 1}" for index, _ in enumerate(handoff.steps)}
        mapping = graph.step_implementations
        if set(mapping) != required:
            missing, extra = sorted(required - set(mapping)), sorted(set(mapping) - required)
            raise DecomposedPlanningError(f"scientific step mapping must cover each step exactly; missing={missing}, extra={extra}",
                classification="invalid_representation", trace=trace)
        methods = {f"method:{node.id}" for node in graph.methods}
        signals = {f"signal:{item.name}" for item in graph.signals}
        transforms = {f"transform:{index}" for index, _ in enumerate(graph.feature_transforms)}
        valid = methods | signals | transforms
        unmapped = [step_id for step_id, refs in mapping.items() if not refs or not set(refs).issubset(valid)]
        if unmapped:
            raise DecomposedPlanningError(f"scientific step mapping contains empty or unknown graph components: {unmapped}",
                classification="invalid_representation", trace=trace)
        trace["scientific_step_mapping"] = {step_id: list(refs) for step_id, refs in mapping.items()}

    @staticmethod
    def _validate_explicit_constraints(handoff: ScientificHandoff, graph: LogicalMethodGraph,
                                       trace: dict[str, Any]) -> None:
        actual_formulas = {item.formula for item in graph.signals}
        missing_formulas = [formula for formula in handoff.required_signal_formulas if formula not in actual_formulas]
        parameters = [value for node in graph.methods for value in node.parameters.items()]
        parameters += [value for item in graph.feature_transforms for value in item.parameters.items()]
        missing_parameters = [constraint.model_dump(mode="json") for constraint in handoff.required_parameters
            if (constraint.name, constraint.value) not in parameters]
        if missing_formulas or missing_parameters:
            raise DecomposedPlanningError(f"explicit scientific constraints were not preserved: formulas={missing_formulas}, parameters={missing_parameters}",
                classification="invalid_representation", trace=trace)
        trace["explicit_constraints"] = {"required_signal_formulas": list(handoff.required_signal_formulas),
            "required_parameters": [item.model_dump(mode="json") for item in handoff.required_parameters],
            "validation": "preserved"}

    def _resolve(self, graph: LogicalMethodGraph, dataset: Any,
                 artifact_descriptions: list[dict[str, Any]] | dict[str, Any],
                 artifact_bindings: Mapping[str, Mapping[str, Any]], handoff: ScientificHandoff,
                 choices: Mapping[str, str] | None = None,
                 reserved_columns: set[str] | None = None, dataset_id: str | None = None,
                 dataset_fingerprint: str | None = None) -> dict[str, Any]:
        choices = choices or {}
        nodes = {node.id: node for node in graph.methods}
        templates = {node.id: self.catalog.get(node.template) for node in graph.methods}
        inputs: dict[str, dict[str, str]] = {}
        params: dict[str, dict[str, Any]] = {}
        resolved_transforms: list[dict[str, Any]] = []
        unresolved: list[dict[str, Any]] = []
        report: list[dict[str, Any]] = []
        artifact_by_alias: dict[str, dict[str, Any]] = {}
        items = list(artifact_descriptions.values()) if isinstance(artifact_descriptions, dict) else artifact_descriptions
        for item in items:
            alias = item.get("reference")
            if isinstance(alias, str) and alias.startswith("@artifact:"):
                artifact_by_alias[alias.removeprefix("@artifact:")] = item
        for node in graph.methods:
            template = templates[node.id]
            unknown = set(node.inputs) - set(template.input_ports)
            if unknown:
                raise DecomposedPlanningError(f"{node.id} supplies undeclared ports: {sorted(unknown)}",
                    classification="invalid_representation")
            node_inputs: dict[str, str] = {}
            for port_name, port in template.input_ports.items():
                binding = node.inputs.get(port_name)
                if binding is None:
                    if port_name == "panel":
                        node_inputs[port_name] = "@features" if graph.feature_transforms else "@dataset"
                        report.append({"decision": f"{node.id}.{port_name}", "status": "resolved", "reason": "active session dataset is the compiler-bound panel"})
                        continue
                    if port_name == "signal" and len(graph.signals) == 1:
                        node_inputs[port_name] = f"@signal:{graph.signals[0].name}"
                        report.append({"decision": f"{node.id}.{port_name}", "status": "resolved", "reason": "the graph defines one signal and this method requires a signal"})
                        continue
                    raise DecomposedPlanningError(f"{node.id}.{port_name} has no scientifically selected input",
                        classification="missing_resource")
                if binding.kind == "dataset":
                    if binding.entity.casefold() not in {"active dataset", "session dataset", "dataset panel", "panel"} or port.structural_type != "dataframe":
                        raise DecomposedPlanningError(f"{node.id}.{port_name} dataset binding is not an explicit compatible panel", classification="invalid_representation")
                    node_inputs[port_name] = "@dataset"
                elif binding.kind == "signal":
                    name = binding.entity.removeprefix("@signal:")
                    if binding.entity == "@signal" and len(graph.signals) == 1:
                        name = graph.signals[0].name
                    if name not in {x.name for x in graph.signals}:
                        raise DecomposedPlanningError(f"signal entity {binding.entity!r} is unavailable", classification="missing_resource")
                    node_inputs[port_name] = f"@signal:{name}"
                elif binding.kind == "artifact":
                    alias = binding.artifact_alias
                    descriptor = artifact_by_alias.get(alias)
                    if descriptor is None or alias not in artifact_bindings:
                        raise DecomposedPlanningError(f"artifact {alias!r} is not an available invocation resource", classification="missing_resource")
                    artifact_record = artifact_bindings[alias]
                    if artifact_record.get("status") != "available":
                        raise DecomposedPlanningError(f"artifact {alias!r} is {artifact_record.get('status', 'unavailable')}", classification="missing_resource")
                    meta = artifact_bindings[alias].get("binding")
                    if meta is None or meta.structural_type != port.structural_type or not (meta.semantic_role == port.semantic_role or meta.semantic_role in port.accepted_semantic_roles):
                        raise DecomposedPlanningError(f"artifact {alias!r} is incompatible with {node.id}.{port_name}", classification="incompatible_resource")
                    if meta.dataset_id != dataset_id or (dataset_fingerprint and meta.dataset_fingerprint != dataset_fingerprint):
                        raise DecomposedPlanningError(f"artifact {alias!r} belongs to a different or unverified dataset; multi-dataset binding is unsupported",
                            classification="unsupported_capability")
                    node_inputs[port_name] = f"@artifact:{alias}"
                elif binding.kind == "method_output":
                    producer = binding.producer
                    if producer not in nodes:
                        raise DecomposedPlanningError(f"unknown producer method {producer!r}", classification="invalid_representation")
                    outputs = templates[producer].output_ports
                    output = binding.output
                    decision_id = f"{node.id}.{port_name}"
                    if output is None:
                        candidates = [name for name, contract in outputs.items() if contract.structural_type == port.structural_type and
                                      (contract.semantic_role == port.semantic_role or contract.semantic_role in port.accepted_semantic_roles or port.semantic_role in contract.accepted_semantic_roles)]
                        if len(candidates) == 1 and len(outputs) == 1:
                            output = candidates[0]
                            report.append({"decision": decision_id, "status": "resolved", "reason": "producer exposes one declared output"})
                        elif len(candidates) >= 1:
                            selected = choices.get(decision_id)
                            if selected is None:
                                unresolved.append({"id": decision_id, "kind": "producer_output", "question": f"Which scientific output of {producer} should feed {node.id}.{port_name}?",
                                    "intent": handoff.question, "candidates": [f"{producer}.{name}" for name in candidates], "constraints": {"expected_type": port.structural_type, "expected_role": port.semantic_role}})
                                continue
                            output = selected.removeprefix(f"{producer}.")
                            if output not in candidates: raise DecomposedPlanningError(f"selected output {selected!r} is incompatible", classification="invalid_representation")
                        else:
                            raise DecomposedPlanningError(f"{producer} has no output compatible with {node.id}.{port_name}", classification="incompatible_resource")
                    if output not in outputs:
                        raise DecomposedPlanningError(f"{producer} has no declared output {output!r}", classification="invalid_representation")
                    contract = outputs[output]
                    if contract.structural_type != port.structural_type or not (contract.semantic_role == port.semantic_role or contract.semantic_role in port.accepted_semantic_roles or port.semantic_role in contract.accepted_semantic_roles):
                        raise DecomposedPlanningError(f"{producer}.{output} is not compatible with {node.id}.{port_name}", classification="incompatible_resource")
                    node_inputs[port_name] = f"{producer}.{output}"
            inputs[node.id] = node_inputs
            node_params = dict(node.parameters)
            for key, value in list(node_params.items()):
                if key.endswith("_column") and isinstance(value, str) and value not in dataset.columns:
                    decision_id = f"{node.id}.parameters.{key}"
                    candidates = [str(column) for column in dataset.columns if str(column) not in (reserved_columns or set())
                                  and (key not in {"price_column", "volume_column", "return_column", "turnover_column"}
                                       or pd.api.types.is_numeric_dtype(dataset[column]))]
                    selected = choices.get(decision_id)
                    if selected is None:
                        unresolved.append({"id": decision_id, "kind": "dataset_column", "question": f"Which exact dataset column should supply {key}?",
                            "intent": handoff.question, "candidates": candidates,
                            "constraints": {"declared_parameter": key, "requested_description": value}})
                    elif selected not in candidates:
                        raise DecomposedPlanningError(f"selected field {selected!r} is not an offered dataset column", classification="invalid_representation")
                    else:
                        node_params[key] = selected
                elif key.endswith("_column") and not isinstance(value, str):
                    raise DecomposedPlanningError(f"{node.id}.{key} must be a column-name string", classification="invalid_representation")
            properties = template.parameter_schema.get("properties", {})
            for key, contract in properties.items():
                if key not in node_params and isinstance(contract, dict) and "default" in contract:
                    report.append({"decision": f"{node.id}.parameters.{key}", "status": "resolved",
                        "reason": "trusted declared default", "value": contract["default"]})
            params[node.id] = node_params
        for index, transform in enumerate(graph.feature_transforms):
            transform_params = dict(transform.parameters)
            for key, value in list(transform_params.items()):
                if key.endswith("_column") and isinstance(value, str) and value not in dataset.columns:
                    decision_id = f"features.{index}.{key}"
                    candidates = [str(column) for column in dataset.columns if str(column) not in (reserved_columns or set())
                                  and (key not in {"price_column", "volume_column", "return_column", "turnover_column"}
                                       or pd.api.types.is_numeric_dtype(dataset[column]))]
                    selected = choices.get(decision_id)
                    if selected is None:
                        unresolved.append({"id": decision_id, "kind": "dataset_column", "question": f"Which exact dataset column should supply feature-transform parameter {key}?",
                            "intent": handoff.question, "candidates": candidates,
                            "constraints": {"transform": transform.template, "parameter": key, "requested_description": value}})
                    elif selected not in candidates:
                        raise DecomposedPlanningError(f"selected feature field {selected!r} is not an offered dataset column", classification="invalid_representation")
                    else:
                        transform_params[key] = selected
            resolved_transforms.append({"template": transform.template, "parameters": transform_params})
        return {"inputs": inputs, "parameters": params, "feature_transforms": resolved_transforms,
                "unresolved": unresolved, "report": report}


__all__ = ["DecomposedPlanningError", "DecomposedPlanningResult", "DecomposedScientificPlanner"]
