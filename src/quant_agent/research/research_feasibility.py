"""Conservative deterministic feasibility assessment for scientific follow-up ideas."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from quant_agent.research.capability_discovery import search_capabilities
from quant_agent.research.intent_compiler import CompilerContext
from quant_agent.research.operation_registry import OperationRegistry


FeasibilityStatus = Literal["FEASIBLE", "POTENTIALLY_FEASIBLE", "INFEASIBLE", "UNSUPPORTED"]


@dataclass(frozen=True)
class FeasibilityAssessment:
    status: FeasibilityStatus
    confirmed_facts: tuple[str, ...] = ()
    missing_prerequisites: tuple[str, ...] = ()
    capability_candidates: tuple[str, ...] = ()
    contract_requirements: tuple[dict[str, Any], ...] = ()
    limitations: tuple[str, ...] = ()
    remaining_budget: int | None = None
    prior_question_matches: tuple[str, ...] = ()

    def model_dump(self) -> dict[str, Any]:
        return {
            "status": self.status, "confirmed_facts": list(self.confirmed_facts),
            "missing_prerequisites": list(self.missing_prerequisites),
            "capability_candidates": list(self.capability_candidates),
            "contract_requirements": [dict(item) for item in self.contract_requirements],
            "limitations": list(self.limitations), "remaining_budget": self.remaining_budget,
            "prior_question_matches": list(self.prior_question_matches),
        }


def assess_research_feasibility(
    *, research_question: str, context: CompilerContext,
    registry: OperationRegistry, required_data: list[str] | None = None,
    required_capabilities: list[str] | None = None,
    remaining_budget: int | None = None,
    completed_experiments: list[Any] | None = None,
) -> FeasibilityAssessment:
    """Assess declared prerequisites; lexical operation matches remain suggestions only."""
    columns = set(str(name) for name in context.dataset.columns)
    resource_names = set(context.resource_names())
    missing = [f"dataset column/resource {name!r} is not available"
               for name in (required_data or []) if name not in columns | resource_names]
    candidates: list[str] = []
    unsupported: list[str] = []
    for requested in required_capabilities or []:
        if requested in set(registry.names()):
            candidates.append(requested)
            continue
        if "." in requested:
            unsupported.append(requested)
            continue
        found = search_capabilities(registry, f"{research_question} {requested}", limit=4)["operations"]
        if found:
            candidates.extend(item["id"] for item in found)
        else:
            unsupported.append(requested)
    candidates = list(dict.fromkeys(candidates))
    facts = [f"dataset contains {len(columns)} columns", f"{len(registry.names())} trusted operations are registered"]
    if remaining_budget is not None:
        facts.append(f"remaining execution budget is {remaining_budget}")
    if unsupported:
        status: FeasibilityStatus = "UNSUPPORTED"
        missing.extend(f"no registered capability candidate found for {item!r}" for item in unsupported)
    elif any(item not in columns | resource_names for item in (required_data or [])):
        status = "INFEASIBLE"
    elif required_capabilities:
        status = "POTENTIALLY_FEASIBLE"
        missing.append("operation compatibility and exact source wiring require intent-level verification")
    else:
        # A high-level question with no exact port specification is not rejected.
        results = search_capabilities(registry, research_question, limit=5)["operations"]
        candidates.extend(item["id"] for item in results)
        status = "POTENTIALLY_FEASIBLE"
        missing.append(
            "scientific capability relevance is only a retrieval hint; choose and verify a method"
            if candidates else
            "no lexical capability candidates surfaced; broader discovery may still find a suitable registered method"
        )
    if remaining_budget is not None and remaining_budget < 1:
        status = "INFEASIBLE"
        missing.append("no execution budget remains")
    contract_requirements = []
    for operation_id in candidates:
        definition = registry.get(operation_id)
        for input_name, contract in sorted(definition.input_contracts.items()):
            if (contract.require_runtime_confirmation or contract.lineage != type(contract.lineage)()
                    or contract.temporal != type(contract.temporal)()):
                contract_requirements.append({
                    "operation_id": operation_id, "input": input_name,
                    "required_runtime_confirmation": contract.require_runtime_confirmation,
                    "lineage": {name: getattr(contract.lineage, name)
                                for name in contract.lineage.__dataclass_fields__
                                if getattr(contract.lineage, name) not in (None, False, (), "")},
                    "temporal": {name: getattr(contract.temporal, name)
                                 for name in contract.temporal.__dataclass_fields__
                                 if getattr(contract.temporal, name) not in (None, False, (), "")},
                })
    normalized_question = " ".join(research_question.casefold().split())
    prior_matches = tuple(
        str(getattr(experiment, "objective", ""))
        for experiment in (completed_experiments or [])
        if normalized_question and normalized_question in " ".join(str(getattr(experiment, "objective", "")).casefold().split())
    )
    return FeasibilityAssessment(
        status=status, confirmed_facts=tuple(facts),
        missing_prerequisites=tuple(dict.fromkeys(missing)),
        capability_candidates=tuple(dict.fromkeys(candidates)),
        contract_requirements=tuple(contract_requirements),
        limitations=("No operation handler was executed; feasibility is not scientific validity.",),
        remaining_budget=remaining_budget,
        prior_question_matches=prior_matches,
    )


__all__ = ["FeasibilityAssessment", "assess_research_feasibility"]
