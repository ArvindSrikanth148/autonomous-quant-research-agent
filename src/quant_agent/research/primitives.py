"""Primitive taxonomy backed by the live trusted Project 1/Project 2 registries."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from quant_agent.research.operation_registry import OperationDefinition


SupportLevel = Literal["supported", "partial", "unsupported"]


@dataclass(frozen=True)
class PrimitiveOperation:
    operation_id: str
    required_inputs: tuple[str, ...]
    optional_inputs: tuple[str, ...]
    output_keys: tuple[str, ...]
    input_types: tuple[tuple[str, str], ...]
    output_types: tuple[tuple[str, str], ...]
    constraints: str


@dataclass(frozen=True)
class ResearchPrimitive:
    primitive: str
    support: SupportLevel
    operations: tuple[PrimitiveOperation, ...]
    limitation: str | None = None


# Deliberately a capability taxonomy, not an adaptive planner. Every listed ID
# is resolved against a newly built live registry before it is returned.
_MAPPING: dict[str, tuple[SupportLevel, tuple[str, ...], str | None]] = {
    "OBSERVE": ("supported", (
        "p1.alpha.cross_sectional_ic", "p1.alpha.rank_ic", "p1.alpha.ic_statistics",
        "p1.conditional.state_ic", "p1.conditional.date_state_ic", "stats.cross_sectional_ic",
        "stats.subgroup_ic", "p1.portfolio.returns", "p1.risk.portfolio_volatility",
        "p1.risk.max_drawdown",
    ), None),
    "TRANSFORM": ("supported", (
        "signal.evaluate", "p1.features.returns", "p1.features.volatility",
        "p1.features.liquidity", "p1.features.volume", "p1.signals.reversal",
        "p1.conditional.signal_gate", "p1.conditional.scale_binary_state",
        "p1.conditional.scale_continuous_state", "p1.conditional.scale_clipped_state",
        "p1.data.clean_market_data", "p1.data.build_research_panel",
        "p1.data.apply_corporate_actions", "p1.alpha.future_returns",
    ), None),
    "COMPARE": ("supported", (
        "stats.correlation", "p1.conditional.compare_states", "p1.risk.factor_regression",
        "p1.falsification.subperiod_stability", "p1.falsification.universe_robustness",
    ), None),
    "MODEL": ("partial", ("model.fit_ridge", "model.predict_ridge"),
              "Only standardized linear Ridge with chronological alpha selection is implemented."),
    "TEST": ("supported", (
        "p1.alpha.ic_inference", "p1.conditional.state_difference_inference",
        "p1.conditional.interaction_inference", "p1.decay.ic_inference",
        "p1.decay.non_overlapping_ic_inference", "stats.permutation_test",
        "p1.falsification.placebo_permutation", "p1.risk.factor_hac_inference",
    ), None),
    "DISCOVER": ("unsupported", (),
                 "No registered operation proposes or searches for candidate hypotheses/signals; signal.evaluate only evaluates a supplied expression."),
    "EXPLAIN": ("partial", (
        "p1.risk.factor_regression", "p1.risk.factor_hac_inference",
        "p1.conditional.interaction", "p1.risk.factor_neutralization",
    ), "Statistical attribution is available; causal or natural-language explanation is not."),
    "VALIDATE": ("supported", (
        "p1.validation.oos_split", "p1.validation.oos_evaluation",
        "validation.temporal_split", "p1.falsification.parameter_robustness",
        "p1.falsification.regime_robustness", "p1.falsification.placebo_permutation",
        "p1.falsification.subperiod_stability", "p1.falsification.universe_robustness",
    ), None),
}


def _live_definitions() -> dict[str, OperationDefinition]:
    from quant_agent.adapters.project1_operations import build_composable_registry, project1_operation_catalog

    registry = build_composable_registry()
    definitions = {name: registry.get(name) for name in registry.names()}
    contract_metadata = {
        item["name"]: item for item in project1_operation_catalog()
    }
    for name, definition in definitions.items():
        metadata = contract_metadata.get(name)
        if metadata:
            caveats = "; ".join(metadata["caveats"])
            if caveats:
                definitions[name] = replace(
                    definition, description=f"{definition.description} Constraints: {caveats}"
                )
    return definitions


def list_research_primitives() -> tuple[ResearchPrimitive, ...]:
    """Return primitive mappings with inputs/outputs read from live contracts.

    A missing configured ID is treated as a catalog error, never silently omitted.
    """
    live = _live_definitions()
    result = []
    for primitive, (support, operation_ids, limitation) in _MAPPING.items():
        missing = set(operation_ids) - set(live)
        if missing:
            raise RuntimeError(f"Primitive {primitive} maps to unregistered operations: {sorted(missing)}")
        operations = tuple(
            PrimitiveOperation(
                operation_id=operation_id,
                required_inputs=tuple(sorted(definition.required_inputs)),
                optional_inputs=tuple(sorted(definition.optional_inputs)),
                output_keys=tuple(sorted(definition.output_keys)),
                input_types=tuple(sorted(definition.input_types.items())),
                output_types=tuple(sorted(definition.output_types.items())),
                constraints=definition.description,
            )
            for operation_id in operation_ids
            for definition in (live[operation_id],)
        )
        result.append(ResearchPrimitive(primitive, support, operations, limitation))
    return tuple(result)


def get_research_primitive(name: str) -> ResearchPrimitive:
    """Return one primitive taxonomy entry by its stable uppercase name."""
    normalized = name.strip().upper()
    for primitive in list_research_primitives():
        if primitive.primitive == normalized:
            return primitive
    raise KeyError(f"Unknown research primitive: {name!r}")


__all__ = ["PrimitiveOperation", "ResearchPrimitive", "get_research_primitive", "list_research_primitives"]
