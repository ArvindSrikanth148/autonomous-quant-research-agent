"""Auditable catalog of Project 1 capabilities and their known constraints.

This module describes verified source-level interfaces; it deliberately does not
import Project 1 into the Project 2 interpreter. Calls still cross the existing
subprocess bridge and must satisfy the underlying function's data contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Project1Capability:
    capability_id: str
    module: str
    function: str
    purpose: str
    required_columns: tuple[str, ...] = ()
    parameters: tuple[str, ...] = ()
    output_description: str = ""
    data_scope: Literal["panel", "time_series", "portfolio", "configuration_dependent"] = "panel"
    exposed_by_bridge: bool = False
    notes: str = ""


# Names and module paths below were inspected in the uploaded Project 1 src tree.
# `exposed_by_bridge=False` means available in Project 1 source, not yet callable
# through the current subprocess protocol without a dedicated bridge operation.
PROJECT1_CAPABILITIES: tuple[Project1Capability, ...] = (
    Project1Capability("ic.cross_sectional", "alpha_evaluation.ic", "calculate_cross_sectional_ic",
        "Cross-sectional signal/forward-return Pearson IC by date.", ("Date", "Symbol", "signal", "forward_return_1d"),
        ("signal_column", "return_column", "date_column", "min_observations"), "Daily IC series and summaries.",
        exposed_by_bridge=True, notes="Use the normalized-dataset bridge route for normalized columns."),
    Project1Capability("ic.rank", "alpha_evaluation.ic", "calculate_rank_ic",
        "Cross-sectional Spearman Rank IC by date.", ("Date", "Symbol", "signal", "forward_return_1d"),
        ("signal_column", "return_column", "date_column", "min_observations"), "Daily Rank IC series.",
        exposed_by_bridge=True, notes="Requires suitable cross-sectional observations."),
    Project1Capability("ic.inference", "alpha_evaluation.inference", "test_ic_significance",
        "Inference for an IC time series, including HAC-based uncertainty where configured.",
        ("daily_ic",), ("hac_bandwidth", "confidence_level"), "Test statistics and uncertainty.",
        notes="Exact call signature and options must be checked at the adapter boundary."),
    Project1Capability("conditional.state_ic", "conditional_analysis.state_analysis", "calculate_state_ic",
        "Evaluate signal-return relationships across state groups.", ("Date", "state", "signal", "forward_return_1d"),
        ("signal_column", "return_column", "state_column"), "State-level IC outputs.",
        notes="Requires a meaningful state column and adequate observations per state/date."),
    Project1Capability("conditional.interaction", "conditional_analysis.interaction_analysis", "calculate_daily_interaction_coefficients",
        "Estimate daily conditional interaction coefficients.", ("Date", "signal", "state", "forward_return_1d"),
        ("signal_column", "state_column", "return_column"), "Daily interaction coefficient series."),
    Project1Capability("conditional.signal_gate", "conditional_analysis.conditional_signal", "apply_state_gate",
        "Gate a baseline signal based on a defined state condition.", ("signal", "state"),
        ("signal_column", "state_column"), "Conditional signal column."),
    Project1Capability("decay.ic", "signal_decay.decay", "calculate_ic_decay",
        "Evaluate predictive association across forward horizons.", ("Date", "Symbol", "signal", "price"),
        ("signal_column", "price_column", "horizons"), "IC decay by horizon.",
        notes="Forward-return construction and horizon semantics must match the research design."),
    Project1Capability("falsification.parameter_robustness", "falsification.parameter_robustness", "run_parameter_robustness",
        "Assess whether results are stable across parameter choices.", ("Date", "Symbol", "signal", "forward_return_1d"),
        (), "Parameter robustness results.", notes="Inspect module-specific callable signature before wiring a bridge operation."),
    Project1Capability("falsification.placebo", "falsification.placebo_permutation", "run_placebo_permutation_test",
        "Compare observed performance with a placebo/permutation null.", ("Date", "Symbol", "signal", "forward_return_1d"),
        (), "Observed and null-distribution summaries.", notes="Project 1 placebo procedure has its own panel preparation and assumptions."),
    Project1Capability("falsification.regime", "falsification.regime_robustness", "run_regime_robustness",
        "Evaluate robustness across market regimes.", ("Date", "Symbol", "signal", "forward_return_1d"),
        (), "Regime-level robustness outputs."),
    Project1Capability("falsification.subperiod", "falsification.subperiod_stability", "run_subperiod_stability_analysis",
        "Assess stability across chronological subperiods.", ("Date", "Symbol", "signal", "forward_return_1d"),
        (), "Subperiod stability outputs."),
    Project1Capability("falsification.universe", "falsification.universe_robustness", "run_universe_robustness",
        "Assess robustness across supported investment universes.", ("Date", "Symbol", "signal", "forward_return_1d"),
        (), "Universe robustness outputs."),
    Project1Capability("validation.oos_split", "validation.oos", "chronological_oos_split",
        "Create and validate chronological out-of-sample separation.", ("Date",),
        (), "Discovery and OOS partitions.", notes="Never use final validation results to choose candidate signals."),
    Project1Capability("portfolio.costs", "costs.transaction_costs", "calculate_transaction_costs",
        "Estimate transaction-cost effects under configured assumptions.", ("portfolio weights", "prices or returns"),
        (), "Cost estimates.", data_scope="portfolio", notes="Not equivalent to a pure signal IC test."),
    Project1Capability("risk.factor_neutralization", "risk.factor_neutralization", "run_factor_neutralization",
        "Evaluate alpha after factor neutralization.", ("Date", "Symbol", "signal", "factor data"),
        (), "Factor-neutralized evaluation.", data_scope="portfolio", notes="Requires compatible factor returns/exposures."),
)


def list_project1_capabilities(*, exposed_only: bool = False) -> list[Project1Capability]:
    """Return capability metadata, optionally limited to bridge-exposed routes."""
    return [item for item in PROJECT1_CAPABILITIES if not exposed_only or item.exposed_by_bridge]


def get_project1_capability(capability_id: str) -> Project1Capability:
    """Return one capability by stable identifier or raise KeyError."""
    for item in PROJECT1_CAPABILITIES:
        if item.capability_id == capability_id:
            return item
    raise KeyError(f"Unknown Project 1 capability: {capability_id!r}")


def report_capability_gaps(
    required_operations: list[str] | tuple[str, ...],
    available_operations: list[str] | tuple[str, ...],
) -> list[dict[str, str]]:
    """Report exact requested operation IDs absent from a deployment allowlist.

    This deliberately does not infer operation requirements from free-form
    research prose. Callers provide the workflow's explicit required IDs.
    """
    available = set(available_operations)
    return [
        {
            "capability": operation,
            "reason": "No operation with this ID is registered in the current executor.",
        }
        for operation in dict.fromkeys(required_operations)
        if operation not in available
    ]
