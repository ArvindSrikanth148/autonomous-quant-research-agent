from __future__ import annotations

import pandas as pd
import pytest
from project1_bridge import OPERATION_CATALOGUE

from quant_agent.adapters.project1_operations import (
    CONTRACTS,
    build_composable_registry,
    project1_operation_catalog,
    validate_contract_signatures,
)

LEGACY_PROJECT1_OPERATIONS = {
    "p1.alpha.cross_sectional_ic",
    "p1.alpha.rank_ic",
    "p1.alpha.ic_inference",
    "p1.decay.ic",
    "p1.conditional.state_ic",
    "p1.conditional.interaction",
    "p1.conditional.signal_gate",
    "p1.falsification.parameter_robustness",
    "p1.falsification.placebo_permutation",
    "p1.falsification.regime_robustness",
    "p1.falsification.subperiod_stability",
    "p1.falsification.universe_robustness",
    "p1.validation.oos_split",
    "p1.validation.oos_evaluation",
    "p1.portfolio.build_equal_weight_long_short",
    "p1.portfolio.calculate_turnover",
    "p1.costs.transaction_costs",
    "p1.costs.net_returns",
    "p1.costs.break_even_cost",
    "p1.risk.factor_regression",
    "p1.risk.factor_hac_inference",
    "p1.risk.portfolio_volatility",
    "p1.risk.max_drawdown",
    "p1.risk.sortino",
    "p1.risk.market_beta",
    "p1.risk.factor_neutralization",
}


def panel() -> pd.DataFrame:
    rows = []
    for d in pd.date_range("2024-01-01", periods=8, freq="D"):
        for i in range(8):
            rows.append(
                {
                    "Date": d,
                    "Symbol": f"S{i}",
                    "signal": float(i),
                    "forward_return_1d": float(i - 3.5) / 100,
                    "Close_adjusted": 100.0 + i + (d.day * (i + 1) / 10),
                    "state": "high" if i >= 4 else "low",
                }
            )
    return pd.DataFrame(rows)


def test_every_declared_project1_target_exists_and_contract_matches_signature():
    signatures = validate_contract_signatures()
    assert len(signatures) == len(CONTRACTS) == 59
    assert all("(" in signature for signature in signatures.values())


def test_required_callable_parameters_are_required_plan_inputs():
    definition = build_composable_registry().get("p1.alpha.ic_inference")
    assert definition.required_inputs == {"daily_ic", "bandwidth"}
    with pytest.raises(ValueError, match="missing inputs.*bandwidth"):
        definition.validate_inputs({"daily_ic": pd.Series([0.1, 0.2])})


def test_contract_optional_parameters_remain_available_when_target_accepts_kwargs():
    definition = build_composable_registry().get("p1.falsification.parameter_robustness")
    assert {"lookbacks", "holding_horizons", "n_quantiles", "cost_rates_bps"}.issubset(
        definition.optional_inputs
    )


def test_registry_exposes_dataframe_input_and_output_contracts_for_panel_operations():
    registry = build_composable_registry()
    feature_returns = registry.get("p1.features.returns")

    assert feature_returns.input_types["panel"] == "dataframe"
    assert feature_returns.output_types["data"] == "dataframe"
    assert registry.get("p1.alpha.cross_sectional_ic").input_types["panel"] == "dataframe"
    split_output_types = registry.get("p1.validation.oos_split").output_types
    assert {"result_1": split_output_types["result_1"],
            "result_2": split_output_types["result_2"]} == {
        "result_1": "dataframe", "result_2": "dataframe"
    }
    assert split_output_types["operation"] == "scalar"
    assert split_output_types["project1_function"] == "scalar"


def test_all_operations_are_registered_with_namespaced_unique_names():
    registry = build_composable_registry()
    names = registry.names()
    assert len(names) == len(set(names))
    assert all(name.startswith("p1.") for name in names if name.startswith("p1."))
    assert len([name for name in names if name.startswith("p1.")]) == len(CONTRACTS)
    assert LEGACY_PROJECT1_OPERATIONS.issubset(names)
    assert {
        "p1.alpha.future_returns",
        "p1.decay.forward_returns",
        "p1.features.returns",
        "p1.features.volatility",
        "p1.features.liquidity",
        "p1.features.volume",
    }.issubset(names)


def test_cross_sectional_ic_calls_project1_and_returns_named_outputs():
    registry = build_composable_registry()
    result = registry.get("p1.alpha.cross_sectional_ic").handler(
        None,
        {
            "panel": panel(),
            "signal_column": "signal",
            "return_column": "forward_return_1d",
            "date_column": "Date",
            "min_observations": 3,
        },
    )
    assert result["operation"] == "p1.alpha.cross_sectional_ic"
    assert "data" in result
    assert isinstance(result["data"], pd.DataFrame)


def test_ic_inference_accepts_series_and_preserves_project1_result():
    registry = build_composable_registry()
    series = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01, 0.015, -0.005, 0.02] * 5)
    result = registry.get("p1.alpha.ic_inference").handler(
        None, {"daily_ic": series, "bandwidth": 3, "confidence_level": 0.95}
    )
    assert result["operation"] == "p1.alpha.ic_inference"
    assert "mean_ic" in result
    assert "hac_two_sided_p_value" in result
    assert "confidence_interval_low" in result
    assert "confidence_interval_high" in result
    assert "effective_sample_size" in result


def test_missing_required_input_is_rejected_before_execution():
    registry = build_composable_registry()
    with pytest.raises(ValueError, match="missing inputs"):
        registry.validate_inputs("p1.alpha.cross_sectional_ic", {"panel": panel()})


def test_unknown_input_is_rejected_by_registry():
    registry = build_composable_registry()
    with pytest.raises(ValueError, match="unsupported inputs"):
        registry.validate_inputs(
            "p1.alpha.cross_sectional_ic",
            {
                "panel": panel(),
                "signal_column": "signal",
                "return_column": "forward_return_1d",
                "surprise_parameter": True,
            },
        )


def test_catalog_has_documented_data_inputs_and_caveats():
    catalog = project1_operation_catalog()
    assert len(catalog) == len(CONTRACTS)
    assert all(item["name"] and item["target"] and item["data_input"] for item in catalog)
    by_name = {item["name"]: item for item in catalog}
    assert all(by_name[name]["output_keys"] for name in LEGACY_PROJECT1_OPERATIONS)
    assert by_name["p1.alpha.cross_sectional_ic"]["required_inputs"] == [
        "panel",
        "return_column",
        "signal_column",
    ]
    assert by_name["p1.features.returns"]["output_keys"] == [
        "operation",
        "project1_function",
        "data",
        "row_count",
        "columns",
    ]


def test_bridge_catalogue_is_accounted_for_by_direct_contracts_or_explicit_grouping():
    """Guard the 61-route bridge inventory against silent executor-plan gaps."""
    registry = build_composable_registry()
    direct_targets = {
        f"src.{contract.module.removeprefix('src.')}.{contract.function}": contract.name
        for contract in CONTRACTS
    }
    # These routes are deliberately represented by a higher-level callable or alias.
    grouped_or_alias_routes = {
        "inference.confidence_interval",
        "inference.hac_standard_error",
        "inference.effective_sample_size",
        "decay.cumulative_forward_returns",
        "data.apply_corporate_actions",
    }
    assert len(OPERATION_CATALOGUE) == 61
    assert len(CONTRACTS) == 59
    unaccounted = []
    for operation_id, route in OPERATION_CATALOGUE.items():
        target = f"src.{route.module.removeprefix('src.')}.{route.function}"
        if target not in direct_targets and operation_id not in grouped_or_alias_routes:
            unaccounted.append((operation_id, target))
    assert unaccounted == []
    assert len(direct_targets) == 59
    assert grouped_or_alias_routes.issubset(OPERATION_CATALOGUE)
    # The corporate-action entry accepts safe mapping records, not arbitrary objects.
    assert registry.get("p1.data.apply_corporate_actions").required_inputs == {"prices", "actions"}
