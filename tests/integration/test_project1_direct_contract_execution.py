"""Real-call smoke coverage for every direct Project 1 executor contract.

The handlers below import and call the vendored Project 1 functions in process.
Independent numerical expectations live in the operation-specific unit tests.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import pytest

from quant_agent.adapters.project1_operations import (
    CONTRACTS,
    build_composable_registry,
    make_handler,
    validate_contract_signatures,
)
from scripts.verify_project1_operations import (
    _guess_required_param,
    _make_input,
    _make_panel,
    _make_series,
)


@pytest.fixture(scope="module")
def smoke_panel() -> pd.DataFrame:
    panel = _make_panel()
    return panel.loc[
        panel["Date"] < panel["Date"].min() + pd.Timedelta(days=30)
    ].reset_index(drop=True)


def _inputs_for(contract: Any, panel: pd.DataFrame) -> dict[str, Any]:
    inputs: dict[str, Any] = {
        contract.data_input: _make_input(contract.data_input, panel)
    }
    series_inputs = {
        "ic_a", "ic_b", "daily_ic", "ic_series", "turnover", "gross_returns",
        "incremental_returns", "returns", "portfolio_returns", "benchmark_returns",
    }
    frame_inputs = {
        "membership", "factor_returns", "usable_events", "oos_df",
        "development_df", "state_summary", "date_state_ic",
    }
    for name in contract.required_parameters:
        if name in series_inputs:
            inputs[name] = _make_input(name, panel) if name == "turnover" else _make_series(name)
        elif name in frame_inputs:
            inputs[name] = _make_input(name, panel)
        elif name == "actions":
            inputs[name] = [{
                "symbol": "SYM00", "ex_date": "2020-01-15",
                "action_type": "dividend", "cash_amount": 0.5,
            }]
        elif name == "state_a":
            inputs[name] = 1.0
        elif name == "state_b":
            inputs[name] = 0.0
        elif name == "split_date":
            inputs[name] = pd.Timestamp("2020-01-17")
        else:
            inputs[name] = _guess_required_param(name, contract.name, panel)

    if contract.name == "p1.conditional.state_difference_from_daily_ic":
        # The shared smoke panel uses one state value per date. For this contract,
        # construct two cross-sectional states on every date so paired inference
        # has actual common observations to compare.
        state_panel = panel.copy()
        state_panel["state"] = state_panel["Symbol"].str[-2:].astype(int) % 2
        producer = next(c for c in CONTRACTS if c.name == "p1.conditional.date_state_ic")
        produced = make_handler(producer)(None, {
            "panel": state_panel,
            "signal_column": "signal",
            "future_return_column": "forward_return_1d",
            "state_column": "state",
        })
        inputs.update(
            daily_state_ic=produced["data"], state_a=1.0, state_b=0.0
        )
    elif contract.name == "p1.alpha.ic_inference":
        inputs.update(daily_ic=_make_series("IC"), bandwidth=3)

    if contract.name == "p1.falsification.parameter_robustness":
        inputs.update(
            lookbacks=(1,), holding_horizons=(1,), baseline_lookback=1,
            baseline_horizon=1, n_quantiles=2, cost_rates_bps=(5,),
        )
    elif contract.name == "p1.falsification.placebo_permutation":
        inputs.update(n_permutations=100, n_quantiles=2)
    elif contract.name in {
        "p1.falsification.regime_robustness",
        "p1.falsification.universe_robustness",
    }:
        inputs["universe_name"] = "NIFTY 100"
    elif contract.name == "p1.falsification.subperiod_stability":
        inputs["n_quantiles"] = 2

    if contract.name == "p1.validation.oos_evaluation":
        inputs.update(
            development_df=panel.loc[panel["Date"] < "2020-01-17"].copy(),
            oos_df=panel.loc[panel["Date"] >= "2020-01-17"].copy(),
            n_quantiles=2,
        )
    elif contract.name == "p1.data.build_adjusted_research_panel":
        inputs["usable_events"] = _make_input("usable_events", panel)
        inputs["panel"] = inputs["panel"].drop(
            columns=[
                "Open_adjusted", "High_adjusted", "Low_adjusted",
                "Close_adjusted", "adjustment_factor",
            ],
            errors="ignore",
        )
    elif contract.name == "p1.data.build_research_panel":
        inputs["nse_panel"] = inputs["nse_panel"].drop(
            columns=["EffectiveFrom", "EffectiveTo"], errors="ignore"
        )
    elif contract.name == "p1.data.build_nifty50_panel":
        inputs["membership"] = _make_input("membership", panel)

    if contract.name in {"p1.risk.factor_regression", "p1.risk.factor_hac_inference"}:
        dates = pd.Index(sorted(panel["Date"].unique()), name="Date")
        inputs["portfolio_returns"] = pd.Series(
            panel.groupby("Date")["forward_return"].mean().to_numpy(), index=dates
        )
        inputs["factor_returns"] = (
            _make_input("factor_returns", panel)
            .set_index("Date")[["MKT", "SMB", "HML", "RF"]]
        )
    elif contract.name in {"p1.risk.market_beta", "p1.risk.jensens_alpha"}:
        dates = pd.Index(sorted(panel["Date"].unique()), name="Date")
        inputs["portfolio_returns"] = pd.Series(
            panel.groupby("Date")["forward_return"].mean().to_numpy(), index=dates
        )
        inputs["benchmark_returns"] = pd.Series(
            panel.groupby("Date")["market_return"].mean().to_numpy(), index=dates
        )
    elif contract.name == "p1.risk.factor_neutralization":
        inputs.update(include_momentum=False, include_size=False, include_value=False)
    elif contract.name == "p1.portfolio.returns":
        inputs["weights"] = panel[
            ["Date", "Symbol", "weight", "forward_return_1d"]
        ].copy()

    return inputs


@pytest.mark.parametrize("contract", CONTRACTS, ids=lambda c: c.name)
def test_direct_contract_registers_and_calls_real_project1_function(
    contract: Any, smoke_panel: pd.DataFrame
) -> None:
    registry = build_composable_registry(include_builtin=False)
    definition = registry.get(contract.name)
    assert definition.output_keys
    inputs = _inputs_for(contract, smoke_panel)
    registry.validate_inputs(contract.name, inputs)
    missing_data = dict(inputs)
    missing_data.pop(contract.data_input)
    with pytest.raises(ValueError, match="missing inputs"):
        registry.validate_inputs(contract.name, missing_data)
    unsupported = {**inputs, "audit_unrecognized_input": True}
    with pytest.raises(ValueError, match="unsupported inputs"):
        registry.validate_inputs(contract.name, unsupported)

    result = definition.handler(None, inputs)

    assert isinstance(result, Mapping)
    assert result["operation"] == contract.name
    assert result["project1_function"]
    assert len(result) > 2
    if contract.output_kind == "dataframe":
        assert isinstance(result.get("data"), pd.DataFrame)
        assert {"data", "row_count", "columns"}.issubset(result)
    elif contract.output_kind == "series":
        assert isinstance(result.get("series"), pd.Series)
        assert {"series", "count", "name"}.issubset(result)
    elif contract.output_kind == "tuple":
        assert "result_1" in result
    elif contract.output_kind == "scalar_or_mapping":
        assert "value" in result or any(k not in {"operation", "project1_function"} for k in result)


def test_contract_signature_audit_covers_all_registered_operations() -> None:
    assert len(validate_contract_signatures()) == 59
