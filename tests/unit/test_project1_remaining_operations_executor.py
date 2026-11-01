from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_agent.adapters.project1_operations import build_composable_registry


def invoke(name: str, data_key: str, data: object, **kwargs: object) -> dict:
    return build_composable_registry().get(name).handler(
        None, {data_key: data, **kwargs}
    )


def test_ic_summaries_are_registered_and_match_independent_statistics() -> None:
    series = pd.Series([0.1, 0.2, 0.3])
    expected = {
        "mean_ic": 0.2,
        "std_ic": 0.1,
        "n_observations": 3.0,
        "standard_error": 0.1 / np.sqrt(3),
    }
    by_series = invoke("p1.alpha.summarize_ic", "ic_series", series)
    by_frame = invoke(
        "p1.alpha.ic_statistics", "ic_df", pd.DataFrame({"IC": series})
    )
    for key, value in expected.items():
        assert by_series[key] == pytest.approx(value)
        assert by_frame[key] == pytest.approx(value)


def test_reversal_operations_construct_only_lagged_signal_columns() -> None:
    panel = pd.DataFrame({
        "Date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
        "Symbol": ["A", "A"],
        "return_1d": [0.02, -0.03],
        "return_2d": [0.05, -0.01],
    })
    single = invoke(
        "p1.signals.reversal", "panel", panel,
        return_column="return_1d", signal_column="rev1",
    )["data"]
    multiple = invoke(
        "p1.signals.add_reversal_features", "panel", panel,
        lookback_periods=(1, 2),
    )["data"]
    assert single["rev1"].tolist() == pytest.approx([-0.02, 0.03])
    assert multiple["reversal_1d"].tolist() == pytest.approx([-0.02, 0.03])
    assert multiple["reversal_2d"].tolist() == pytest.approx([-0.05, 0.01])


def test_conditional_transformations_and_descriptive_state_summary() -> None:
    panel = pd.DataFrame({
        "Date": pd.to_datetime(["2025-01-01"] * 4),
        "Symbol": list("ABCD"),
        "signal": [2.0, 2.0, 2.0, 2.0],
        "state": [0.0, 1.0, 2.0, 3.0],
    })
    binary_panel = panel.assign(binary=[0, 1, 0, 1])
    binary = invoke(
        "p1.conditional.scale_binary_state", "panel", binary_panel,
        signal_column="signal", state_column="binary",
        low_state_multiplier=0.5, high_state_multiplier=2.0,
    )["data"]
    continuous = invoke(
        "p1.conditional.scale_continuous_state", "panel", panel,
        signal_column="signal", state_column="state", state_coefficient=0.5,
    )["data"]
    clipped = invoke(
        "p1.conditional.scale_clipped_state", "panel", panel,
        signal_column="signal", state_column="state", state_coefficient=0.5,
        minimum_multiplier=0.25, maximum_multiplier=1.5,
    )["data"]
    winsorized = invoke(
        "p1.conditional.winsorize_state", "panel", panel,
        state_column="state", lower_quantile=0.25, upper_quantile=0.75,
    )["data"]
    standardized = invoke(
        "p1.conditional.standardize_state", "panel", panel,
        state_column="state",
    )["data"]
    assert binary["conditional_signal"].tolist() == [1.0, 4.0, 1.0, 4.0]
    assert continuous["conditional_signal"].tolist() == [2.0, 3.0, 4.0, 5.0]
    assert clipped["conditional_signal"].tolist() == [2.0, 3.0, 3.0, 3.0]
    assert winsorized["state"].tolist() == [0.75, 1.0, 2.0, 2.25]
    np.testing.assert_allclose(
        standardized["state_zscore"],
        np.array([-1.5, -0.5, 0.5, 1.5]) / np.sqrt(5 / 3),
    )

    daily = pd.DataFrame({"Date": [1, 2, 1, 2], "state": [0, 0, 1, 1], "ic": [0.1, 0.3, -0.1, 0.1]})
    summary = invoke("p1.conditional.summarize_states", "date_state_ic", daily)["data"]
    comparison = invoke("p1.conditional.compare_states", "state_summary", summary)["data"]
    by_state = summary.set_index("state")
    assert by_state.loc[0, "mean_ic"] == pytest.approx(0.2)
    assert by_state.loc[1, "mean_ic"] == pytest.approx(0.0)
    assert comparison.iloc[0]["mean_ic_difference"] == pytest.approx(0.2)


def test_cost_summary_and_jensens_alpha_are_available_as_executor_steps() -> None:
    turnover = pd.Series([0.5, 1.0, 1.5])
    costs = invoke(
        "p1.costs.summarize", "turnover", turnover,
        cost_rate=0.01, periods_per_year=2,
    )
    assert costs["mean_daily_cost"] == pytest.approx(0.01)
    assert costs["annualized_cost"] == pytest.approx(0.02)
    benchmark = pd.Series([0.01, 0.02, 0.03])
    portfolio = 0.01 + 2.0 * benchmark
    alpha = invoke(
        "p1.risk.jensens_alpha", "portfolio_returns", portfolio,
        benchmark_returns=benchmark, periods_per_year=252,
    )
    assert alpha["value"] == pytest.approx(2.52)


def test_data_cleaning_and_point_in_time_panel_builders_are_registered() -> None:
    nse = pd.DataFrame({
        "Date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
        "Symbol": [" a ", "A"], "Open": [10.0, 11.0], "High": [11.0, 12.0],
        "Low": [9.0, 10.0], "Close": [10.0, 11.0], "Volume": [100, 110],
        "Turnover": [1000.0, 1210.0], "Series": [" EQ ", "EQ"],
    })
    cleaned = invoke(
        "p1.data.clean_market_data", "panel", nse,
        require_series_eq=True,
    )["data"]
    membership = pd.DataFrame({
        "Symbol": ["A"],
        "EffectiveFrom": [pd.Timestamp("2025-01-01")],
        "EffectiveTo": [pd.Timestamp("2025-01-02")],
    })
    built = invoke(
        "p1.data.build_research_panel", "nse_panel", cleaned,
        membership=membership, start_date="2025-01-01", end_date="2025-01-02",
    )["data"]
    assert cleaned["Symbol"].tolist() == ["A", "A"]
    assert len(built) == 2
    assert set(built["Symbol"]) == {"A"}


def test_corporate_action_mapping_wrapper_preserves_source_adjustment_rules() -> None:
    prices = pd.DataFrame({
        "Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
        "Open": [100.0, 50.0, 51.0], "High": [100.0, 50.0, 51.0],
        "Low": [100.0, 50.0, 51.0], "Close": [100.0, 50.0, 51.0],
    })
    adjusted = invoke(
        "p1.data.apply_corporate_actions", "prices", prices,
        actions=[{
            "symbol": "A", "ex_date": "2025-01-02", "action_type": "split",
            "old_shares": 1.0, "new_shares": 2.0,
        }],
    )["data"]
    assert adjusted["Close_adjusted"].tolist() == pytest.approx([50.0, 50.0, 51.0])


def test_corporate_action_wrapper_rejects_malformed_records() -> None:
    prices = pd.DataFrame({"Date": [pd.Timestamp("2025-01-01")], "Close": [10.0]})
    with pytest.raises(ValueError, match="missing keys"):
        invoke("p1.data.apply_corporate_actions", "prices", prices,
               actions=[{"symbol": "A", "action_type": "split"}])
    with pytest.raises(ValueError, match="unsupported keys"):
        invoke("p1.data.apply_corporate_actions", "prices", prices,
               actions=[{"symbol": "A", "ex_date": "2025-01-01",
                         "action_type": "split", "untrusted": True}])
    with pytest.raises(ValueError):
        invoke("p1.data.apply_corporate_actions", "prices", prices,
               actions=[{"symbol": "A", "ex_date": "2025-01-01",
                         "action_type": "not-a-supported-action"}])


def test_adjusted_and_nifty50_panel_contracts_return_stable_results() -> None:
    dates = pd.date_range("2025-01-01", periods=3)
    panel = pd.DataFrame({
        "Date": dates, "Symbol": ["A"] * 3,
        "Open": [100.0, 50.0, 51.0], "High": [100.0, 50.0, 51.0],
        "Low": [100.0, 50.0, 51.0], "Close": [100.0, 50.0, 51.0],
        "Volume": [10, 10, 10], "Turnover": [1000.0, 500.0, 510.0],
    })
    events = pd.DataFrame({
        "Symbol": ["A"], "ExDate": [dates[1]], "action_type": ["split"],
        "old_shares": [1.0], "new_shares": [2.0],
    })
    adjusted = invoke(
        "p1.data.build_adjusted_research_panel", "panel", panel,
        usable_events=events,
    )
    adjusted_panel = adjusted["result_1"]
    assert adjusted_panel["Close_adjusted"].tolist() == pytest.approx([50.0, 50.0, 51.0])
    canonical = panel.assign(Close_adjusted=adjusted_panel["Close_adjusted"])
    membership = pd.DataFrame({
        "Symbol": ["A"], "EffectiveFrom": [dates[0]], "EffectiveTo": [dates[-1]],
    })
    selected = invoke(
        "p1.data.build_nifty50_panel", "canonical_panel", canonical,
        membership=membership,
    )["data"]
    assert selected["Close_adjusted"].tolist() == pytest.approx([50.0, 50.0, 51.0])
