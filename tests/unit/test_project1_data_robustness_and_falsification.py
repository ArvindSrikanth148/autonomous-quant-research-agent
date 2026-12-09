"""Consolidated data, robustness, and falsification numerical tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from data.cleaner import clean_market_data
from data.corporate_actions import (
    CorporateAction,
    CorporateActionType,
    apply_adjustments,
    build_adjusted_research_panel,
)
from data.nifty50_research import build_nifty50_research_panel
from data.panel import build_research_panel
from falsification.parameter_robustness import run_parameter_robustness
from falsification.placebo_permutation import run_placebo_permutation_test
from falsification.regime_robustness import (
    RegimeRobustnessSpec,
    run_regime_robustness,
)
from falsification.subperiod_stability import run_subperiod_stability_analysis
from falsification.universe_robustness import (
    prepare_alpha_panel,
    run_universe_experiment,
)
from risk.factor_neutralization import run_factor_neutralization

# ---- Migrated from test_project1_data_numerics.py ----
"""Deterministic references for registered panel and corporate-action ops."""


def _nse(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "Date",
            "Symbol",
            "Series",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "Turnover",
        ],
    )


def test_clean_market_data_normalizes_filters_invalid_and_rejects_duplicate_keys():
    df = _nse(
        [
            ["2025-01-02", " a ", " eq ", 10, 12, 9, 11, 100, 1000],
            ["2025-01-01", "b", "EQ", 20, 21, 19, 20, 200, 3000],
            ["2025-01-03", "c", "EQ", 0, 3, 0, 2, 10, 20],
            [None, "d", "EQ", 5, 6, 4, 5, 10, 20],
            ["2025-01-04", "e", "BE", 5, 6, 4, 5, 10, 20],
        ]
    )
    cleaned = clean_market_data(df, require_series_eq=True)
    assert cleaned[["Symbol", "Date"]].to_dict("records") == [
        {"Symbol": "B", "Date": pd.Timestamp("2025-01-01")},
        {"Symbol": "A", "Date": pd.Timestamp("2025-01-02")},
    ]
    duplicate = pd.concat([cleaned, cleaned.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        clean_market_data(duplicate)


def test_point_in_time_research_panel_uses_inclusive_membership_and_date_window():
    rows = []
    for date, symbol in [
        ("2024-12-31", "A"),
        ("2025-01-01", "A"),
        ("2025-01-02", "A"),
        ("2025-01-03", "A"),
        ("2025-01-02", "B"),
    ]:
        rows.append([pd.Timestamp(date), symbol, "EQ", 1, 1, 1, 1, 10, 10])
    nse = _nse(rows)
    membership = pd.DataFrame(
        {
            "Symbol": [" a "],
            "EffectiveFrom": ["2025-01-01"],
            "EffectiveTo": ["2025-01-02"],
        }
    )
    result = build_research_panel(
        nse,
        membership,
        start_date="2025-01-01",
        end_date="2025-01-03",
    )
    assert result[["Symbol", "Date"]].to_dict("records") == [
        {"Symbol": "A", "Date": pd.Timestamp("2025-01-01")},
        {"Symbol": "A", "Date": pd.Timestamp("2025-01-02")},
    ]
    assert result["IsNifty100Member"].tolist() == [1, 1]
    with pytest.raises(ValueError, match="Overlapping"):
        build_research_panel(
            nse,
            pd.DataFrame(
                {
                    "Symbol": ["A", "A"],
                    "EffectiveFrom": ["2025-01-01", "2025-01-02"],
                    "EffectiveTo": ["2025-01-02", "2025-01-03"],
                }
            ),
            start_date="2025-01-01",
            end_date="2025-01-03",
        )


def test_split_and_dividend_adjustment_factors_preserve_pre_event_history():
    prices = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
            "Open": [100.0, 100.0, 95.0],
            "High": [100.0, 100.0, 95.0],
            "Low": [100.0, 100.0, 95.0],
            "Close": [100.0, 100.0, 95.0],
        }
    )
    dividend = CorporateAction(
        symbol="A",
        ex_date=pd.Timestamp("2025-01-03"),
        action_type=CorporateActionType.DIVIDEND,
        cash_amount=5.0,
    )
    result = apply_adjustments(prices, [dividend])
    # Cum-event close 100, cash dividend 5 => backward adjustment (100-5)/100=.95.
    assert result["adjustment_factor"].tolist() == pytest.approx([0.95, 0.95, 1.0])
    assert result["Close_adjusted"].tolist() == pytest.approx([95.0, 95.0, 95.0])

    split = CorporateAction(
        symbol="A",
        ex_date=pd.Timestamp("2025-01-03"),
        action_type=CorporateActionType.SPLIT,
        old_shares=1.0,
        new_shares=2.0,
    )
    split_prices = prices.copy()
    split_prices.loc[2, ["Open", "High", "Low", "Close"]] = 50.0
    split_result = apply_adjustments(split_prices, [split])
    # A 2-for-1 split's raw post-event close is 50 after a pre-event 100;
    # the backward factor 1/2 makes the historical series continuous.
    assert split_result["Close_adjusted"].tolist() == pytest.approx([50.0, 50.0, 50.0])


def test_adjusted_research_panel_preserves_row_count_and_emits_event_audit():
    panel = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "Symbol": ["A", "A"],
            "Open": [100.0, 50.0],
            "High": [100.0, 50.0],
            "Low": [100.0, 50.0],
            "Close": [100.0, 50.0],
            "Volume": [10, 20],
        }
    )
    events = pd.DataFrame(
        [
            {
                "Symbol": "A",
                "ExDate": pd.Timestamp("2025-01-02"),
                "action_type": "SPLIT",
                "old_shares": 1.0,
                "new_shares": 2.0,
            }
        ]
    )
    result, audit = build_adjusted_research_panel(panel, events)
    assert len(result) == len(panel) == 2
    assert result["Close_adjusted"].tolist() == pytest.approx([50.0, 50.0])
    assert result["adjustment_factor"].tolist() == pytest.approx([0.5, 1.0])
    assert audit.loc[0, "status"] == "OK"
    assert audit.loc[0, "computed_factor"] == pytest.approx(0.5)


def test_nifty50_panel_filters_membership_intervals_and_rejects_overlap():
    dates = pd.date_range("2025-01-01", periods=3)
    canonical = pd.DataFrame(
        [
            {
                "Date": date,
                "Symbol": symbol,
                "Open": 10,
                "High": 10,
                "Low": 10,
                "Close": 10,
                "Volume": 100,
                "Close_adjusted": 10,
            }
            for date in dates
            for symbol in ["A", "B"]
        ]
    )
    membership = pd.DataFrame(
        {
            "Symbol": ["A"],
            "EffectiveFrom": [dates[1]],
            "EffectiveTo": [dates[2]],
        }
    )
    result = build_nifty50_research_panel(canonical, membership)
    assert result[["Symbol", "Date"]].to_dict("records") == [
        {"Symbol": "A", "Date": dates[1]},
        {"Symbol": "A", "Date": dates[2]},
    ]
    assert len(result) == 2
    with pytest.raises(ValueError, match="Overlapping"):
        build_nifty50_research_panel(
            canonical,
            pd.DataFrame(
                {
                    "Symbol": ["A", "A"],
                    "EffectiveFrom": [dates[0], dates[1]],
                    "EffectiveTo": [dates[1], dates[2]],
                }
            ),
        )


# ---- Migrated from test_project1_falsification_numerics.py ----
"""Deterministic references for placebo and subperiod analyses."""


def test_placebo_permutation_preserves_signal_values_and_uses_plus_one_p_value():
    rows = []
    returns = np.array([-0.05, -0.04, -0.03, -0.02, -0.01, 0.01, 0.02, 0.03, 0.04, 0.05])
    for date in pd.date_range("2025-01-01", periods=2):
        for i, ret in enumerate(returns):
            rows.append(
                {
                    "Date": date,
                    "Symbol": f"S{i:02}",
                    "reversal_5d": float(i + 1),
                    "forward_return_1d": ret,
                }
            )
    panel = pd.DataFrame(rows)
    result = run_placebo_permutation_test(
        panel,
        portfolio_types=("equal_weighted",),
        n_permutations=100,
        random_seed=17,
        n_quantiles=2,
        gross_exposure=1.0,
        hac_max_lag=0,
    )
    equal = result["results"]["equal_weighted"]
    # Ranks align perfectly. Top-five mean=.03; bottom-five mean=-.03;
    # half gross on each side gives daily NAV return .5*.03-.5*(-.03)=.03.
    assert equal["observed_ic"].tolist() == pytest.approx([1.0, 1.0])
    assert equal["observed_portfolio_returns"].tolist() == pytest.approx([0.03, 0.03])
    null = equal["null_mean_ic"]
    observed = equal["ic_null_summary"]["observed"]
    p_expected = (1 + np.count_nonzero(null >= observed)) / (len(null) + 1)
    assert equal["ic_null_summary"]["empirical_p_one_sided"] == pytest.approx(p_expected)
    assert equal["ic_null_summary"]["n_permutations"] == 100
    repeat = run_placebo_permutation_test(
        panel,
        portfolio_types=("equal_weighted",),
        n_permutations=100,
        random_seed=17,
        n_quantiles=2,
        gross_exposure=1.0,
        hac_max_lag=0,
    )["results"]["equal_weighted"]["null_mean_ic"]
    np.testing.assert_array_equal(null, repeat)


def test_subperiod_stability_matches_daily_spearman_and_portfolio_wealth():
    dates = pd.date_range("2025-01-01", periods=3)
    by_date = [
        [0.0, 0.1, 0.2, 0.3],
        [0.0, 0.1, 0.3, 0.4],
        [0.0, 0.1, 0.2, 0.3],
    ]
    rows = []
    for date, returns in zip(dates, by_date, strict=True):
        for i, ret in enumerate(returns):
            rows.append(
                {
                    "Date": date,
                    "Symbol": f"S{i}",
                    "signal": float(i),
                    "future": ret,
                }
            )
    panel = pd.DataFrame(rows)
    result = run_subperiod_stability_analysis(
        panel,
        "signal",
        "future",
        subperiods={
            "early": (str(dates[0].date()), str(dates[1].date())),
            "late": (str(dates[2].date()), str(dates[2].date())),
        },
        n_quantiles=2,
        gross_exposure=1.0,
        periods_per_year=2,
    ).set_index("subperiod")
    # Both early-period cross-sections are rank-perfect. Its portfolio returns
    # are .10 and .15, giving wealth 1.1*1.15=1.265 and total return .265.
    assert result.loc["early", "mean_ic"] == pytest.approx(1.0)
    assert result.loc["early", "positive_ic_fraction"] == pytest.approx(1.0)
    assert result.loc["early", "total_return"] == pytest.approx(0.265)
    assert result.loc["early", "annualized_return"] == pytest.approx(0.265)
    assert result.loc["early", "annualized_volatility"] == pytest.approx(0.05)
    assert result.loc["early", "portfolio_observations"] == 2
    # One-period late sample has no sample volatility/t-statistic estimate.
    assert result.loc["late", "total_return"] == pytest.approx(0.1)
    assert pd.isna(result.loc["late", "annualized_volatility"])


def test_parameter_robustness_records_fixed_grids_and_hand_calculated_baseline():
    dates = pd.date_range("2025-01-01", periods=15)
    rates = np.arange(1, 11, dtype=float) / 1000.0
    rows = []
    for day, date in enumerate(dates):
        for i, rate in enumerate(rates):
            close = 100.0 * (1.0 + rate) ** day
            rows.append(
                {
                    "Date": date,
                    "Symbol": f"S{i:02}",
                    "Open": close,
                    "High": close,
                    "Low": close,
                    "Close": close,
                    "Volume": 100.0,
                    "Close_adjusted": close,
                }
            )
    panel = pd.DataFrame(rows)
    summary, costs, metadata = run_parameter_robustness(
        panel,
        lookbacks=(1, 2),
        holding_horizons=(1,),
        baseline_lookback=1,
        baseline_horizon=1,
        n_quantiles=2,
        gross_exposure=1.0,
        periods_per_year=4,
        hac_bandwidth=1,
        cost_rates_bps=(0, 10),
    )
    assert len(summary) == 3
    assert len(costs) == 12  # 3 specifications x 2 portfolios x 2 cost rates.
    assert metadata.loc[0, "lookbacks_tested"] == "1,2"
    assert metadata.loc[0, "holding_horizons_tested"] == "1"
    baseline = summary.loc[
        summary["experiment"].eq("lookback_robustness") & summary["lookback"].eq(1)
    ].iloc[0]
    # Q2 long is the five lowest return rates, Q1 short the five highest;
    # half exposure per side gives 0.5*(.003-.008)=-.0025 each day.
    # 13 overlapping forecast dates compound to this total return.
    assert baseline["mean_ic"] == pytest.approx(-1.0)
    assert baseline["mean_rank_ic"] == pytest.approx(-1.0)
    assert baseline["equal_weighted_total_return"] == pytest.approx((1 - 0.0025) ** 13 - 1)
    assert baseline["observations"] == 130
    assert baseline["baseline_specification"]


# ---- Migrated from test_project1_robustness_numerics.py ----
"""Independent references for the remaining robustness wrappers."""


def _synthetic_adjusted_panel(n_dates=40, n_symbols=20):
    dates = pd.date_range("2020-01-01", periods=n_dates)
    close = np.full(n_symbols, 100.0)
    rows = []
    for day, date in enumerate(dates):
        for i in range(n_symbols):
            volatility_scale = 1.0 if day < 20 else 5.0
            common_market_move = 0.0005 * np.sin(day * 0.7)
            rate = (
                0.001 * (i + 1)
                + common_market_move
                + 0.0002 * volatility_scale * (((day + i) % 5) - 2)
            )
            close[i] *= 1.0 + rate
            volume = 1000.0 + 100.0 * i + 25.0 * ((day + i) % 7)
            rows.append(
                {
                    "Date": date,
                    "Symbol": f"S{i:02}",
                    "Open": close[i],
                    "High": close[i] * 1.01,
                    "Low": close[i] * 0.99,
                    "Close": close[i],
                    "Volume": volume,
                    "Close_adjusted": close[i],
                }
            )
    return pd.DataFrame(rows)


def _manual_tail_portfolio_return(section, signal_column, return_column):
    ordered = section.sort_values(signal_column, kind="stable")
    short, long = ordered.iloc[:2], ordered.iloc[-2:]
    short_weights = short[signal_column].abs() / short[signal_column].abs().sum()
    long_weights = long[signal_column].abs() / long[signal_column].abs().sum()
    return float(
        0.5 * (long_weights * long[return_column]).sum()
        - 0.5 * (short_weights * short[return_column]).sum()
    )


def test_universe_robustness_preserves_state_route_and_cross_sectional_zscore():
    panel = _synthetic_adjusted_panel()
    result = run_universe_experiment(panel, universe_name="synthetic")
    assert result["metadata"]["universe"] == "synthetic"
    assert result["metadata"]["n_rows"] == 800
    assert set(result["state_results"]) == {
        "volatility",
        "liquidity",
        "illiquidity",
        "volume",
        "shock",
    }
    data = result["state_results"]["volatility"]["data"]
    first_date = data["Date"].min()
    section = data.loc[data["Date"].eq(first_date)]
    states = section["rolling_volatility_20"]
    # Independently standardize the selected date using sample SD (ddof=1).
    expected = (states - states.mean()) / states.std(ddof=1)
    np.testing.assert_allclose(section["state_zscore"], expected)
    np.testing.assert_allclose(
        section["conditional_signal"],
        section["reversal_5d"] * (1.0 + 0.25 * expected),
    )
    expected_baseline = _manual_tail_portfolio_return(
        section,
        "reversal_5d",
        "forward_return_1d",
    )
    expected_conditional = _manual_tail_portfolio_return(
        section,
        "conditional_signal",
        "forward_return_1d",
    )
    date = first_date
    assert result["state_results"]["volatility"]["baseline_returns"].loc[date] == pytest.approx(
        expected_baseline
    )
    assert result["state_results"]["volatility"]["conditional_returns"].loc[date] == pytest.approx(
        expected_conditional
    )
    assert result["state_results"]["volatility"]["incremental_returns"].loc[date] == pytest.approx(
        expected_conditional - expected_baseline
    )


def test_regime_robustness_uses_date_medians_and_equal_to_median_high_rule():
    panel = _synthetic_adjusted_panel()
    spec = RegimeRobustnessSpec(
        start_date=pd.Timestamp("2020-01-01"),
        end_date=pd.Timestamp("2020-02-09"),
        n_quantiles=10,
        gross_exposure=1.0,
        hac_max_lag=1,
        periods_per_year=4,
        cost_bps=0.0,
        include_market_regime=False,
    )
    result = run_regime_robustness(panel, universe_name="synthetic", spec=spec)
    labeled = result["prepared_panel"]
    assert result["metadata"]["n_symbols"] == 20
    assert result["metadata"]["n_dates"] == 40
    assert set(result["regime_thresholds"]["regime"]) == {
        "volatility",
        "liquidity",
        "volume",
        "shock",
    }
    threshold = result["regime_thresholds"].set_index("regime").loc["volatility", "threshold"]
    date_state = labeled.groupby("Date")["rolling_volatility_20"].median()
    expected_threshold = date_state.median()
    assert threshold == pytest.approx(expected_threshold)
    regime_by_date = labeled.drop_duplicates("Date").set_index("Date")["volatility_regime"]
    assert regime_by_date.loc[date_state.index[date_state.eq(threshold)]].eq("high").all()
    assert set(result["portfolio_regime_results"]["regime_name"]) == {
        "volatility",
        "liquidity",
        "volume",
        "shock",
    }
    # Volume state is zero at every date here; the documented median rule
    # labels ties HIGH. The high-minus-low estimate must be present but undefined.
    volume_difference = result["portfolio_regime_results"].loc[
        result["portfolio_regime_results"]["regime_name"].eq("volume")
        & result["portfolio_regime_results"]["regime"].eq("high_minus_low")
    ]
    assert len(volume_difference) == 2  # gross and net rows
    assert volume_difference["n_periods"].eq(0).all()
    assert volume_difference["difference_mean_daily"].isna().all()


def test_factor_neutralization_regression_and_annualization_are_hand_calculated():
    panel = prepare_alpha_panel(_synthetic_adjusted_panel())
    result = run_factor_neutralization(
        panel,
        portfolio_types=("equal_weighted",),
        include_momentum=False,
        include_size=False,
        include_value=False,
        hac_max_lag=1,
        n_quantiles=10,
        gross_exposure=1.0,
    )
    detail = result["portfolio_results"]["equal_weighted"]
    aligned = detail["aligned_data"]
    x = aligned["market_factor"].to_numpy()
    y = aligned["portfolio_return"].to_numpy()
    # OLS intercept from centered covariance, calculated independently.
    beta = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    alpha = y.mean() - beta * x.mean()
    summary = result["alpha_summary"].iloc[0]
    assert summary["daily_alpha"] == pytest.approx(alpha)
    # Daily alpha annualizes linearly at 252 periods/year.
    assert summary["annualized_alpha"] == pytest.approx(alpha * 252)
    assert summary["observations"] == len(aligned)
    assert result["metadata"]["factor_columns"] == ["market_factor"]
