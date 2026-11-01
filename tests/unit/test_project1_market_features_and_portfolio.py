"""Consolidated feature and portfolio numerical reference tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from costs.transaction_costs import (
    calculate_net_portfolio_returns,
    calculate_transaction_costs,
)
from data.features.liquidity import add_liquidity_features
from data.features.returns import add_return_features
from data.features.volatility import add_volatility_features
from data.features.volume import add_volume_features
from portfolio.construction import (
    build_equal_weight_long_short_portfolio,
    calculate_turnover,
    signal_weighted_long_short_weights,
)
from risk.portfolio_risk import (
    calculate_annualized_volatility,
    calculate_max_drawdown,
    calculate_sortino_ratio,
)
from signals.reversal import add_reversal_signals, calculate_reversal_signal
from src.falsification.subperiod_stability import calculate_portfolio_statistics

# ---- Migrated from test_project1_feature_numerics.py ----
"""Deterministic references for registered signal and feature operations."""


def test_return_features_are_grouped_and_trailing_periods_are_observation_based():
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-03",
                ]
            ),
            "Symbol": ["A", "B", "A", "B", "A", "B"],
            "Close_adjusted": [100.0, 50.0, 110.0, 40.0, 121.0, 44.0],
        }
    )
    result = add_return_features(df, periods=(1, 2))
    a_last = result.loc[result["Symbol"].eq("A")].iloc[-1]
    b_last = result.loc[result["Symbol"].eq("B")].iloc[-1]
    assert a_last["return_1d"] == pytest.approx(0.1)
    assert a_last["return_2d"] == pytest.approx(0.21)
    assert b_last["return_1d"] == pytest.approx(0.1)
    assert b_last["return_2d"] == pytest.approx(-0.12)
    assert pd.isna(result.iloc[0]["return_1d"])
    b_second = result.loc[result["Symbol"].eq("B")].iloc[1]
    assert b_second["return_1d"] == pytest.approx(-0.2)
    assert pd.isna(result.loc[result["Symbol"].eq("A")].iloc[0]["return_2d"])
    with pytest.raises(ValueError, match="strictly positive"):
        add_return_features(df.assign(Close_adjusted=0.0), periods=(1,))


def test_reversal_operations_are_exact_negation_and_keep_per_security_order():
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-02", "2025-01-01", "2025-01-02", "2025-01-01"]),
            "Symbol": ["B", "A", "A", "B"],
            "return_1d": [0.2, -0.1, 0.3, -0.4],
            "return_2d": [0.4, -0.2, 0.6, -0.8],
        }
    )
    one = calculate_reversal_signal(df, "return_1d")
    assert one[["Symbol", "Date", "reversal_signal"]].to_dict("records") == [
        {"Symbol": "A", "Date": pd.Timestamp("2025-01-01"), "reversal_signal": 0.1},
        {"Symbol": "A", "Date": pd.Timestamp("2025-01-02"), "reversal_signal": -0.3},
        {"Symbol": "B", "Date": pd.Timestamp("2025-01-01"), "reversal_signal": 0.4},
        {"Symbol": "B", "Date": pd.Timestamp("2025-01-02"), "reversal_signal": -0.2},
    ]
    many = add_reversal_signals(df, lookback_periods=(1, 2))
    assert many["reversal_1d"].tolist() == [0.1, -0.3, 0.4, -0.2]
    assert many["reversal_2d"].tolist() == [0.2, -0.6, 0.8, -0.4]
    with pytest.raises(ValueError, match="duplicates"):
        add_reversal_signals(df, lookback_periods=(1, 1))


def test_volatility_features_use_sample_windows_annualization_and_lagged_zscore():
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
            "Symbol": ["A", "A", "A"],
            "log_return_1d": [0.01, 0.03, 0.02],
        }
    )
    result = add_volatility_features(
        df,
        windows=(2,),
        annualize=True,
        periods_per_year=4,
        lag_state=True,
    )
    assert pd.isna(result.loc[0, "rolling_volatility_2"])
    assert result.loc[1, "rolling_variance_2"] == pytest.approx(0.0002)
    assert result.loc[1, "rolling_volatility_2"] == pytest.approx(np.sqrt(0.0002) * 2)
    assert result.loc[2, "rolling_variance_2"] == pytest.approx(0.00005)
    # Lagged z-score at t3 uses only t1,t2 to form mean and sample SD.
    assert result.loc[2, "return_zscore_2"] == pytest.approx(0.0)
    assert pd.isna(result.loc[1, "return_zscore_2"])


def test_liquidity_features_prefer_turnover_and_exclude_current_from_adv():
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=3),
            "Symbol": ["A"] * 3,
            "Close_adjusted": [10.0, 10.0, 10.0],
            "Volume": [100.0, 200.0, 300.0],
            "Turnover": [100.0, 200.0, 300.0],
            "log_return_1d": [0.01, -0.02, 0.03],
            "SharesOutstanding": [1000.0] * 3,
        }
    )
    result = add_liquidity_features(
        df,
        window=2,
        exclude_current_from_average=True,
        shares_outstanding_column="SharesOutstanding",
    )
    assert result["dollar_volume"].tolist() == [100.0, 200.0, 300.0]
    assert pd.isna(result.loc[0, "average_dollar_volume"])
    assert result.loc[2, "average_dollar_volume"] == pytest.approx(150.0)
    assert result["amihud_illiquidity"].tolist() == pytest.approx([0.0001] * 3)
    assert result.loc[2, "rolling_amihud"] == pytest.approx(0.0001)
    assert result["turnover_ratio"].tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_volume_features_use_prior_window_and_log1p_transform():
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=4),
            "Symbol": ["A"] * 4,
            "Volume": [10.0, 20.0, 30.0, 50.0],
        }
    )
    result = add_volume_features(
        df,
        window=2,
        volume_threshold=2.0,
        exclude_current_from_average=True,
    )
    assert pd.isna(result.loc[1, "average_volume"])
    assert result.loc[2, "average_volume"] == pytest.approx(15.0)
    assert result.loc[2, "volume_ratio"] == pytest.approx(2.0)
    assert result.loc[2, "log_volume"] == pytest.approx(np.log1p(30.0))
    assert result.loc[2, "volume_zscore"] == pytest.approx(15 / np.sqrt(50))
    assert result.loc[2, "high_volume_regime"] == 1
    # The current callable maps an unavailable volume ratio to regime 0
    # because NaN >= threshold is false; its intended missing-data meaning
    # remains an unresolved contract question documented in the audit.
    assert result.loc[1, "high_volume_regime"] == 0


# ---- Migrated from test_project1_portfolio_numerics.py ----
"""Independent reference checks for Project 1 portfolio and risk calculations."""


def test_equal_weight_portfolio_returns_exposure_and_turnover_match_reference() -> None:
    rows = []
    signals_by_date = {
        pd.Timestamp("2025-01-01"): {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0},
        pd.Timestamp("2025-01-02"): {"A": 1.0, "B": 3.0, "C": 2.0, "D": 4.0},
    }
    returns_by_date = {
        pd.Timestamp("2025-01-01"): {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4},
        pd.Timestamp("2025-01-02"): {"A": 0.2, "B": 0.1, "C": -0.1, "D": 0.3},
    }
    for date, signals in signals_by_date.items():
        for symbol, signal in signals.items():
            rows.append(
                {
                    "Date": date,
                    "Symbol": symbol,
                    "signal": signal,
                    "future_return_1d": returns_by_date[date][symbol],
                }
            )

    weighted, daily_returns, exposure = build_equal_weight_long_short_portfolio(
        pd.DataFrame(rows),
        signal_column="signal",
        return_column="future_return_1d",
        n_quantiles=2,
    )

    observed_weights = weighted.set_index(["Date", "Symbol"])["weight"]
    expected_weights = {
        (pd.Timestamp("2025-01-01"), "A"): -0.25,
        (pd.Timestamp("2025-01-01"), "B"): -0.25,
        (pd.Timestamp("2025-01-01"), "C"): 0.25,
        (pd.Timestamp("2025-01-01"), "D"): 0.25,
        (pd.Timestamp("2025-01-02"), "A"): -0.25,
        (pd.Timestamp("2025-01-02"), "B"): 0.25,
        (pd.Timestamp("2025-01-02"), "C"): -0.25,
        (pd.Timestamp("2025-01-02"), "D"): 0.25,
    }
    for key, expected in expected_weights.items():
        assert observed_weights.loc[key] == pytest.approx(expected)

    # Date 1: -.25*.1 - .25*.2 + .25*.3 + .25*.4 = .10.
    # Date 2: -.25*.2 + .25*.1 - .25*(-.1) + .25*.3 = .075.
    assert daily_returns["portfolio_return"].tolist() == pytest.approx([0.10, 0.075])
    assert exposure["net_exposure"].tolist() == pytest.approx([0.0, 0.0])
    assert exposure["gross_exposure"].tolist() == pytest.approx([1.0, 1.0])
    assert exposure["long_exposure"].tolist() == pytest.approx([0.5, 0.5])
    assert exposure["short_exposure"].tolist() == pytest.approx([0.5, 0.5])

    turnover = calculate_turnover(weighted)
    assert np.isnan(turnover.loc[0, "turnover"])
    # B and C each move by 0.5; one-way turnover is half the absolute sum.
    assert turnover.loc[1, "turnover"] == pytest.approx(0.5)


def test_signal_weighted_long_short_weights_allocate_each_side_by_magnitude() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 4),
            "Symbol": ["A", "B", "C", "D"],
            "signal": [1.0, 3.0, 2.0, 6.0],
            "signal_quantile": [1, 1, 3, 3],
        }
    )

    result = signal_weighted_long_short_weights(df, n_quantiles=3, gross_exposure=2.0).set_index(
        "Symbol"
    )

    # Each side gets exposure 1.0, apportioned in proportion to |signal|.
    expected = {"A": -0.25, "B": -0.75, "C": 0.25, "D": 0.75}
    for symbol, weight in expected.items():
        assert result.loc[symbol, "weight"] == pytest.approx(weight)
    assert result["weight"].sum() == pytest.approx(0.0)
    assert result["weight"].abs().sum() == pytest.approx(2.0)


def test_transaction_costs_and_net_returns_follow_one_way_turnover_formula() -> None:
    turnover = pd.Series([0.5, 1.0], index=["d1", "d2"])
    gross_returns = pd.Series([0.02, -0.01], index=["d1", "d2"])

    costs = calculate_transaction_costs(turnover, cost_rate=0.001)
    net = calculate_net_portfolio_returns(gross_returns, turnover, cost_rate=0.001)

    assert costs.tolist() == pytest.approx([0.0005, 0.001])
    assert net.tolist() == pytest.approx([0.0195, -0.011])
    assert net.tolist() == pytest.approx((gross_returns - costs).tolist())


def test_transaction_costs_reject_negative_turnover_and_cost_rate() -> None:
    with pytest.raises(ValueError, match="cannot contain negative"):
        calculate_transaction_costs(pd.Series([0.5, -0.1]), cost_rate=0.001)
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_transaction_costs(pd.Series([0.5]), cost_rate=-0.001)


def test_turnover_treats_absent_security_as_zero_weight() -> None:
    weights = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02"]),
            "Symbol": ["A", "B", "A", "C"],
            "weight": [0.5, 0.5, 0.5, 0.5],
        }
    )

    result = calculate_turnover(weights)

    # B is sold (0.5) and C is bought (0.5): half their absolute change is 0.5.
    assert result.loc[1, "turnover"] == pytest.approx(0.5)


def test_turnover_rejects_duplicate_security_date_positions() -> None:
    weights = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "Symbol": ["A", "A"],
            "weight": [0.5, 0.5],
        }
    )

    with pytest.raises(ValueError, match="at most one row per date and security"):
        calculate_turnover(weights)


def test_portfolio_returns_reject_duplicate_security_date_positions() -> None:
    from portfolio.construction import calculate_portfolio_returns

    positions = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "Symbol": ["A", "A"],
            "weight": [0.5, 0.5],
            "forward_return_1d": [0.1, 0.1],
        }
    )
    with pytest.raises(ValueError, match="one row per date and security"):
        calculate_portfolio_returns(positions)


def test_annualized_volatility_and_max_drawdown_match_manual_wealth_path() -> None:
    returns = pd.Series([0.10, -0.20, 0.05])

    # Sample variance is 31/1200; annualization is sqrt(4) = 2.
    annualized_volatility = calculate_annualized_volatility(returns, periods_per_year=4)
    assert annualized_volatility == pytest.approx(2.0 * np.sqrt(31.0 / 1200.0))

    # Wealth is [1.10, 0.88, 0.924], so the trough drawdown from 1.10 is -20%.
    assert calculate_max_drawdown(returns) == pytest.approx(-0.20)


def test_sortino_ratio_matches_annualized_downside_reference() -> None:
    returns = pd.Series([0.04, -0.02])

    # Mean periodic return is 0.01; downside deviation is sqrt(0.02^2 / 2).
    expected = (0.01 * 4) / (np.sqrt(0.02**2 / 2) * 2)
    result = calculate_sortino_ratio(returns, periods_per_year=4)

    assert result == pytest.approx(expected)


def test_risk_metrics_reject_nonnumeric_and_infinite_returns() -> None:
    with pytest.raises((TypeError, ValueError)):
        calculate_annualized_volatility(pd.Series([0.1, "invalid"]))
    with pytest.raises(ValueError, match="finite"):
        calculate_max_drawdown(pd.Series([0.1, np.inf]))


def test_subperiod_portfolio_statistics_match_manual_reference() -> None:
    returns = pd.Series([0.10, -0.20, 0.05])

    result = calculate_portfolio_statistics(returns, periods_per_year=4)

    mean_return = -1.0 / 60.0
    sample_std = np.sqrt(31.0 / 1200.0)
    expected_annualized_return = 0.924 ** (4.0 / 3.0) - 1.0
    assert result["total_return"] == pytest.approx(-0.076)
    assert result["annualized_return"] == pytest.approx(expected_annualized_return)
    assert result["annualized_volatility"] == pytest.approx(2.0 * sample_std)
    assert result["sharpe_ratio"] == pytest.approx(mean_return / sample_std * 2.0)
    assert result["maximum_drawdown"] == pytest.approx(-0.20)
    assert result["portfolio_observations"] == 3
