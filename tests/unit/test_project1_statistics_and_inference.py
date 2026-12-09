"""Consolidated statistical, inference, and out-of-sample numerical tests."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from alpha_evaluation.ic import (
    calculate_cross_sectional_ic,
    calculate_future_returns,
    calculate_ic_statistics,
    calculate_rank_ic,
    summarize_ic,
)
from alpha_evaluation.inference import (
    calculate_confidence_interval,
    calculate_hac_standard_error,
    estimate_effective_sample_size,
    validate_ic_series,
)
from alpha_evaluation.inference import (
    test_ic_significance as run_ic_significance,
)
from conditional_analysis.conditional_inference import (
    infer_interaction_coefficient_series,
    infer_state_difference,
)
from conditional_analysis.conditional_signal import (
    apply_binary_state_scaling,
    apply_clipped_state_scaling,
    apply_continuous_state_scaling,
    apply_state_gate,
    standardize_state_cross_sectionally,
    winsorize_state,
)
from conditional_analysis.interaction_analysis import (
    calculate_daily_interaction_coefficients,
)
from conditional_analysis.state_analysis import (
    calculate_date_state_ic,
    calculate_state_ic,
    calculate_state_summary,
    compare_states,
)
from costs.transaction_costs import (
    calculate_break_even_cost_rate,
    summarize_transaction_costs,
)
from risk.factor_analysis import calculate_factor_regression
from risk.factor_inference import calculate_factor_hac_inference
from risk.portfolio_risk import calculate_jensens_alpha, calculate_market_beta
from signal_decay.decay import (
    calculate_cumulative_forward_returns,
    calculate_forward_returns,
    calculate_ic_decay,
)
from signal_decay.decay_inference import (
    infer_ic_decay,
    infer_non_overlapping_ic_decay,
)
from validation.oos import chronological_oos_split
from validation.oos_engine import run_oos_evaluation

# ---- Migrated from test_project1_conditional_numerics.py ----
"""Independent numeric and contract checks for conditional operations."""


def test_state_gate_preserves_inactive_rows_as_missing():
    df = pd.DataFrame({"signal": [2.0, -3.0, 5.0], "state": [1, 0, 1]})
    result = apply_state_gate(df, "signal", "state", active_state=1)
    assert result["conditional_signal"].iloc[[0, 2]].tolist() == [2.0, 5.0]
    assert pd.isna(result["conditional_signal"].iloc[1])
    assert df.columns.tolist() == ["signal", "state"]


def test_binary_state_scaling_uses_each_multiplier_and_rejects_other_states():
    df = pd.DataFrame({"signal": [2.0, -3.0, 5.0], "state": [0, 1, np.nan]})
    result = apply_binary_state_scaling(
        df,
        "signal",
        "state",
        low_state_multiplier=0.5,
        high_state_multiplier=2.0,
    )
    assert result["conditional_signal"].iloc[:2].tolist() == [1.0, -6.0]
    assert pd.isna(result["conditional_signal"].iloc[2])
    with pytest.raises(ValueError, match="0 or 1"):
        apply_binary_state_scaling(
            pd.DataFrame({"signal": [1.0], "state": [2]}),
            "signal",
            "state",
        )


def test_continuous_and_clipped_state_scaling_match_formula_and_bounds():
    df = pd.DataFrame({"signal": [2.0, 2.0, 2.0], "state": [-2.0, 0.5, 3.0]})
    continuous = apply_continuous_state_scaling(
        df,
        "signal",
        "state",
        state_coefficient=0.5,
    )
    # S_cond = S * (1 + lambda*Z).
    assert continuous["conditional_signal"].tolist() == [0.0, 2.5, 5.0]
    clipped = apply_clipped_state_scaling(
        df,
        "signal",
        "state",
        state_coefficient=0.5,
        minimum_multiplier=0.25,
        maximum_multiplier=1.5,
    )
    assert clipped["conditional_signal"].tolist() == [0.5, 2.5, 3.0]
    with pytest.raises(ValueError, match="cannot exceed"):
        apply_clipped_state_scaling(
            df,
            "signal",
            "state",
            0.5,
            minimum_multiplier=2.0,
            maximum_multiplier=1.0,
        )


def test_cross_sectional_state_standardization_uses_sample_sd_and_handles_constant():
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 3 + ["2025-01-02"] * 2),
            "state": [1.0, 2.0, 3.0, 7.0, 7.0],
        }
    )
    result = standardize_state_cross_sectionally(df, "state")
    expected = np.array([-1.0, 0.0, 1.0]) / np.sqrt(1.0)
    np.testing.assert_allclose(result["state_zscore"].iloc[:3], expected)
    assert result["state_zscore"].iloc[3:].isna().all()


def test_winsorization_is_per_date_and_obeys_quantiles():
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 4 + ["2025-01-02"] * 4),
            "state": [0.0, 1.0, 2.0, 100.0, 10.0, 20.0, 30.0, 40.0],
        }
    )
    result = winsorize_state(
        df,
        "state",
        lower_quantile=0.25,
        upper_quantile=0.75,
    )
    # Linear-interpolated quartiles are [0.75, 26.5] and [17.5, 32.5].
    np.testing.assert_allclose(result["state"], [0.75, 1.0, 2.0, 26.5, 17.5, 20.0, 30.0, 32.5])
    with pytest.raises(ValueError, match="Quantiles"):
        winsorize_state(df, "state", lower_quantile=0.8, upper_quantile=0.2)


def test_state_ic_and_daily_state_ic_have_expected_grouping_and_pearson_values():
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 6),
            "signal": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            "future": [2.0, 4.0, 6.0, 6.0, 4.0, 2.0],
            "state": [0] * 3 + [1] * 3,
        }
    )
    pooled = calculate_state_ic(
        df,
        "signal",
        "future",
        "state",
        method="pearson",
    ).set_index("state")
    assert pooled.loc[0, "ic"] == pytest.approx(1.0)
    assert pooled.loc[1, "ic"] == pytest.approx(-1.0)
    daily = calculate_date_state_ic(
        df,
        "signal",
        "future",
        "state",
        method="pearson",
    )
    assert daily[["state", "n_observations", "ic"]].to_dict("records") == [
        {"state": 0, "n_observations": 3, "ic": pytest.approx(1.0)},
        {"state": 1, "n_observations": 3, "ic": pytest.approx(-1.0)},
    ]


def test_state_summary_and_pairwise_difference_use_group_means_and_frequency():
    daily = pd.DataFrame(
        {
            "state": ["A", "A", "B", "B"],
            "ic": [1.0, 0.0, -1.0, 0.0],
        }
    )
    summary = calculate_state_summary(daily).set_index("state")
    assert summary.loc["A", "mean_ic"] == pytest.approx(0.5)
    assert summary.loc["A", "std_ic"] == pytest.approx(np.sqrt(0.5))
    assert summary.loc["A", "positive_ic_frequency"] == pytest.approx(0.5)
    assert summary.loc["B", "mean_ic"] == pytest.approx(-0.5)
    differences = compare_states(summary.reset_index())
    assert differences.loc[0, "mean_ic_difference"] == pytest.approx(1.0)


def test_daily_interaction_regression_recovers_hand_specified_coefficients():
    # Balanced +/-1 design; y = 2 + 3*S + 4*Z + 5*S*Z exactly.
    signal = np.array([-1.0, -1.0, 1.0, 1.0])
    state = np.array([-1.0, 1.0, -1.0, 1.0])
    future = 2.0 + 3.0 * signal + 4.0 * state + 5.0 * signal * state
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 4),
            "signal": signal,
            "future": future,
            "state": state,
        }
    )
    result = calculate_daily_interaction_coefficients(
        df,
        "signal",
        "future",
        "state",
        min_observations=4,
    ).iloc[0]
    assert result["alpha"] == pytest.approx(2.0)
    assert result["signal_coefficient"] == pytest.approx(3.0)
    assert result["state_coefficient"] == pytest.approx(4.0)
    assert result["interaction_coefficient"] == pytest.approx(5.0)
    assert result["r_squared"] == pytest.approx(1.0)
    assert result["n_observations"] == 4


def test_state_difference_inference_uses_only_common_dates_and_lag_zero_reference():
    a = pd.Series([0.1, 0.2, 0.3], index=[1, 2, 3])
    b = pd.Series([0.0, 0.2], index=[2, 3])
    result = infer_state_difference(a, b, max_lag=0)
    # Paired differences [.2,.1]: mean .15; population gamma0=.0025;
    # HAC SE = sqrt((gamma0 / T)) = sqrt(.00125).
    assert result["n_common_dates"] == 2
    assert result["mean_ic_a"] == pytest.approx(0.25)
    assert result["mean_ic_b"] == pytest.approx(0.1)
    assert result["mean_ic_difference"] == pytest.approx(0.15)
    assert result["hac_se"] == pytest.approx(np.sqrt(0.00125))


def test_interaction_inference_matches_mean_and_lag_zero_hac_se():
    daily = pd.DataFrame({"delta": [0.1, 0.2, 0.3]})
    result = infer_interaction_coefficient_series(
        daily,
        coefficient_column="delta",
        max_lag=0,
    )
    # Population variance is 1/150; SE(mean) = sqrt((1/150)/3).
    assert result["mean_interaction"] == pytest.approx(0.2)
    assert result["n_dates"] == 3
    assert result["hac_standard_error"] == pytest.approx(np.sqrt(1 / 450))
    with pytest.raises(ValueError, match="Missing interaction"):
        infer_interaction_coefficient_series(pd.DataFrame({"other": [1.0]}))


# ---- Migrated from test_project1_cost_inference_numerics.py ----
"""Independent references for cost summaries and remaining IC inference."""


def test_break_even_rate_uses_overlapping_observations_and_mean_turnover():
    incremental = pd.Series([0.01, 0.03, 0.02, 99.0], index=[1, 2, 3, 4])
    turnover = pd.Series([1.0, 2.0, 1.0, np.nan], index=[1, 2, 3, 4])
    # Common sample mean return=.02 and mean one-way turnover=4/3;
    # break-even proportional cost rate=.02/(4/3)=.015.
    assert calculate_break_even_cost_rate(incremental, turnover) == pytest.approx(0.015)
    with pytest.raises(ValueError, match="positive"):
        calculate_break_even_cost_rate(
            pd.Series([0.01, 0.02]),
            pd.Series([0.0, 0.0]),
        )


def test_cost_summary_reports_linear_cost_quantiles_and_annualized_approximation():
    result = summarize_transaction_costs(
        pd.Series([1.0, 2.0, 1.0]),
        cost_rate=0.001,
        periods_per_year=3,
    )
    # Daily costs are [.001,.002,.001]; pandas' linear 95th percentile is .0019.
    assert result == pytest.approx(
        {
            "cost_rate": 0.001,
            "mean_daily_cost": 0.004 / 3,
            "median_daily_cost": 0.001,
            "p95_daily_cost": 0.0019,
            "annualized_cost": 0.004,
            "mean_daily_turnover": 4 / 3,
            "n_periods": 3,
        }
    )
    with pytest.raises(ValueError, match="positive"):
        summarize_transaction_costs(pd.Series([1.0]), 0.001, periods_per_year=0)


def test_effective_sample_size_matches_explicit_lag_one_autocorrelation():
    values = pd.Series([1.0, 2.0, 4.0])
    # Centered values [-4/3,-1/3,5/3], gamma0=14/9,
    # gamma1=-1/27, rho1=-1/42, and T_eff=3/(1-1/21)=63/20.
    assert estimate_effective_sample_size(values, max_lag=1) == pytest.approx(63 / 20)
    # At max_lag=2, rho2=-10/21; the denominator is zero, so the
    # documented implementation fallback returns the raw sample size.
    assert estimate_effective_sample_size(values, max_lag=100) == pytest.approx(3.0)


def test_ic_significance_matches_hand_derived_hac_test_and_tail_decision():
    values = pd.Series([1.0, 2.0, 4.0])
    result = run_ic_significance(
        values,
        bandwidth=1,
        alpha=0.05,
        confidence_level=0.90,
        min_observations=3,
    )
    # For centered [-4/3,-1/3,5/3], gamma0=14/9, gamma1=-1/27.
    # Bartlett Omega=gamma0 + 2*(1/2)*gamma1=41/27; HAC SE=sqrt(41/81).
    mean = 7 / 3
    hac_se = np.sqrt(41 / 81)
    t_value = mean / hac_se
    p_one_sided = 1.0 - NormalDist().cdf(t_value)
    z90 = NormalDist().inv_cdf(0.95)
    assert result["mean_ic"] == pytest.approx(mean)
    assert result["n_observations"] == 3
    assert result["hac_standard_error"] == pytest.approx(hac_se)
    assert result["hac_t_statistic"] == pytest.approx(t_value)
    assert result["hac_one_sided_p_value"] == pytest.approx(p_one_sided)
    assert result["hac_two_sided_p_value"] == pytest.approx(2 * p_one_sided)
    assert result["confidence_interval_low"] == pytest.approx(mean - z90 * hac_se)
    assert result["confidence_interval_high"] == pytest.approx(mean + z90 * hac_se)
    assert result["effective_sample_size"] == pytest.approx(63 / 20)
    assert result["reject_null"] is True
    with pytest.raises(ValueError, match="at least 2"):
        run_ic_significance(values, bandwidth=1, min_observations=1)


# ---- Migrated from test_project1_decay_numerics.py ----
"""Independent references for the registered signal-decay operations."""


def test_decay_forward_returns_alias_and_horizon_ic_match_price_arithmetic():
    dates = pd.date_range("2025-01-01", periods=4)
    growth = {"A": 1.01, "B": 1.02, "C": 1.03}
    start = {"A": 100.0, "B": 100.0, "C": 100.0}
    rows = []
    for day, date in enumerate(dates):
        for symbol in growth:
            rows.append(
                {
                    "Date": date,
                    "Symbol": symbol,
                    "Close_adjusted": start[symbol] * growth[symbol] ** day,
                    "signal": {"A": 1.0, "B": 2.0, "C": 3.0}[symbol],
                }
            )
    df = pd.DataFrame(rows)
    forward = calculate_forward_returns(df, horizons=(1, 2))
    cumulative = calculate_cumulative_forward_returns(df, horizons=(1, 2))
    pd.testing.assert_frame_equal(forward, cumulative)
    first = forward.loc[forward["Date"].eq(dates[0])].set_index("Symbol")
    assert first.loc["A", "forward_return_1d"] == pytest.approx(0.01)
    assert first.loc["B", "forward_return_1d"] == pytest.approx(0.02)
    assert first.loc["C", "forward_return_1d"] == pytest.approx(0.03)
    assert first.loc["A", "forward_return_2d"] == pytest.approx(1.01**2 - 1)
    decay = calculate_ic_decay(df, "signal", horizons=(1, 2), min_observations=3)
    by_horizon = decay.set_index("horizon")
    assert by_horizon.loc[1, "mean_ic"] == pytest.approx(1.0)
    # Horizon-2 returns are [1.01**2-1, 1.02**2-1, 1.03**2-1].
    # With signal deviations [-1,0,1], Pearson r simplifies to
    # (last-first)/sqrt(2*sum((r_i-mean(r))**2)).
    h2_returns = np.array([1.01**2 - 1, 1.02**2 - 1, 1.03**2 - 1])
    h2_mean = h2_returns.mean()
    h2_expected_pearson = (h2_returns[2] - h2_returns[0]) / np.sqrt(
        2 * np.square(h2_returns - h2_mean).sum()
    )
    assert by_horizon.loc[2, "mean_ic"] == pytest.approx(h2_expected_pearson)
    assert by_horizon.loc[1, "mean_rank_ic"] == pytest.approx(1.0)
    assert by_horizon.loc[2, "mean_rank_ic"] == pytest.approx(1.0)
    assert by_horizon.loc[1, "ic_observations"] == 3
    assert by_horizon.loc[2, "ic_observations"] == 2
    with pytest.raises(ValueError, match="duplicates"):
        calculate_forward_returns(df, horizons=(1, 1))


def test_ic_decay_inference_uses_hand_calculated_mean_hac_and_ci():
    values = [0.1, 0.2, 0.3]
    data = pd.DataFrame({"horizon": [1] * 3, "IC": values})
    result = infer_ic_decay(
        data,
        horizons=(1,),
        bandwidth=1,
        min_observations=3,
    ).iloc[0]
    # Centered values [-.1,0,.1]: gamma0=1/150, gamma1=0;
    # HAC SE=sqrt(gamma0/3)=sqrt(1/450).
    se = np.sqrt(1 / 450)
    assert result["mean_ic"] == pytest.approx(0.2)
    assert result["observations"] == 3
    assert result["hac_standard_error"] == pytest.approx(se)
    assert result["confidence_interval_low"] == pytest.approx(0.2 - 1.959963984540054 * se)
    assert result["confidence_interval_high"] == pytest.approx(0.2 + 1.959963984540054 * se)
    with pytest.raises(ValueError, match="At least 3"):
        infer_ic_decay(data.iloc[:2], horizons=(1,), min_observations=3)


def test_non_overlapping_decay_selects_each_hth_date_before_inference():
    dates = pd.date_range("2025-01-01", periods=5)
    data = pd.DataFrame({"horizon": [2] * 5, "Date": dates, "IC": [1.0, 2.0, 3.0, 4.0, 5.0]})
    result = infer_non_overlapping_ic_decay(
        data,
        horizons=(2,),
        bandwidth=1,
        min_observations=3,
    ).iloc[0]
    # The selected observations are Jan 1, Jan 3, Jan 5 => [1,3,5].
    # Their mean is 3; centered squares sum to 8, gamma0=8/3,
    # lag-1 autocovariance is zero, and SE=sqrt((8/3)/3).
    assert result["mean_ic"] == pytest.approx(3.0)
    assert result["observations"] == 3
    assert result["hac_standard_error"] == pytest.approx(np.sqrt(8 / 9))


# ---- Migrated from test_project1_factor_risk_numerics.py ----
"""Independent references for factor models and market-risk statistics."""


def test_factor_regression_recovers_intercept_beta_and_alignment():
    factor = pd.Series([-2.0, -1.0, 1.0, 2.0], index=[1, 2, 3, 4])
    # R_p - R_f = .005 + 2F; the final unmatched portfolio row is excluded.
    portfolio = pd.Series([0.005 + 2 * x + 0.005 for x in factor], index=factor.index)
    portfolio.loc[5] = 99.0
    result = calculate_factor_regression(
        portfolio,
        factor.to_frame("market"),
        risk_free_rate=0.005,
    )
    assert result["alpha"] == pytest.approx(0.005)
    assert result["betas"]["market"] == pytest.approx(2.0)
    assert result["r_squared"] == pytest.approx(1.0)
    assert result["observations"] == 4
    np.testing.assert_allclose(result["residuals"], np.zeros(4), atol=1e-14)


def test_factor_hac_covariance_matches_bartlett_score_cross_products():
    factor = pd.Series([-2.0, -1.0, 1.0, 2.0], name="market")
    residual = np.array([1.0, -1.0, -1.0, 1.0])
    portfolio = pd.Series(0.01 + 0.5 * factor.to_numpy() + residual)
    result = calculate_factor_hac_inference(
        portfolio,
        factor.to_frame(),
        bandwidth=1,
        confidence_level=0.90,
    )
    # e sums to 0 and x'e=0, so OLS recovers alpha=.01 and beta=.5.
    # Intercept score squares sum to 4; lag-1 score products sum to -1;
    # Bartlett weight 1/2 gives meat[alpha,alpha]=3. With X'X alpha
    # diagonal 4, Var(alpha)=3/16 and HAC SE=sqrt(3)/4.
    se_alpha = np.sqrt(3) / 4
    z90 = NormalDist().inv_cdf(0.95)
    table = result["coefficient_table"]
    assert result["coefficients"]["alpha"] == pytest.approx(0.01)
    assert result["coefficients"]["market"] == pytest.approx(0.5)
    assert table.loc["alpha", "hac_standard_error"] == pytest.approx(se_alpha)
    assert table.loc["alpha", "t_statistic"] == pytest.approx(0.01 / se_alpha)
    assert table.loc["alpha", "confidence_interval_lower"] == pytest.approx(0.01 - z90 * se_alpha)
    assert table.loc["alpha", "confidence_interval_upper"] == pytest.approx(0.01 + z90 * se_alpha)
    assert result["observations"] == 4


def test_market_beta_and_annualized_jensen_alpha_match_single_factor_example():
    market = pd.Series([-0.1, 0.0, 0.1], index=[1, 2, 3])
    portfolio = pd.Series([0.03 + 2 * x for x in market], index=market.index)
    portfolio.loc[4] = 100.0
    # Rp=.03+2Rm, hence covariance ratio beta=2. With rf=.01,
    # periodic Jensen alpha = mean(Rp-rf)-2*mean(Rm-rf)=.04;
    # annualization at 4 periods/year gives .16.
    assert calculate_market_beta(portfolio, market) == pytest.approx(2.0)
    assert calculate_jensens_alpha(
        portfolio,
        market,
        risk_free_rate=0.01,
        periods_per_year=4,
    ) == pytest.approx(0.16)
    assert np.isnan(calculate_market_beta(pd.Series([1.0, 2.0]), pd.Series([3.0, 3.0])))


# ---- Migrated from test_project1_ic_numerics.py ----
def test_cross_sectional_ic_matches_perfect_positive_correlation() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 3),
            "signal": [1.0, 2.0, 3.0],
            "future_return": [0.1, 0.2, 0.3],
        }
    )

    result = calculate_cross_sectional_ic(df, "signal", "future_return")

    assert len(result) == 1
    assert result.loc[0, "IC"] == pytest.approx(1.0)


def test_cross_sectional_ic_matches_perfect_negative_correlation() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 3),
            "signal": [1.0, 2.0, 3.0],
            "future_return": [0.3, 0.2, 0.1],
        }
    )

    result = calculate_cross_sectional_ic(df, "signal", "future_return")

    assert result.loc[0, "IC"] == pytest.approx(-1.0)


def test_rank_ic_handles_tied_values_using_spearman_correlation() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 4),
            "signal": [1.0, 1.0, 2.0, 3.0],
            "future_return": [10.0, 30.0, 20.0, 40.0],
        }
    )

    result = calculate_rank_ic(df, "signal", "future_return")

    # Average ranks are [1.5, 1.5, 3, 4] and [1, 3, 2, 4].
    # Their centered dot product is 3, with squared norms 4.5 and 5.
    expected = 3.0 / np.sqrt(4.5 * 5.0)
    assert result.loc[0, "RankIC"] == pytest.approx(expected)


def test_cross_sectional_ic_drops_missing_pairs() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 5),
            "signal": [1.0, 2.0, 3.0, np.nan, 5.0],
            "future_return": [0.1, 0.2, np.nan, 0.4, 0.5],
        }
    )

    result = calculate_cross_sectional_ic(df, "signal", "future_return")

    # The rows with either missing value are removed; the remaining pairs
    # are (1, 0.1), (2, 0.2), and (5, 0.5), with Pearson correlation 1.
    expected = 1.0
    assert result.loc[0, "IC"] == pytest.approx(expected)


def test_constant_signal_produces_nan_ic() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 3),
            "signal": [2.0, 2.0, 2.0],
            "future_return": [0.1, 0.2, 0.3],
        }
    )

    result = calculate_cross_sectional_ic(df, "signal", "future_return")

    assert np.isnan(result.loc[0, "IC"])


def test_constant_return_produces_nan_ic() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 3),
            "signal": [1.0, 2.0, 3.0],
            "future_return": [0.1, 0.1, 0.1],
        }
    )

    result = calculate_cross_sectional_ic(df, "signal", "future_return")

    assert np.isnan(result.loc[0, "IC"])


def test_cross_sectional_ic_enforces_minimum_observation_boundary() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 2 + ["2025-01-02"] * 3),
            "signal": [1.0, 2.0, 1.0, 2.0, 3.0],
            "future_return": [0.1, 0.2, 0.1, 0.2, 0.3],
        }
    )

    result = calculate_cross_sectional_ic(df, "signal", "future_return", min_observations=3)

    assert np.isnan(result.loc[0, "IC"])
    assert result.loc[1, "IC"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="at least 2"):
        calculate_cross_sectional_ic(df, "signal", "future_return", min_observations=1)


def test_cross_sectional_ic_normalizes_dates_and_rejects_duplicate_security_rows() -> None:
    panel = pd.DataFrame(
        {
            "Date": ["2025-01-01", pd.Timestamp("2025-01-01"), "2025-01-01"],
            "Symbol": ["A", "A", "B"],
            "signal": [1.0, 2.0, 3.0],
            "future_return": [0.1, 0.2, 0.3],
        }
    )
    with pytest.raises(ValueError, match="one row per date and security"):
        calculate_cross_sectional_ic(panel, "signal", "future_return")

    panel = panel.iloc[[0, 2]].copy()
    result = calculate_cross_sectional_ic(panel, "signal", "future_return")
    assert result.loc[0, "Date"] == pd.Timestamp("2025-01-01")


def test_future_returns_are_calculated_per_security() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2025-01-02",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-01",
                ]
            ),
            "Symbol": ["A", "A", "B", "B"],
            "Close_adjusted": [110.0, 100.0, 50.0, 40.0],
        }
    )

    result = calculate_future_returns(df, horizon=1)
    result = result.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    assert result.loc[0, "future_return_1d"] == pytest.approx(0.1)
    assert pd.isna(result.loc[1, "future_return_1d"])
    assert result.loc[2, "future_return_1d"] == pytest.approx(0.25)
    assert pd.isna(result.loc[3, "future_return_1d"])


def test_future_returns_support_multiple_period_horizons() -> None:
    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-02", "2025-01-01", "2025-01-03"] * 2),
            "Symbol": ["A"] * 3 + ["B"] * 3,
            "Close_adjusted": [110.0, 100.0, 121.0, 44.0, 40.0, 48.4],
        }
    )

    result = calculate_future_returns(df, horizon=2)
    result = result.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    assert result.loc[0, "future_return_2d"] == pytest.approx(0.21)
    assert pd.isna(result.loc[1, "future_return_2d"])
    assert pd.isna(result.loc[2, "future_return_2d"])
    assert result.loc[3, "future_return_2d"] == pytest.approx(0.21)
    assert pd.isna(result.loc[4, "future_return_2d"])
    assert pd.isna(result.loc[5, "future_return_2d"])

    with pytest.raises(ValueError, match="positive integer"):
        calculate_future_returns(df, horizon=0)


def test_future_returns_reject_ambiguous_duplicate_keys_and_invalid_prices() -> None:
    panel = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "Symbol": ["A", "A"],
            "Close_adjusted": [100.0, 101.0],
        }
    )
    with pytest.raises(ValueError, match="one row per date and security"):
        calculate_future_returns(panel)

    panel = panel.iloc[:1].copy()
    with pytest.raises(ValueError, match="strictly positive"):
        calculate_future_returns(panel.assign(Close_adjusted=0.0))
    with pytest.raises(ValueError, match="positive integer"):
        calculate_future_returns(panel, horizon=1.5)
    with pytest.raises(ValueError, match="keys cannot be missing"):
        calculate_future_returns(panel.assign(Symbol=None))


def test_ic_summary_statistics_match_independent_calculation() -> None:
    values = pd.Series([0.1, 0.2, 0.3])

    result = summarize_ic(values)

    expected_mean = np.mean([0.1, 0.2, 0.3])
    expected_std = np.std([0.1, 0.2, 0.3], ddof=1)
    expected_se = expected_std / np.sqrt(3)

    assert result["mean_ic"] == pytest.approx(expected_mean)
    assert result["std_ic"] == pytest.approx(expected_std)
    assert result["n_observations"] == 3.0
    assert result["standard_error"] == pytest.approx(expected_se)
    assert result["t_statistic"] == pytest.approx(expected_mean / expected_se)


def test_ic_summary_rejects_fewer_than_two_valid_observations() -> None:
    with pytest.raises(ValueError, match="At least two"):
        summarize_ic(pd.Series([np.nan, 0.2]))


def test_constant_ic_series_has_undefined_t_statistic() -> None:
    result = summarize_ic(pd.Series([0.1, 0.1, 0.1]))

    assert result["std_ic"] == pytest.approx(0.0)
    assert result["standard_error"] == pytest.approx(0.0)
    assert np.isnan(result["t_statistic"])


def test_hac_standard_error_matches_manual_newey_west_calculation() -> None:
    # For [1, 2, 3, 4], gamma_0 = 1.25 and gamma_1 = 0.3125
    # using the source's 1/T autocovariance convention. At L=1,
    # the Bartlett weight is 1/2, giving Var(mean)=0.390625 and SE=0.625.
    result = calculate_hac_standard_error(pd.Series([1.0, 2.0, 3.0, 4.0]), 1)

    assert result == pytest.approx(0.625)


def test_confidence_interval_matches_normal_approximation() -> None:
    lower, upper = calculate_confidence_interval(
        mean_ic=0.1, standard_error=0.05, confidence_level=0.95
    )
    margin = 1.959963984540054 * 0.05

    assert lower == pytest.approx(0.1 - margin)
    assert upper == pytest.approx(0.1 + margin)


def test_inference_rejects_nonfinite_ic_observations() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        validate_ic_series(pd.Series([0.1, np.inf]))


def test_ic_statistics_requires_ic_column() -> None:
    with pytest.raises(ValueError, match="Missing IC column"):
        calculate_ic_statistics(pd.DataFrame({"other": [0.1, 0.2]}))


def test_ic_statistics_match_independent_summary_reference() -> None:
    result = calculate_ic_statistics(pd.DataFrame({"IC": [0.1, 0.2, 0.3]}))

    assert result["mean_ic"] == pytest.approx(0.2)
    assert result["std_ic"] == pytest.approx(0.1)
    assert result["standard_error"] == pytest.approx(0.1 / np.sqrt(3))
    assert result["t_statistic"] == pytest.approx(2 * np.sqrt(3))


# ---- Migrated from test_project1_oos_numerics.py ----
"""Independent checks for chronological splitting and frozen OOS evaluation."""


def test_chronological_split_assigns_split_date_to_oos_and_preserves_rows():
    dates = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
    df = pd.DataFrame({"Date": dates, "value": [10, 20, 30]})
    development, oos = chronological_oos_split(df, "2025-01-02")
    assert development["value"].tolist() == [10]
    assert oos["value"].tolist() == [20, 30]
    assert development["Date"].max() < oos["Date"].min()
    with pytest.raises(TypeError, match="datetime-like"):
        chronological_oos_split(df.assign(Date=df["Date"].astype(str)), "2025-01-02")


def test_oos_evaluation_uses_only_separated_oos_panel_and_returns_known_portfolios():
    dates = pd.date_range("2025-01-01", periods=3)
    development = pd.DataFrame({"Date": [dates[0]], "Symbol": ["A"]})
    rows = []
    # Bottom two returns average .05; top two average .25.
    # Equal-weight gross=1 has +.5 long/- .5 short => daily return .10.
    # Signal weighted Q1/Q2 return is -(.5*(1/3*0 + 2/3*.1))
    # + .5*(3/7*.2 + 4/7*.3) = 2/21.
    returns = [0.0, 0.1, 0.2, 0.3]
    signals = [1.0, 2.0, 3.0, 4.0]
    for date in dates[1:]:
        for symbol, signal, ret in zip("ABCD", signals, returns, strict=True):
            rows.append({"Date": date, "Symbol": symbol, "signal": signal, "forward": ret})
    oos = pd.DataFrame(rows)
    result = run_oos_evaluation(
        development,
        oos,
        signal_column="signal",
        return_column="forward",
        n_quantiles=2,
        gross_exposure=1.0,
    )
    assert result["observations"] == 8
    assert result["oos_start"] == dates[1]
    assert result["oos_end"] == dates[2]
    assert result["equal_weighted"]["portfolio_returns"][
        "portfolio_return"
    ].tolist() == pytest.approx([0.1, 0.1])
    assert result["signal_weighted"]["portfolio_returns"][
        "portfolio_return"
    ].tolist() == pytest.approx([2 / 21, 2 / 21])
    assert result["equal_weighted"]["exposure_statistics"][
        "gross_exposure"
    ].tolist() == pytest.approx([1.0, 1.0])

    overlapping_development = pd.concat([development, oos.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="overlap"):
        run_oos_evaluation(
            overlapping_development,
            oos,
            signal_column="signal",
            return_column="forward",
            n_quantiles=2,
        )
