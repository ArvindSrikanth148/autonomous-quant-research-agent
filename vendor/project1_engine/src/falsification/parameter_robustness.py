"""Parameter robustness tests for the Statistical Alpha Discovery & Falsification Platform."""
from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd

from src.signal_decay.decay import (
    calculate_horizon_ic,
    calculate_horizon_rank_ic,
)
from src.costs.transaction_costs import calculate_net_portfolio_returns
from src.portfolio.construction import (
    assign_signal_quantiles, assign_signal_ranks,
    calculate_portfolio_returns, calculate_turnover,
    equal_weight_long_short_weights, signal_weighted_long_short_weights,
)
from src.risk.factor_analysis import calculate_factor_regression
from src.risk.factor_inference import summarize_factor_hac_inference

DEFAULT_LOOKBACKS = (1, 3, 5, 10)
DEFAULT_HOLDING_HORIZONS = (1, 2, 3, 5, 10)
DEFAULT_COST_RATES_BPS = (5, 10, 20, 30, 50)


def validate_parameter_values(lookbacks: Iterable[int], holding_horizons: Iterable[int]):
    """Validate and normalize the predeclared parameter grids."""
    lookbacks = tuple(int(x) for x in lookbacks)
    holding_horizons = tuple(int(x) for x in holding_horizons)
    if not lookbacks or not holding_horizons:
        raise ValueError("Parameter grids cannot be empty.")
    if any(x <= 0 for x in lookbacks + holding_horizons):
        raise ValueError("All parameters must be positive integers.")
    if len(set(lookbacks)) != len(lookbacks):
        raise ValueError("Lookbacks must be unique.")
    if len(set(holding_horizons)) != len(holding_horizons):
        raise ValueError("Holding horizons must be unique.")
    return lookbacks, holding_horizons


def _add_specification(df, lookback, horizon, price_column="Close_adjusted", group_column="Symbol"):
    """Construct one reversal/look-ahead-return specification."""
    result = df.copy()
    prices = result.groupby(group_column, sort=False)[price_column]
    result[f"return_{lookback}d"] = result[price_column] / prices.shift(lookback) - 1.0
    result[f"reversal_{lookback}d"] = -result[f"return_{lookback}d"]
    result[f"forward_return_{horizon}d"] = prices.shift(-horizon) / result[price_column] - 1.0
    return result


def _ic_statistics(df, signal_column, return_column):
    """Summarize daily Pearson and Spearman cross-sectional IC."""
    data = df.dropna(subset=[signal_column, return_column]).copy()
    if data.empty:
        return {"mean_ic": np.nan, "median_ic": np.nan, "ic_std": np.nan,
                "ic_t_stat": np.nan, "positive_ic_fraction": np.nan,
                "ic_observations": 0, "mean_rank_ic": np.nan,
                "rank_ic_t_stat": np.nan, "rank_ic_observations": 0}
    ic = calculate_horizon_ic(data, signal_column, return_column, date_column="Date")
    ric = calculate_horizon_rank_ic(data, signal_column, return_column, date_column="Date")
    x, r = ic["IC"].dropna(), ric["RankIC"].dropna()
    return {
        "mean_ic": x.mean(), "median_ic": x.median(), "ic_std": x.std(ddof=1),
        "ic_t_stat": x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 and x.std(ddof=1) > 0 else np.nan,
        "positive_ic_fraction": (x > 0).mean() if len(x) else np.nan,
        "ic_observations": len(x), "mean_rank_ic": r.mean(),
        "rank_ic_t_stat": r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 and r.std(ddof=1) > 0 else np.nan,
        "rank_ic_observations": len(r),
    }


def _portfolio_statistics(returns, periods_per_year=252):
    """Return, volatility, Sharpe and drawdown diagnostics."""
    x = pd.Series(returns).dropna().astype(float)
    if x.empty:
        return dict(total_return=np.nan, annualized_return=np.nan, annualized_volatility=np.nan,
                    sharpe_ratio=np.nan, max_drawdown=np.nan)
    wealth = (1 + x).cumprod()
    total = wealth.iloc[-1] - 1
    annual = (1 + total) ** (periods_per_year / len(x)) - 1 if wealth.iloc[-1] > 0 else -1.0
    vol = x.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = x.mean() / x.std(ddof=1) * np.sqrt(periods_per_year) if x.std(ddof=1) > 0 else np.nan
    dd = wealth / wealth.cummax() - 1
    return dict(total_return=total, annualized_return=annual, annualized_volatility=vol,
                sharpe_ratio=sharpe, max_drawdown=dd.min())


def _risk_statistics(returns, periods_per_year=252):
    """Downside deviation and Sortino ratio."""
    x = pd.Series(returns).dropna().astype(float)
    downside = x[x < 0]
    dd = downside.std(ddof=1) * np.sqrt(periods_per_year) if len(downside) > 1 else np.nan
    sortino = x.mean() / downside.std(ddof=1) * np.sqrt(periods_per_year) if len(downside) > 1 and downside.std(ddof=1) > 0 else np.nan
    return {"downside_deviation": dd, "sortino_ratio": sortino}


def _build_portfolio(df, signal_column, return_column, weighted, n_quantiles, gross_exposure):
    """Build one dollar-neutral long-short portfolio."""
    ranked = assign_signal_ranks(df=df, signal_column=signal_column, date_column="Date")
    quantiled = assign_signal_quantiles(df=ranked, signal_column=signal_column,
                                        n_quantiles=n_quantiles, date_column="Date")
    if weighted:
        weights = signal_weighted_long_short_weights(
            df=quantiled, signal_column=signal_column, n_quantiles=n_quantiles,
            gross_exposure=gross_exposure, date_column="Date")
    else:
        weights = equal_weight_long_short_weights(
            df=quantiled, n_quantiles=n_quantiles,
            gross_exposure=gross_exposure, date_column="Date")
    returns = calculate_portfolio_returns(weights, return_column=return_column, date_column="Date")
    turnover = calculate_turnover(weights, date_column="Date", group_column="Symbol")
    return weights, returns, turnover


def _factor_statistics(portfolio_returns, market_factor, periods_per_year, hac_bandwidth):
    """Market alpha/beta with the project's Newey-West/HAC implementation."""
    series = portfolio_returns.set_index("Date")["portfolio_return"].astype(float)
    aligned = pd.concat([series.rename("portfolio"), market_factor], axis=1, join="inner").dropna()
    if len(aligned) < 10:
        return {k: np.nan for k in ["daily_alpha", "annualized_alpha", "alpha_hac_se", "alpha_t_stat",
                                    "alpha_p_value", "market_beta", "market_beta_hac_se",
                                    "market_beta_t_stat", "market_beta_p_value", "r_squared"]}
    reg = calculate_factor_regression(aligned["portfolio"], aligned[["market_factor"]], risk_free_rate=0.0)
    hac = summarize_factor_hac_inference(aligned["portfolio"], aligned[["market_factor"]],
                                         risk_free_rate=0.0, bandwidth=hac_bandwidth, confidence_level=0.95)
    a = hac.loc[hac["factor"] == "alpha"].iloc[0]
    b = hac.loc[hac["factor"] == "market_factor"].iloc[0]
    return {
        "daily_alpha": reg["alpha"], "annualized_alpha": reg["alpha"] * periods_per_year,
        "alpha_hac_se": a["hac_standard_error"], "alpha_t_stat": a["t_statistic"],
        "alpha_p_value": a["p_value_two_sided"], "market_beta": reg["betas"]["market_factor"],
        "market_beta_hac_se": b["hac_standard_error"], "market_beta_t_stat": b["t_statistic"],
        "market_beta_p_value": b["p_value_two_sided"], "r_squared": reg["r_squared"],
    }


def _cost_statistics(portfolio_returns, turnover, cost_rates_bps, periods_per_year):
    """Stress net performance across the project's standard cost grid."""
    returns = portfolio_returns.set_index("Date")["portfolio_return"].astype(float)
    to = turnover.set_index("Date")["turnover"].reindex(returns.index).fillna(0.0)
    rows = []
    for bps in cost_rates_bps:
        net = calculate_net_portfolio_returns(returns, to, float(bps) / 10000.0)
        stats = _portfolio_statistics(net, periods_per_year)
        rows.append({"cost_bps": int(bps), "net_annualized_return": stats["annualized_return"],
                     "net_sharpe_ratio": stats["sharpe_ratio"], "net_max_drawdown": stats["max_drawdown"],
                     "annualized_cost": to.mean() * float(bps) / 10000.0 * periods_per_year})
    return pd.DataFrame(rows)


def evaluate_specification(df, lookback, horizon, n_quantiles=10, gross_exposure=1.0,
                           periods_per_year=252, hac_bandwidth=5,
                           cost_rates_bps=DEFAULT_COST_RATES_BPS):
    """Evaluate one lookback/holding-period specification."""
    if lookback <= 0 or horizon <= 0:
        raise ValueError("lookback and horizon must be positive.")
    data = _add_specification(df, lookback, horizon).dropna(
        subset=[f"reversal_{lookback}d", f"forward_return_{horizon}d"]
    ).copy()
    signal = f"reversal_{lookback}d"
    forward = f"forward_return_{horizon}d"
    ic = _ic_statistics(data, signal, forward)
    ew_w, ew_r, ew_t = _build_portfolio(data, signal, forward, False, n_quantiles, gross_exposure)
    sw_w, sw_r, sw_t = _build_portfolio(data, signal, forward, True, n_quantiles, gross_exposure)
    market = data.groupby("Date")[forward].mean().rename("market_factor")
    ew_s = _portfolio_statistics(ew_r.set_index("Date")["portfolio_return"], periods_per_year)
    sw_s = _portfolio_statistics(sw_r.set_index("Date")["portfolio_return"], periods_per_year)
    ew_risk = _risk_statistics(ew_r.set_index("Date")["portfolio_return"], periods_per_year)
    sw_risk = _risk_statistics(sw_r.set_index("Date")["portfolio_return"], periods_per_year)
    ew_f = _factor_statistics(ew_r, market, periods_per_year, hac_bandwidth)
    sw_f = _factor_statistics(sw_r, market, periods_per_year, hac_bandwidth)
    ew_to = ew_t["turnover"].dropna(); sw_to = sw_t["turnover"].dropna()
    summary = {"lookback": lookback, "holding_horizon": horizon, **ic,
        "equal_weighted_total_return": ew_s["total_return"], "equal_weighted_annualized_return": ew_s["annualized_return"],
        "equal_weighted_annualized_volatility": ew_s["annualized_volatility"], "equal_weighted_sharpe": ew_s["sharpe_ratio"],
        "equal_weighted_max_drawdown": ew_s["max_drawdown"], "equal_weighted_downside_deviation": ew_risk["downside_deviation"],
        "equal_weighted_sortino": ew_risk["sortino_ratio"], "equal_weighted_mean_daily_turnover": ew_to.mean(),
        "equal_weighted_annualized_turnover": ew_to.mean() * periods_per_year,
        "signal_weighted_total_return": sw_s["total_return"], "signal_weighted_annualized_return": sw_s["annualized_return"],
        "signal_weighted_annualized_volatility": sw_s["annualized_volatility"], "signal_weighted_sharpe": sw_s["sharpe_ratio"],
        "signal_weighted_max_drawdown": sw_s["max_drawdown"], "signal_weighted_downside_deviation": sw_risk["downside_deviation"],
        "signal_weighted_sortino": sw_risk["sortino_ratio"], "signal_weighted_mean_daily_turnover": sw_to.mean(),
        "signal_weighted_annualized_turnover": sw_to.mean() * periods_per_year,
        "equal_weighted_daily_alpha": ew_f["daily_alpha"], "equal_weighted_annualized_alpha": ew_f["annualized_alpha"],
        "equal_weighted_alpha_hac_se": ew_f["alpha_hac_se"], "equal_weighted_alpha_t_stat": ew_f["alpha_t_stat"],
        "equal_weighted_alpha_p_value": ew_f["alpha_p_value"], "equal_weighted_market_beta": ew_f["market_beta"],
        "equal_weighted_market_beta_p_value": ew_f["market_beta_p_value"], "equal_weighted_r_squared": ew_f["r_squared"],
        "signal_weighted_daily_alpha": sw_f["daily_alpha"], "signal_weighted_annualized_alpha": sw_f["annualized_alpha"],
        "signal_weighted_alpha_hac_se": sw_f["alpha_hac_se"], "signal_weighted_alpha_t_stat": sw_f["alpha_t_stat"],
        "signal_weighted_alpha_p_value": sw_f["alpha_p_value"], "signal_weighted_market_beta": sw_f["market_beta"],
        "signal_weighted_market_beta_p_value": sw_f["market_beta_p_value"], "signal_weighted_r_squared": sw_f["r_squared"],
        "observations": len(data), "trading_dates": data["Date"].nunique()}
    ew_cost = _cost_statistics(ew_r, ew_t, cost_rates_bps, periods_per_year); ew_cost["portfolio"] = "equal_weighted"
    sw_cost = _cost_statistics(sw_r, sw_t, cost_rates_bps, periods_per_year); sw_cost["portfolio"] = "signal_weighted"
    costs = pd.concat([ew_cost, sw_cost], ignore_index=True)
    costs.insert(0, "lookback", lookback); costs.insert(1, "holding_horizon", horizon)
    return summary, costs, ew_w


def run_parameter_robustness(df, lookbacks=DEFAULT_LOOKBACKS, holding_horizons=DEFAULT_HOLDING_HORIZONS,
                             baseline_lookback=5, baseline_horizon=1, **kwargs):
    """Run lookback robustness and holding-period robustness as two predeclared experiments."""
    lookbacks, holding_horizons = validate_parameter_values(lookbacks, holding_horizons)
    if baseline_lookback not in lookbacks or baseline_horizon not in holding_horizons:
        raise ValueError("Baseline parameters must be included in their respective grids.")
    rows, costs = [], []
    for k in lookbacks:
        s, c, _ = evaluate_specification(df, k, baseline_horizon, **kwargs)
        s.update(experiment="lookback_robustness", baseline_specification=(k == baseline_lookback))
        rows.append(s); costs.append(c.assign(experiment="lookback_robustness"))
    for h in holding_horizons:
        s, c, _ = evaluate_specification(df, baseline_lookback, h, **kwargs)
        s.update(experiment="holding_period_robustness", baseline_specification=(h == baseline_horizon))
        rows.append(s); costs.append(c.assign(experiment="holding_period_robustness"))
    summary = pd.DataFrame(rows)
    cost = pd.concat(costs, ignore_index=True)
    metadata = pd.DataFrame([{
        "baseline_lookback": baseline_lookback, "baseline_holding_horizon": baseline_horizon,
        "lookbacks_tested": ",".join(map(str, lookbacks)),
        "holding_horizons_tested": ",".join(map(str, holding_horizons)),
        "interpretation": "Robustness test only; parameters are not selected using performance results."
    }])
    return summary, cost, metadata
