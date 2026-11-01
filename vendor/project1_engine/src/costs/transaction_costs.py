from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_cost_rate(cost_rate: float) -> float:
    """
    Validate and return a proportional transaction-cost rate.

    The rate is expressed as a decimal fraction of traded notional.

    Examples
    --------
    10 bps = 0.001
    25 bps = 0.0025
    """

    if not isinstance(cost_rate, (int, float, np.integer, np.floating)):
        raise TypeError(
            "cost_rate must be a numeric scalar."
        )

    cost_rate = float(cost_rate)

    if not np.isfinite(cost_rate):
        raise ValueError(
            "cost_rate must be finite."
        )

    if cost_rate < 0:
        raise ValueError(
            "cost_rate cannot be negative."
        )

    return cost_rate


def calculate_transaction_costs(
    turnover: pd.Series,
    cost_rate: float,
) -> pd.Series:
    """
    Calculate daily transaction costs from one-way turnover.

    Parameters
    ----------
    turnover:
        One-way portfolio turnover:

            TO_t = 1/2 * sum_i |w_i,t - w_i,t-1|

        A value of 1.0 therefore represents 100% one-way
        portfolio turnover.

    cost_rate:
        Cost per unit of one-way turnover, expressed as a
        decimal fraction.

        Example:
            10 bps = 0.001

    Returns
    -------
    pd.Series
        Transaction cost as a fraction of portfolio NAV.

    Formula
    -------
        TC_t = cost_rate * TO_t
    """

    if not isinstance(turnover, pd.Series):
        raise TypeError(
            "turnover must be a pandas Series."
        )

    cost_rate = _validate_cost_rate(cost_rate)

    values = pd.to_numeric(
        turnover,
        errors="coerce",
    )

    if (values.dropna() < 0).any():
        raise ValueError(
            "turnover cannot contain negative values."
        )

    return values * cost_rate


def calculate_net_returns(
    gross_returns: pd.Series,
    transaction_costs: pd.Series,
) -> pd.Series:
    """
    Calculate net portfolio returns after transaction costs.

    Parameters
    ----------
    gross_returns:
        Gross portfolio return series.

    transaction_costs:
        Transaction costs expressed as fractions of portfolio NAV.

    Returns
    -------
    pd.Series
        Net portfolio return series.

    Formula
    -------
        R_net,t = R_gross,t - TC_t
    """

    if not isinstance(gross_returns, pd.Series):
        raise TypeError(
            "gross_returns must be a pandas Series."
        )

    if not isinstance(transaction_costs, pd.Series):
        raise TypeError(
            "transaction_costs must be a pandas Series."
        )

    gross = pd.to_numeric(
        gross_returns,
        errors="coerce",
    )

    costs = pd.to_numeric(
        transaction_costs,
        errors="coerce",
    )

    if not gross.index.equals(costs.index):
        raise ValueError(
            "gross_returns and transaction_costs must have "
            "identical indices."
        )

    return gross - costs


def calculate_net_portfolio_returns(
    gross_returns: pd.Series,
    turnover: pd.Series,
    cost_rate: float,
) -> pd.Series:
    """
    Calculate net portfolio returns directly from gross returns,
    turnover and a proportional transaction-cost rate.

    This is a convenience wrapper around:

        calculate_transaction_costs()
        calculate_net_returns()
    """

    transaction_costs = calculate_transaction_costs(
        turnover=turnover,
        cost_rate=cost_rate,
    )

    return calculate_net_returns(
        gross_returns=gross_returns,
        transaction_costs=transaction_costs,
    )


def calculate_break_even_cost_rate(
    incremental_returns: pd.Series,
    turnover: pd.Series,
) -> float:
    """
    Calculate the proportional transaction-cost rate at which
    the mean incremental return reaches zero.

    Parameters
    ----------
    incremental_returns:
        Daily conditional-minus-baseline portfolio returns.

    turnover:
        Daily turnover associated with the incremental strategy.

    Returns
    -------
    float
        Break-even cost rate as a decimal fraction.

    Formula
    -------
        c* = mean(incremental_return) / mean(turnover)

    Interpretation
    --------------
    If actual average transaction cost per unit of turnover
    exceeds c*, the incremental return is eliminated under
    the linear cost model.
    """

    if not isinstance(incremental_returns, pd.Series):
        raise TypeError(
            "incremental_returns must be a pandas Series."
        )

    if not isinstance(turnover, pd.Series):
        raise TypeError(
            "turnover must be a pandas Series."
        )

    incremental = pd.to_numeric(
        incremental_returns,
        errors="coerce",
    )

    turnover_values = pd.to_numeric(
        turnover,
        errors="coerce",
    )

    aligned = pd.concat(
        [
            incremental.rename("incremental_return"),
            turnover_values.rename("turnover"),
        ],
        axis=1,
    ).dropna()

    if aligned.empty:
        raise ValueError(
            "No overlapping valid observations."
        )

    mean_turnover = aligned["turnover"].mean()

    if mean_turnover <= 0:
        raise ValueError(
            "Mean turnover must be positive."
        )

    return float(
        aligned["incremental_return"].mean()
        / mean_turnover
    )


def summarize_transaction_costs(
    turnover: pd.Series,
    cost_rate: float,
    periods_per_year: int = 252,
) -> dict:
    """
    Summarize transaction-cost exposure under a proportional
    cost model.

    Returns
    -------
    dict
        Mean daily cost, median daily cost, 95th percentile
        daily cost, annualized cost approximation, mean turnover,
        cost rate and number of observations.

    Annualized cost is an approximation:

        mean_daily_cost * periods_per_year
    """

    if not isinstance(turnover, pd.Series):
        raise TypeError(
            "turnover must be a pandas Series."
        )

    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year must be positive."
        )

    cost_rate = _validate_cost_rate(cost_rate)

    costs = calculate_transaction_costs(
        turnover=turnover,
        cost_rate=cost_rate,
    ).dropna()

    if costs.empty:
        raise ValueError(
            "No valid turnover observations."
        )

    turnover_values = pd.to_numeric(
        turnover,
        errors="coerce",
    ).dropna()

    return {
        "cost_rate": cost_rate,
        "mean_daily_cost": float(costs.mean()),
        "median_daily_cost": float(costs.median()),
        "p95_daily_cost": float(costs.quantile(0.95)),
        "annualized_cost": float(
            costs.mean() * periods_per_year
        ),
        "mean_daily_turnover": float(
            turnover_values.mean()
        ),
        "n_periods": int(len(costs)),
    }