from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_return_series(
    returns: pd.Series,
    name: str = "returns",
) -> pd.Series:
    """
    Validate and clean a return series.

    Parameters
    ----------
    returns : pd.Series
        Periodic portfolio returns.

    name : str
        Name used in error messages.

    Returns
    -------
    pd.Series
        Numeric return series with missing observations removed.
    """

    if not isinstance(returns, pd.Series):
        raise TypeError(f"{name} must be a pandas Series.")

    result = pd.to_numeric(returns, errors="raise").dropna()

    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} must contain only finite values when present.")

    if result.empty:
        raise ValueError(
            f"{name} contains no valid observations."
        )

    return result


def calculate_annualized_volatility(
    returns: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate annualized volatility.

    Formula
    -------
        sigma_annual = sigma_periodic * sqrt(T)

    where T is the number of periods per year.
    """

    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year must be positive."
        )

    clean_returns = _validate_return_series(
        returns
    )

    return float(
        clean_returns.std(ddof=1)
        * np.sqrt(periods_per_year)
    )


def calculate_max_drawdown(
    returns: pd.Series,
) -> float:
    """
    Calculate maximum drawdown from periodic returns.

    Wealth index
    ------------
        W_t = product_{s <= t} (1 + R_s)

    Running maximum
    ---------------
        M_t = max_{u <= t} W_u

    Drawdown
    --------
        D_t = W_t / M_t - 1

    Maximum drawdown is min(D_t).
    """

    clean_returns = _validate_return_series(
        returns
    )

    wealth = (
        1.0 + clean_returns
    ).cumprod()

    running_max = wealth.cummax()

    drawdown = (
        wealth / running_max
        - 1.0
    )

    return float(drawdown.min())


def calculate_downside_deviation(
    returns: pd.Series,
    target_return: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate annualized downside deviation.

    Only returns below the target return contribute
    to downside risk.

        DD = sqrt(
            mean(
                min(R_t - target, 0)^2
            )
        )

    The periodic downside deviation is annualized
    by sqrt(periods_per_year).
    """

    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year must be positive."
        )

    clean_returns = _validate_return_series(
        returns
    )

    downside = np.minimum(
        clean_returns - target_return,
        0.0,
    )

    downside_deviation = np.sqrt(
        np.mean(downside ** 2)
    )

    return float(
        downside_deviation
        * np.sqrt(periods_per_year)
    )


def calculate_sortino_ratio(
    returns: pd.Series,
    target_return: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate the annualized Sortino ratio.

        Sortino =
            annualized excess return
            -----------------------
            annualized downside deviation

    The target return is the minimum acceptable
    periodic return.
    """

    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year must be positive."
        )

    clean_returns = _validate_return_series(
        returns
    )

    annualized_return = (
        clean_returns.mean()
        * periods_per_year
    )

    annualized_target = (
        target_return
        * periods_per_year
    )

    downside_deviation = (
        calculate_downside_deviation(
            clean_returns,
            target_return=target_return,
            periods_per_year=periods_per_year,
        )
    )

    if downside_deviation == 0:
        return np.nan

    return float(
        (
            annualized_return
            - annualized_target
        )
        / downside_deviation
    )


def calculate_market_beta(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """
    Calculate portfolio beta relative to a benchmark.

        beta =
            Cov(R_p, R_m)
            -------------
            Var(R_m)

    The two return series are aligned on their
    common index before estimation.
    """

    portfolio = _validate_return_series(
        portfolio_returns,
        name="portfolio_returns",
    )

    benchmark = _validate_return_series(
        benchmark_returns,
        name="benchmark_returns",
    )

    aligned = pd.concat(
        [
            portfolio.rename("portfolio"),
            benchmark.rename("benchmark"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    if len(aligned) < 2:
        raise ValueError(
            "At least two aligned observations are required."
        )

    benchmark_variance = (
        aligned["benchmark"]
        .var(ddof=1)
    )

    if benchmark_variance == 0:
        return np.nan

    covariance = (
        aligned["portfolio"]
        .cov(aligned["benchmark"])
    )

    return float(
        covariance / benchmark_variance
    )


def calculate_jensens_alpha(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate Jensen's alpha using a single-factor
    market model.

        R_p - R_f
            =
        alpha + beta(R_m - R_f) + epsilon

    The returned alpha is annualized.
    """

    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year must be positive."
        )

    portfolio = _validate_return_series(
        portfolio_returns,
        name="portfolio_returns",
    )

    benchmark = _validate_return_series(
        benchmark_returns,
        name="benchmark_returns",
    )

    aligned = pd.concat(
        [
            portfolio.rename("portfolio"),
            benchmark.rename("benchmark"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    if len(aligned) < 2:
        raise ValueError(
            "At least two aligned observations are required."
        )

    portfolio_excess = (
        aligned["portfolio"]
        - risk_free_rate
    )

    benchmark_excess = (
        aligned["benchmark"]
        - risk_free_rate
    )

    benchmark_variance = (
        benchmark_excess.var(ddof=1)
    )

    if benchmark_variance == 0:
        return np.nan

    beta = (
        portfolio_excess.cov(
            benchmark_excess
        )
        / benchmark_variance
    )

    periodic_alpha = (
        portfolio_excess.mean()
        - beta
        * benchmark_excess.mean()
    )

    return float(
        periodic_alpha
        * periods_per_year
    )


def calculate_weight_concentration(
    weights: pd.Series,
) -> float:
    """
    Calculate the Herfindahl-Hirschman Index (HHI)
    of absolute portfolio weights.

        HHI = sum_i p_i^2

    where

        p_i = |w_i| / sum_j |w_j|

    A larger value indicates greater concentration.
    """

    if not isinstance(weights, pd.Series):
        raise TypeError(
            "weights must be a pandas Series."
        )

    clean_weights = pd.to_numeric(
        weights,
        errors="coerce",
    ).dropna()

    absolute_weights = clean_weights.abs()

    total_exposure = absolute_weights.sum()

    if total_exposure <= 0:
        return np.nan

    proportions = (
        absolute_weights
        / total_exposure
    )

    return float(
        (proportions ** 2).sum()
    )


def calculate_exposure_statistics(
    weights: pd.Series,
) -> dict:
    """
    Calculate basic portfolio exposure statistics.

    Returns
    -------
    dict
        net_exposure
        gross_exposure
        long_exposure
        short_exposure
        weight_hhi
    """

    if not isinstance(weights, pd.Series):
        raise TypeError(
            "weights must be a pandas Series."
        )

    clean_weights = pd.to_numeric(
        weights,
        errors="coerce",
    ).dropna()

    long_exposure = (
        clean_weights
        .clip(lower=0.0)
        .sum()
    )

    short_exposure = (
        -clean_weights
        .clip(upper=0.0)
        .sum()
    )

    gross_exposure = (
        clean_weights.abs().sum()
    )

    net_exposure = (
        clean_weights.sum()
    )

    return {
        "net_exposure": float(
            net_exposure
        ),
        "gross_exposure": float(
            gross_exposure
        ),
        "long_exposure": float(
            long_exposure
        ),
        "short_exposure": float(
            short_exposure
        ),
        "weight_hhi": calculate_weight_concentration(
            clean_weights
        ),
    }
