"""
Statistical inference for conditional alpha analysis.

This module evaluates whether the mean conditional IC differs
from zero and whether conditional IC differs between states.

The primary time-series observations are daily conditional ICs:

    IC_(t,s)

where s denotes a state such as high/low volatility,
high/low liquidity, or high/low volume.

Inference uses HAC standard errors to account for
heteroskedasticity and serial correlation.

For state comparisons, the daily IC difference is constructed:

    D_t = IC_(t,A) - IC_(t,B)

and HAC inference is performed directly on D_t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def validate_ic_series(
    ic_series: pd.Series,
) -> pd.Series:
    """
    Remove missing values and validate an IC time series.

    Returns
    -------
    pd.Series
        Clean numerical IC observations.
    """

    cleaned = pd.to_numeric(
        ic_series,
        errors="coerce",
    ).dropna()

    if cleaned.empty:
        raise ValueError(
            "IC series contains no valid observations."
        )

    return cleaned


def calculate_mean_ic(
    ic_series: pd.Series,
) -> float:
    """
    Calculate the mean conditional IC.

        mean_IC = (1/T) * sum(IC_t)
    """

    ic = validate_ic_series(ic_series)

    return float(ic.mean())


def calculate_iid_standard_error(
    ic_series: pd.Series,
) -> float:
    """
    Calculate the conventional IID standard error.

        SE = s / sqrt(T)

    This is provided as a diagnostic.

    Primary inference should use HAC standard errors.
    """

    ic = validate_ic_series(ic_series)

    n = len(ic)

    if n < 2:
        return np.nan

    return float(
        ic.std(ddof=1) / np.sqrt(n)
    )


def calculate_hac_variance(
    ic_series: pd.Series,
    max_lag: int,
) -> float:
    """
    Estimate the long-run variance of the IC time series
    using a Bartlett-kernel HAC estimator.

    Omega =
        gamma_0
        + 2 * sum_{k=1}^L
          w_k * gamma_k

    where:

        w_k = 1 - k/(L+1)

    and gamma_k is the sample autocovariance at lag k.
    """

    ic = validate_ic_series(ic_series)

    if max_lag < 0:
        raise ValueError(
            "max_lag must be non-negative."
        )

    n = len(ic)

    if n < 2:
        return np.nan

    centered = ic - ic.mean()

    gamma_0 = np.mean(
        centered * centered
    )

    hac_variance = gamma_0

    for lag in range(
        1,
        min(max_lag, n - 1) + 1,
    ):

        gamma_k = np.mean(
            centered.iloc[lag:].to_numpy()
            * centered.iloc[:-lag].to_numpy()
        )

        weight = 1.0 - (
            lag / (max_lag + 1)
        )

        hac_variance += (
            2.0
            * weight
            * gamma_k
        )

    return float(
        max(hac_variance, 0.0)
    )


def calculate_hac_standard_error(
    ic_series: pd.Series,
    max_lag: int,
) -> float:
    """
    Calculate the HAC standard error of the mean IC.

        SE_HAC = sqrt(Omega / T)
    """

    ic = validate_ic_series(ic_series)

    hac_variance = calculate_hac_variance(
        ic,
        max_lag=max_lag,
    )

    if not np.isfinite(hac_variance):
        return np.nan

    return float(
        np.sqrt(
            hac_variance / len(ic)
        )
    )


def calculate_t_statistic(
    estimate: float,
    standard_error: float,
) -> float:
    """
    Calculate a t-style statistic.

        t = estimate / standard_error
    """

    if not np.isfinite(standard_error):
        return np.nan

    if standard_error <= 0:
        return np.nan

    return float(
        estimate / standard_error
    )


def calculate_one_sided_p_value(
    t_statistic: float,
) -> float:
    """
    Calculate the upper-tail normal-approximation p-value.

        p = 1 - Phi(t)

    This is appropriate for a directional hypothesis where
    the alternative is that the mean IC is positive.
    """

    if not np.isfinite(t_statistic):
        return np.nan

    return float(
        1.0 - norm.cdf(t_statistic)
    )


def calculate_two_sided_p_value(
    t_statistic: float,
) -> float:
    """
    Calculate the two-sided normal-approximation p-value.

        p = 2 * (1 - Phi(|t|))

    This is used when testing whether two states differ
    in either direction.
    """

    if not np.isfinite(t_statistic):
        return np.nan

    return float(
        2.0 * (1.0 - norm.cdf(abs(t_statistic)))
    )


def calculate_confidence_interval(
    estimate: float,
    standard_error: float,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """
    Calculate a normal-approximation confidence interval.

        estimate +/- z_(alpha/2) * SE
    """

    if not 0 < confidence_level < 1:
        raise ValueError(
            "confidence_level must be between 0 and 1."
        )

    if not np.isfinite(standard_error):
        return np.nan, np.nan

    alpha = 1.0 - confidence_level

    critical_value = norm.ppf(
        1.0 - alpha / 2.0
    )

    lower = (
        estimate
        - critical_value * standard_error
    )

    upper = (
        estimate
        + critical_value * standard_error
    )

    return float(lower), float(upper)


def infer_mean_ic(
    ic_series: pd.Series,
    max_lag: int = 5,
    confidence_level: float = 0.95,
) -> dict:
    """
    Perform inference on the mean conditional IC.

    Hypothesis:

        H0: E[IC] <= 0
        H1: E[IC] > 0

    Primary standard error:
        HAC standard error.

    Returns
    -------
    dict
        Mean IC, IID SE, HAC SE, t-statistic,
        one-sided p-value, confidence interval,
        and sample size.
    """

    ic = validate_ic_series(ic_series)

    mean_ic = calculate_mean_ic(ic)

    iid_se = calculate_iid_standard_error(ic)

    hac_se = calculate_hac_standard_error(
        ic,
        max_lag=max_lag,
    )

    t_stat = calculate_t_statistic(
        mean_ic,
        hac_se,
    )

    p_value = calculate_one_sided_p_value(
        t_stat,
    )

    ci_lower, ci_upper = (
        calculate_confidence_interval(
            mean_ic,
            hac_se,
            confidence_level=confidence_level,
        )
    )

    return {
        "mean_ic": mean_ic,
        "iid_se": iid_se,
        "hac_se": hac_se,
        "t_statistic": t_stat,
        "p_value_one_sided": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_dates": len(ic),
        "max_lag": max_lag,
    }


def align_state_ic_series(
    ic_a: pd.Series,
    ic_b: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """
    Align two state-specific IC time series on their
    common dates.

    The state comparison is based only on dates for which
    both state-specific IC values are available.

    Returns
    -------
    tuple[pd.Series, pd.Series]
        Aligned IC series for state A and state B.
    """

    a = pd.to_numeric(
        ic_a,
        errors="coerce",
    )

    b = pd.to_numeric(
        ic_b,
        errors="coerce",
    )

    aligned = pd.concat(
        [a.rename("ic_a"), b.rename("ic_b")],
        axis=1,
        join="inner",
    ).dropna()

    if aligned.empty:
        raise ValueError(
            "State IC series have no common valid dates."
        )

    return (
        aligned["ic_a"],
        aligned["ic_b"],
    )


def calculate_state_difference(
    ic_a: pd.Series,
    ic_b: pd.Series,
) -> float:
    """
    Calculate the difference between two mean conditional ICs.

        Delta IC =
            mean(IC_A) - mean(IC_B)
    """

    aligned_a, aligned_b = (
        align_state_ic_series(
            ic_a,
            ic_b,
        )
    )

    mean_a = calculate_mean_ic(
        aligned_a
    )

    mean_b = calculate_mean_ic(
        aligned_b
    )

    return float(
        mean_a - mean_b
    )


def calculate_daily_state_difference(
    ic_a: pd.Series,
    ic_b: pd.Series,
) -> pd.Series:
    """
    Construct the daily difference between two
    state-specific IC series.

        D_t = IC_(t,A) - IC_(t,B)

    This preserves the time dimension required for
    HAC inference.
    """

    aligned_a, aligned_b = (
        align_state_ic_series(
            ic_a,
            ic_b,
        )
    )

    difference = (
        aligned_a - aligned_b
    )

    difference.name = "ic_difference"

    return difference


def infer_state_difference(
    ic_a: pd.Series,
    ic_b: pd.Series,
    max_lag: int = 5,
    confidence_level: float = 0.95,
) -> dict:
    """
    Test whether the mean conditional IC differs
    between two states.

    Hypothesis:

        H0:
            E[IC_A] - E[IC_B] = 0

        H1:
            E[IC_A] - E[IC_B] != 0

    The daily difference is:

        D_t = IC_(t,A) - IC_(t,B)

    HAC inference is then performed on D_t.

    Returns
    -------
    dict
        Mean IC for each state, difference in mean IC,
        IID SE, HAC SE, t-statistic, two-sided p-value,
        confidence interval, number of common dates,
        and maximum HAC lag.
    """

    difference = calculate_daily_state_difference(
        ic_a,
        ic_b,
    )

    mean_difference = calculate_mean_ic(
        difference
    )

    iid_se = calculate_iid_standard_error(
        difference
    )

    hac_se = calculate_hac_standard_error(
        difference,
        max_lag=max_lag,
    )

    t_stat = calculate_t_statistic(
        mean_difference,
        hac_se,
    )

    p_value = calculate_two_sided_p_value(
        t_stat
    )

    ci_lower, ci_upper = (
        calculate_confidence_interval(
            mean_difference,
            hac_se,
            confidence_level=confidence_level,
        )
    )

    aligned_a, aligned_b = (
        align_state_ic_series(
            ic_a,
            ic_b,
        )
    )

    mean_a = calculate_mean_ic(
        aligned_a
    )

    mean_b = calculate_mean_ic(
        aligned_b
    )

    return {
        "mean_ic_a": mean_a,
        "mean_ic_b": mean_b,
        "mean_ic_difference": mean_difference,
        "iid_se": iid_se,
        "hac_se": hac_se,
        "t_statistic": t_stat,
        "p_value_two_sided": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_common_dates": len(difference),
        "max_lag": max_lag,
    }


def infer_interaction_coefficient_series(
    daily_results: pd.DataFrame,
    coefficient_column: str = "interaction_coefficient",
    max_lag: int = 5,
    confidence_level: float = 0.95,
) -> dict:
    """
    Perform HAC inference on a time series of daily interaction
    coefficients from the cross-sectional conditional regression.

    The daily interaction coefficient is:

        delta_t

    from

        R_(i,t+1) = alpha_t
                    + beta_t S_(i,t)
                    + gamma_t Z_(i,t)
                    + delta_t S_(i,t) Z_(i,t)
                    + epsilon_(i,t+1)

    The hypothesis is:

        H0: E[delta_t] = 0
        H1: E[delta_t] != 0

    HAC/Newey-West standard errors are used because the estimated
    interaction coefficients form a time series and may be serially
    correlated and heteroskedastic.

    Parameters
    ----------
    daily_results:
        Output from calculate_daily_interaction_coefficients().

    coefficient_column:
        Column containing the daily interaction coefficient.

    max_lag:
        Maximum HAC lag.

    confidence_level:
        Confidence level for the two-sided interval.

    Returns
    -------
    dict
        Mean interaction coefficient, IID SE, HAC SE, t-statistic,
        two-sided p-value, confidence interval, sample size and
        HAC lag.
    """

    if coefficient_column not in daily_results.columns:
        raise ValueError(
            f"Missing interaction coefficient column: {coefficient_column}"
        )

    if max_lag < 0:
        raise ValueError("max_lag must be non-negative.")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    coefficients = validate_ic_series(
        daily_results[coefficient_column]
    )

    mean_interaction = calculate_mean_ic(
        coefficients
    )

    iid_se = calculate_iid_standard_error(
        coefficients
    )

    hac_se = calculate_hac_standard_error(
        coefficients,
        max_lag=max_lag,
    )

    t_statistic = calculate_t_statistic(
        mean_interaction,
        hac_se,
    )

    p_value = calculate_two_sided_p_value(
        t_statistic,
    )

    ci_lower, ci_upper = calculate_confidence_interval(
        mean_interaction,
        hac_se,
        confidence_level=confidence_level,
    )

    return {
        "mean_interaction": mean_interaction,
        "iid_standard_error": iid_se,
        "hac_standard_error": hac_se,
        "t_statistic": t_statistic,
        "p_value_two_sided": p_value,
        "confidence_interval_lower": ci_lower,
        "confidence_interval_upper": ci_upper,
        "n_dates": len(coefficients),
        "max_lag": max_lag,
        "confidence_level": confidence_level,
    }
