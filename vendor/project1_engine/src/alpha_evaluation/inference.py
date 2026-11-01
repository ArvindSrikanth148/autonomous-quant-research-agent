"""
Statistical inference for Information Coefficient (IC).

This module evaluates whether the average cross-sectional IC
is statistically different from zero.

The primary research hypothesis is:

    H0: E[IC_t] <= 0
    H1: E[IC_t] > 0

The module provides:

1. Conventional IID standard errors.
2. Newey-West / HAC standard errors.
3. One-sided hypothesis tests for positive IC.
4. Two-sided descriptive p-values.
5. Confidence intervals.
6. Autocorrelation diagnostics.
7. Effective sample-size diagnostics.

The primary inference method is HAC/Newey-West inference
because daily IC observations may be serially correlated
and heteroskedastic.

This module performs inference on an already-computed
daily IC time series. It does not calculate IC itself.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd


def validate_ic_series(
    ic_series: pd.Series,
    min_observations: int = 2,
) -> pd.Series:
    """
    Validate and clean an IC time series.

    Parameters
    ----------
    ic_series:
        Series containing one IC observation per date.

    min_observations:
        Minimum number of valid observations required.

    Returns
    -------
    pd.Series
        Clean numeric IC observations.

    Notes
    -----
    Missing IC observations are removed. This is expected
    when a particular date does not contain enough valid
    cross-sectional observations to calculate IC.
    """

    if not isinstance(ic_series, pd.Series):
        raise TypeError(
            "ic_series must be a pandas Series."
        )

    if min_observations < 2:
        raise ValueError(
            "min_observations must be at least 2."
        )

    values = pd.to_numeric(
        ic_series,
        errors="coerce",
    ).dropna()

    if values.empty:
        raise ValueError(
            "IC series contains no valid observations."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "IC series contains non-finite values."
        )

    if len(values) < min_observations:
        raise ValueError(
            f"IC series contains only {len(values)} "
            f"valid observations; at least "
            f"{min_observations} are required."
        )

    return values.astype(float)


def validate_hac_bandwidth(
    bandwidth: int,
) -> None:
    """
    Validate the Newey-West HAC bandwidth.
    """

    if not isinstance(bandwidth, int):
        raise TypeError(
            "bandwidth must be an integer."
        )

    if bandwidth < 1:
        raise ValueError(
            "bandwidth must be at least 1 for HAC inference."
        )


def calculate_mean_ic(
    ic_series: pd.Series,
) -> float:
    """
    Calculate the sample mean of the IC time series.

        mean_IC = (1/T) * sum(IC_t)
    """

    values = validate_ic_series(
        ic_series
    )

    return float(values.mean())


def calculate_ic_variance(
    ic_series: pd.Series,
) -> float:
    """
    Calculate the sample variance of the IC time series.

        s^2 =
        1/(T-1) * sum((IC_t - mean_IC)^2)
    """

    values = validate_ic_series(
        ic_series
    )

    return float(
        values.var(ddof=1)
    )


def calculate_iid_standard_error(
    ic_series: pd.Series,
) -> float:
    """
    Calculate the conventional IID standard error
    of the mean IC.

        SE(mean_IC) = s_IC / sqrt(T)

    This assumes that IC observations are independent
    over time.
    """

    values = validate_ic_series(
        ic_series
    )

    standard_deviation = values.std(
        ddof=1
    )

    return float(
        standard_deviation
        / np.sqrt(len(values))
    )


def calculate_autocovariance(
    ic_series: pd.Series,
    lag: int,
) -> float:
    """
    Calculate the sample autocovariance at a specified lag.

        gamma_k =
        1/T *
        sum(
            (IC_t - mean_IC)
            (IC_(t-k) - mean_IC)
        )

    Parameters
    ----------
    ic_series:
        IC time series.

    lag:
        Autocovariance lag.
    """

    values = validate_ic_series(
        ic_series
    )

    if not isinstance(lag, int):
        raise TypeError(
            "lag must be an integer."
        )

    if lag < 0:
        raise ValueError(
            "lag must be non-negative."
        )

    n = len(values)

    if lag >= n:
        raise ValueError(
            "lag must be smaller than the number "
            "of observations."
        )

    centered = (
        values.to_numpy()
        - values.mean()
    )

    if lag == 0:
        return float(
            np.mean(
                centered * centered
            )
        )

    return float(
        np.sum(
            centered[lag:]
            * centered[:-lag]
        )
        / n
    )


def calculate_autocorrelation(
    ic_series: pd.Series,
    lag: int,
) -> float:
    """
    Calculate the sample autocorrelation at a specified lag.

        rho_k = gamma_k / gamma_0
    """

    gamma_0 = calculate_autocovariance(
        ic_series,
        lag=0,
    )

    if gamma_0 <= 0:
        return np.nan

    gamma_k = calculate_autocovariance(
        ic_series,
        lag=lag,
    )

    return float(
        gamma_k / gamma_0
    )


def calculate_hac_variance_of_mean(
    ic_series: pd.Series,
    bandwidth: int,
) -> float:
    """
    Estimate the long-run variance of the sample mean
    using the Newey-West HAC estimator.

        Omega =
            gamma_0
            + 2 * sum(
                w_k * gamma_k
            )

    where:

        w_k = 1 - k / (L + 1)

    The variance of the sample mean is:

        Var(mean_IC) = Omega / T
    """

    values = validate_ic_series(
        ic_series
    )

    validate_hac_bandwidth(
        bandwidth
    )

    n = len(values)

    bandwidth = min(
        bandwidth,
        n - 1,
    )

    gamma_0 = calculate_autocovariance(
        values,
        lag=0,
    )

    long_run_variance = gamma_0

    for lag in range(
        1,
        bandwidth + 1,
    ):

        gamma_k = calculate_autocovariance(
            values,
            lag=lag,
        )

        weight = (
            1.0
            - lag / (bandwidth + 1)
        )

        long_run_variance += (
            2.0
            * weight
            * gamma_k
        )

    # Numerical noise can produce a tiny negative
    # value even though a variance must be non-negative.
    if long_run_variance < 0:

        if np.isclose(
            long_run_variance,
            0.0,
            atol=1e-12,
        ):
            long_run_variance = 0.0

        else:
            raise ValueError(
                "Estimated HAC long-run variance "
                "is negative."
            )

    return float(
        long_run_variance / n
    )


def calculate_hac_standard_error(
    ic_series: pd.Series,
    bandwidth: int,
) -> float:
    """
    Calculate the Newey-West / HAC standard error
    of the mean IC.
    """

    variance = calculate_hac_variance_of_mean(
        ic_series,
        bandwidth=bandwidth,
    )

    return float(
        np.sqrt(variance)
    )


def calculate_t_statistic(
    mean_ic: float,
    standard_error: float,
) -> float:
    """
    Calculate a t-style statistic for testing:

        H0: mean_IC = 0

        t = mean_IC / SE(mean_IC)
    """

    if not np.isfinite(mean_ic):
        raise ValueError(
            "mean_ic must be finite."
        )

    if not np.isfinite(standard_error):
        raise ValueError(
            "standard_error must be finite."
        )

    if standard_error < 0:
        raise ValueError(
            "Standard error cannot be negative."
        )

    if standard_error == 0:

        if mean_ic == 0:
            return np.nan

        return (
            np.inf
            if mean_ic > 0
            else -np.inf
        )

    return float(
        mean_ic / standard_error
    )


def calculate_one_sided_p_value(
    t_statistic: float,
) -> float:
    """
    Calculate the upper-tail normal-approximation
    p-value for:

        H1: mean_IC > 0
    """

    if np.isnan(t_statistic):
        return np.nan

    if t_statistic == np.inf:
        return 0.0

    if t_statistic == -np.inf:
        return 1.0

    normal = NormalDist()

    return float(
        1.0
        - normal.cdf(t_statistic)
    )


def calculate_two_sided_p_value(
    t_statistic: float,
) -> float:
    """
    Calculate a two-sided normal-approximation p-value.

    This is descriptive. The primary reversal hypothesis
    is directional and therefore uses the one-sided test.
    """

    if np.isnan(t_statistic):
        return np.nan

    if np.isinf(t_statistic):
        return 0.0

    normal = NormalDist()

    return float(
        2.0
        * (
            1.0
            - normal.cdf(
                abs(t_statistic)
            )
        )
    )


def calculate_confidence_interval(
    mean_ic: float,
    standard_error: float,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """
    Calculate a two-sided normal-approximation
    confidence interval for the mean IC.

        CI =
        mean_IC +/- z_(1-alpha/2) * SE
    """

    if not 0 < confidence_level < 1:
        raise ValueError(
            "confidence_level must be between 0 and 1."
        )

    if standard_error < 0:
        raise ValueError(
            "standard_error cannot be negative."
        )

    normal = NormalDist()

    critical_value = normal.inv_cdf(
        0.5
        + confidence_level / 2
    )

    margin = (
        critical_value
        * standard_error
    )

    return (
        float(mean_ic - margin),
        float(mean_ic + margin),
    )


def estimate_effective_sample_size(
    ic_series: pd.Series,
    max_lag: int,
) -> float:
    """
    Estimate an effective sample size using
    autocorrelation.

        T_eff =
        T /
        (1 + 2 * sum(rho_k))

    This is a diagnostic and is not a replacement
    for HAC inference.
    """

    values = validate_ic_series(
        ic_series
    )

    if not isinstance(max_lag, int):
        raise TypeError(
            "max_lag must be an integer."
        )

    if max_lag < 1:
        raise ValueError(
            "max_lag must be at least 1."
        )

    n = len(values)

    max_lag = min(
        max_lag,
        n - 1,
    )

    autocorrelations = []

    for lag in range(
        1,
        max_lag + 1,
    ):

        rho = calculate_autocorrelation(
            values,
            lag=lag,
        )

        if np.isfinite(rho):
            autocorrelations.append(rho)

    denominator = (
        1.0
        + 2.0
        * sum(autocorrelations)
    )

    if denominator <= 0:
        return float(n)

    return float(
        n / denominator
    )


def test_ic_significance(
    ic_series: pd.Series,
    bandwidth: int,
    alpha: float = 0.05,
    confidence_level: float = 0.95,
    min_observations: int = 30,
) -> dict[str, float | bool]:
    """
    Perform the primary directional IC significance test.

    Hypotheses:

        H0: E[IC_t] <= 0

        H1: E[IC_t] > 0

    HAC/Newey-West standard errors are used to account
    for serial correlation and heteroskedasticity.

    Parameters
    ----------
    ic_series:
        Daily IC time series.

    bandwidth:
        HAC bandwidth.

    alpha:
        Significance level.

    confidence_level:
        Confidence level for the reported confidence
        interval.

    min_observations:
        Minimum number of IC observations required.

    Returns
    -------
    dict
        Statistical results and rejection decision.
    """

    if not 0 < alpha < 1:
        raise ValueError(
            "alpha must be between 0 and 1."
        )

    if not 0 < confidence_level < 1:
        raise ValueError(
            "confidence_level must be between 0 and 1."
        )

    validate_hac_bandwidth(
        bandwidth
    )

    values = validate_ic_series(
        ic_series,
        min_observations=min_observations,
    )

    mean_ic = calculate_mean_ic(
        values
    )

    iid_se = calculate_iid_standard_error(
        values
    )

    hac_se = calculate_hac_standard_error(
        values,
        bandwidth=bandwidth,
    )

    iid_t = calculate_t_statistic(
        mean_ic,
        iid_se,
    )

    hac_t = calculate_t_statistic(
        mean_ic,
        hac_se,
    )

    hac_one_sided_p = (
        calculate_one_sided_p_value(
            hac_t
        )
    )

    hac_two_sided_p = (
        calculate_two_sided_p_value(
            hac_t
        )
    )

    ci_low, ci_high = (
        calculate_confidence_interval(
            mean_ic,
            hac_se,
            confidence_level=confidence_level,
        )
    )

    effective_sample_size = (
        estimate_effective_sample_size(
            values,
            max_lag=bandwidth,
        )
    )

    return {
        "mean_ic": float(mean_ic),
        "n_observations": float(len(values)),

        "iid_standard_error": float(
            iid_se
        ),

        "iid_t_statistic": float(
            iid_t
        ),

        "hac_standard_error": float(
            hac_se
        ),

        "hac_t_statistic": float(
            hac_t
        ),

        "hac_one_sided_p_value": float(
            hac_one_sided_p
        ),

        "hac_two_sided_p_value": float(
            hac_two_sided_p
        ),

        "confidence_interval_low": float(
            ci_low
        ),

        "confidence_interval_high": float(
            ci_high
        ),

        "effective_sample_size": float(
            effective_sample_size
        ),

        "hac_bandwidth": float(
            bandwidth
        ),

        "alpha": float(alpha),

        "confidence_level": float(
            confidence_level
        ),

        "reject_null": bool(
            hac_one_sided_p < alpha
        ),
    }
