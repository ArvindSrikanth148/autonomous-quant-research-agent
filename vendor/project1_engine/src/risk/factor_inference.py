"""
HAC / Newey-West inference for factor regressions.

This module evaluates whether estimated factor-regression coefficients,
especially alpha, are statistically different from zero when regression
residuals may exhibit heteroskedasticity and serial correlation.

Regression:

    R_p,t - R_f,t = alpha + beta' F_t + epsilon_t

The coefficient estimates come from OLS. The covariance matrix is estimated
with the Newey-West HAC estimator using Bartlett weights.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from src.risk.factor_analysis import calculate_factor_regression


def _validate_regression_inputs(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float,
    bandwidth: int,
) -> None:
    """Validate inputs for HAC factor-regression inference."""

    if not isinstance(portfolio_returns, pd.Series):
        raise TypeError("portfolio_returns must be a pandas Series.")

    if not isinstance(factor_returns, pd.DataFrame):
        raise TypeError("factor_returns must be a pandas DataFrame.")

    if factor_returns.empty:
        raise ValueError("factor_returns cannot be empty.")

    if not np.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite.")

    if bandwidth < 0:
        raise ValueError("bandwidth must be non-negative.")


def _align_factor_data(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float,
) -> pd.DataFrame:
    """Align portfolio and factor observations on their common dates."""

    portfolio = pd.to_numeric(
        portfolio_returns,
        errors="coerce",
    ).rename("portfolio")

    factors = factor_returns.apply(
        pd.to_numeric,
        errors="coerce",
    )

    aligned = pd.concat(
        [portfolio, factors],
        axis=1,
        join="inner",
    ).dropna()

    if len(aligned) < 2:
        raise ValueError(
            "At least two aligned observations are required."
        )

    if aligned.shape[1] < 2:
        raise ValueError(
            "At least one factor is required."
        )

    return aligned


def _newey_west_covariance(
    design_matrix: np.ndarray,
    residuals: np.ndarray,
    bandwidth: int,
) -> np.ndarray:
    """
    Estimate the HAC covariance matrix of OLS coefficients.

    Bartlett weights are used:

        w_l = 1 - l / (L + 1)

    The covariance estimator is:

        V_HAC = (X'X)^(-1) S (X'X)^(-1)

    where S contains the lagged residual cross-products.
    """

    n_observations, n_parameters = design_matrix.shape

    if n_observations <= n_parameters:
        raise ValueError(
            "At least one more observation than regression parameter is required."
        )

    bandwidth = min(int(bandwidth), n_observations - 1)

    xtx_inverse = np.linalg.pinv(
        design_matrix.T @ design_matrix
    )

    scores = design_matrix * residuals[:, None]

    meat = scores.T @ scores

    for lag in range(1, bandwidth + 1):
        weight = 1.0 - lag / (bandwidth + 1.0)

        gamma = (
            scores[lag:].T
            @ scores[:-lag]
        )

        meat += weight * (
            gamma + gamma.T
        )

    covariance = (
        xtx_inverse
        @ meat
        @ xtx_inverse
    )

    return covariance


def _coefficient_statistics(
    coefficients: np.ndarray,
    covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate HAC standard errors, t-statistics, and two-sided p-values."""

    diagonal = np.clip(
        np.diag(covariance),
        a_min=0.0,
        a_max=None,
    )

    standard_errors = np.sqrt(diagonal)

    t_statistics = np.full_like(
        coefficients,
        np.nan,
        dtype=float,
    )

    nonzero = standard_errors > 0

    t_statistics[nonzero] = (
        coefficients[nonzero]
        / standard_errors[nonzero]
    )

    zero_se = ~nonzero
    t_statistics[
        zero_se & (coefficients > 0)
    ] = np.inf
    t_statistics[
        zero_se & (coefficients < 0)
    ] = -np.inf
    t_statistics[
        zero_se & (coefficients == 0)
    ] = np.nan

    normal = NormalDist()

    p_values = np.full_like(
        t_statistics,
        np.nan,
        dtype=float,
    )

    finite = np.isfinite(t_statistics)

    p_values[finite] = np.array(
        [
            2.0 * (1.0 - normal.cdf(abs(value)))
            for value in t_statistics[finite]
        ]
    )

    p_values[t_statistics == np.inf] = 0.0
    p_values[t_statistics == -np.inf] = 0.0

    return (
        standard_errors,
        t_statistics,
        p_values,
    )


def calculate_factor_hac_inference(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    bandwidth: int = 5,
    confidence_level: float = 0.95,
) -> dict:
    """
    Perform OLS factor regression with Newey-West/HAC inference.

    Returns coefficient estimates and HAC standard errors for alpha
    and every factor beta.

    Hypothesis for each coefficient:

        H0: coefficient = 0

    Parameters
    ----------
    portfolio_returns:
        Portfolio return series indexed by date.

    factor_returns:
        Factor return DataFrame indexed by date.

    risk_free_rate:
        Periodic risk-free return.

    bandwidth:
        Maximum lag used in the HAC covariance estimator.

    confidence_level:
        Confidence level for coefficient confidence intervals.
    """

    _validate_regression_inputs(
        portfolio_returns,
        factor_returns,
        risk_free_rate,
        bandwidth,
    )

    if not 0 < confidence_level < 1:
        raise ValueError(
            "confidence_level must be between 0 and 1."
        )

    aligned = _align_factor_data(
        portfolio_returns,
        factor_returns,
        risk_free_rate,
    )

    excess_returns = (
        aligned["portfolio"]
        - risk_free_rate
    )

    factors = aligned.drop(
        columns="portfolio"
    )

    design_matrix = np.column_stack(
        [
            np.ones(len(factors)),
            factors.to_numpy(),
        ]
    )

    coefficients, _, _, _ = np.linalg.lstsq(
        design_matrix,
        excess_returns.to_numpy(),
        rcond=None,
    )

    fitted = design_matrix @ coefficients
    residuals = (
        excess_returns.to_numpy()
        - fitted
    )

    covariance = _newey_west_covariance(
        design_matrix=design_matrix,
        residuals=residuals,
        bandwidth=bandwidth,
    )

    standard_errors, t_statistics, p_values = (
        _coefficient_statistics(
            coefficients,
            covariance,
        )
    )

    critical_value = NormalDist().inv_cdf(
        0.5 + confidence_level / 2.0
    )

    confidence_low = (
        coefficients
        - critical_value * standard_errors
    )

    confidence_high = (
        coefficients
        + critical_value * standard_errors
    )

    names = ["alpha", *factors.columns.tolist()]

    coefficient_table = pd.DataFrame(
        {
            "coefficient": coefficients,
            "hac_standard_error": standard_errors,
            "t_statistic": t_statistics,
            "p_value_two_sided": p_values,
            "confidence_interval_lower": confidence_low,
            "confidence_interval_upper": confidence_high,
        },
        index=names,
    )

    return {
        "coefficients": pd.Series(
            coefficients,
            index=names,
            dtype=float,
        ),
        "standard_errors": pd.Series(
            standard_errors,
            index=names,
            dtype=float,
        ),
        "t_statistics": pd.Series(
            t_statistics,
            index=names,
            dtype=float,
        ),
        "p_values": pd.Series(
            p_values,
            index=names,
            dtype=float,
        ),
        "confidence_interval": pd.DataFrame(
            {
                "lower": confidence_low,
                "upper": confidence_high,
            },
            index=names,
        ),
        "coefficient_table": coefficient_table,
        "residuals": pd.Series(
            residuals,
            index=aligned.index,
            name="residual",
        ),
        "observations": len(aligned),
        "bandwidth": min(
            bandwidth,
            len(aligned) - 1,
        ),
    }


def summarize_factor_hac_inference(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    bandwidth: int = 5,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """Return a compact coefficient-level HAC inference table."""

    result = calculate_factor_hac_inference(
        portfolio_returns=portfolio_returns,
        factor_returns=factor_returns,
        risk_free_rate=risk_free_rate,
        bandwidth=bandwidth,
        confidence_level=confidence_level,
    )

    table = result["coefficient_table"].reset_index()
    table = table.rename(
        columns={"index": "factor"}
    )

    table["observations"] = result["observations"]
    table["bandwidth"] = result["bandwidth"]

    return table


def compare_factor_alpha_to_zero(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    bandwidth: int = 5,
    confidence_level: float = 0.95,
) -> dict:
    """
    Extract the HAC inference relevant specifically to factor alpha.

    The null hypothesis is:

        H0: alpha = 0

    The result includes the periodic alpha and its HAC inference.
    """

    result = calculate_factor_hac_inference(
        portfolio_returns=portfolio_returns,
        factor_returns=factor_returns,
        risk_free_rate=risk_free_rate,
        bandwidth=bandwidth,
        confidence_level=confidence_level,
    )

    alpha_row = result["coefficient_table"].loc["alpha"]

    return {
        "alpha": float(alpha_row["coefficient"]),
        "hac_standard_error": float(
            alpha_row["hac_standard_error"]
        ),
        "t_statistic": float(
            alpha_row["t_statistic"]
        ),
        "p_value_two_sided": float(
            alpha_row["p_value_two_sided"]
        ),
        "confidence_interval_lower": float(
            alpha_row["confidence_interval_lower"]
        ),
        "confidence_interval_upper": float(
            alpha_row["confidence_interval_upper"]
        ),
        "observations": result["observations"],
        "bandwidth": result["bandwidth"],
    }
