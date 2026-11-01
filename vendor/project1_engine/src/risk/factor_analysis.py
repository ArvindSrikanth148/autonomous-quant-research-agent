from __future__ import annotations

import numpy as np
import pandas as pd

from src.risk.portfolio_risk import (
    calculate_market_beta,
    calculate_jensens_alpha,
)


def _align_factor_data(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Align portfolio and factor returns on common observations."""
    if not isinstance(portfolio_returns, pd.Series):
        raise TypeError("portfolio_returns must be a pandas Series.")

    if not isinstance(factor_returns, pd.DataFrame):
        raise TypeError("factor_returns must be a pandas DataFrame.")

    if factor_returns.empty:
        raise ValueError("factor_returns contains no observations.")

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

    return aligned


def calculate_factor_regression(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
) -> dict:
    """
    Estimate a linear factor model.

    Model
    -----
        R_p - R_f =
            alpha
            + beta_1 F_1
            + ... + beta_k F_k
            + epsilon

    Parameters
    ----------
    portfolio_returns : pd.Series
        Periodic portfolio returns.

    factor_returns : pd.DataFrame
        Periodic factor returns. Each column represents one factor.

    risk_free_rate : float
        Periodic risk-free rate.

    Returns
    -------
    dict
        alpha
        betas
        r_squared
        residuals
        fitted_returns
        observations
    """
    aligned = _align_factor_data(
        portfolio_returns,
        factor_returns,
    )

    excess_portfolio = (
        aligned["portfolio"] - risk_free_rate
    )

    X = aligned.drop(columns="portfolio")

    # Intercept = alpha.
    X_design = np.column_stack(
        [
            np.ones(len(X)),
            X.to_numpy(),
        ]
    )

    coefficients, _, _, _ = np.linalg.lstsq(
        X_design,
        excess_portfolio.to_numpy(),
        rcond=None,
    )

    alpha = float(coefficients[0])

    betas = pd.Series(
        coefficients[1:],
        index=X.columns,
        dtype=float,
    )

    fitted_excess = X_design @ coefficients

    residuals = (
        excess_portfolio.to_numpy()
        - fitted_excess
    )

    ss_res = float(
        np.sum(residuals ** 2)
    )

    ss_tot = float(
        np.sum(
            (
                excess_portfolio.to_numpy()
                - excess_portfolio.mean()
            )
            ** 2
        )
    )

    r_squared = (
        np.nan
        if ss_tot == 0
        else float(1.0 - ss_res / ss_tot)
    )

    fitted_returns = pd.Series(
        fitted_excess + risk_free_rate,
        index=aligned.index,
        name="fitted_return",
    )

    residual_series = pd.Series(
        residuals,
        index=aligned.index,
        name="residual",
    )

    return {
        "alpha": alpha,
        "betas": betas,
        "r_squared": r_squared,
        "residuals": residual_series,
        "fitted_returns": fitted_returns,
        "observations": len(aligned),
    }


def calculate_residual_returns(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
) -> pd.Series:
    """
    Calculate portfolio returns unexplained by the supplied factors.
    """
    result = calculate_factor_regression(
        portfolio_returns,
        factor_returns,
        risk_free_rate=risk_free_rate,
    )

    return result["residuals"]


def summarize_factor_exposure(
    portfolio_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """
    Create a compact table of alpha and factor exposures.
    """
    result = calculate_factor_regression(
        portfolio_returns,
        factor_returns,
        risk_free_rate=risk_free_rate,
    )

    rows = [
        {
            "factor": "alpha",
            "exposure": result["alpha"],
        }
    ]

    rows.extend(
        {
            "factor": factor,
            "exposure": beta,
        }
        for factor, beta in result["betas"].items()
    )

    summary = pd.DataFrame(rows)
    summary["r_squared"] = result["r_squared"]
    summary["observations"] = result["observations"]

    return summary


def calculate_market_factor_diagnostics(
    portfolio_returns: pd.Series,
    market_returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> dict:
    """
    Calculate market beta and Jensen's alpha using existing
    implementations from portfolio_risk.py.

    Also returns the market-model R-squared and residuals.
    """
    beta = calculate_market_beta(
        portfolio_returns,
        market_returns,
    )

    alpha = calculate_jensens_alpha(
        portfolio_returns,
        market_returns,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )

    regression = calculate_factor_regression(
        portfolio_returns,
        market_returns.to_frame("market"),
        risk_free_rate=risk_free_rate,
    )

    return {
        "beta": beta,
        "jensens_alpha": alpha,
        "r_squared": regression["r_squared"],
        "residuals": regression["residuals"],
        "observations": regression["observations"],
    }
