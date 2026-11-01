
"""
Placebo / permutation tests for the canonical NIFTY 100 reversal experiment.

Purpose
-------
Test whether the observed reversal_5d signal-return relationship and the
resulting long-short portfolio performance could plausibly arise when the
cross-sectional mapping between today's signal and tomorrow's return is
destroyed.

This module is deliberately aligned with the successful NB04 specification:

    - Universe: NIFTY 100 research panel only
    - Development sample: 2015-01-01 through 2021-12-31
    - Baseline signal: reversal_5d
    - Forecast return: forward_return_1d
    - Q10 long / Q1 short
    - Q2-Q9 zero
    - Gross exposure = 1.0
    - Two portfolio constructions:
        1. equal-weighted
        2. signal-magnitude weighted

Permutation design
------------------
For each trading date independently, the observed reversal_5d values are
randomly permuted across the securities available on that date. This preserves
the cross-sectional distribution of the signal on every date while destroying
the mapping from signal to subsequent return.

The same permuted signal is used for both IC and portfolio calculations.

The primary placebo statistic is an empirical one-sided p-value:

    p = (1 + number(null_stat >= observed_stat)) / (B + 1)

for a positive-alpha alternative.

This is a falsification test, not a new signal-selection exercise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence
import math

import numpy as np
import pandas as pd

from src.data.features.returns import add_return_features
from src.signals.reversal import add_reversal_signals


DEFAULT_START_DATE = pd.Timestamp("2015-01-01")
DEFAULT_END_DATE = pd.Timestamp("2021-12-31")
DEFAULT_SIGNAL = "reversal_5d"
DEFAULT_FORWARD_RETURN = "forward_return_1d"
DEFAULT_N_QUANTILES = 10
DEFAULT_GROSS_EXPOSURE = 1.0
DEFAULT_HAC_MAX_LAG = 5
DEFAULT_PERIODS_PER_YEAR = 252
DEFAULT_N_PERMUTATIONS = 1000
DEFAULT_RANDOM_SEED = 42


def prepare_placebo_panel(
    panel: pd.DataFrame,
    *,
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp = DEFAULT_END_DATE,
) -> pd.DataFrame:
    """
    Prepare the NIFTY 100 development panel using the same core signal/return
    construction used by NB04.

    The date restriction is applied before feature construction, matching NB04.
    No new price download or corporate-action adjustment is performed.
    """
    required = {
        "Date",
        "Symbol",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Close_adjusted",
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"Research panel is missing required columns: {missing}")

    df = panel.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Symbol"] = (
        df["Symbol"].astype(str).str.strip().str.upper()
    )

    df = df.loc[
        (df["Date"] >= pd.Timestamp(start_date))
        & (df["Date"] <= pd.Timestamp(end_date))
    ].copy()

    df = (
        df.sort_values(["Symbol", "Date"])
        .reset_index(drop=True)
    )

    if df.duplicated(["Date", "Symbol"]).any():
        raise ValueError("Duplicate Date/Symbol observations found.")

    df = add_return_features(
        df,
        price_column="Close_adjusted",
        periods=(1, 2, 3, 5, 10),
    )

    df = add_reversal_signals(
        df,
        lookback_periods=(1, 2, 3, 5, 10),
    )

    # Exact NB04 dependent variable construction.
    df["forward_return_1d"] = (
        df.groupby("Symbol")["Close_adjusted"].shift(-1)
        / df["Close_adjusted"]
        - 1.0
    )

    required_outputs = {
        DEFAULT_SIGNAL,
        DEFAULT_FORWARD_RETURN,
    }
    missing_outputs = sorted(required_outputs - set(df.columns))
    if missing_outputs:
        raise ValueError(
            f"NB04-required signal/return columns were not created: {missing_outputs}"
        )

    return (
        df.sort_values(["Date", "Symbol"])
        .reset_index(drop=True)
    )


def _validate_analysis_panel(
    df: pd.DataFrame,
    *,
    signal_column: str = DEFAULT_SIGNAL,
    return_column: str = DEFAULT_FORWARD_RETURN,
) -> pd.DataFrame:
    required = {"Date", "Symbol", signal_column, return_column}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Placebo panel is missing required columns: {missing}")

    result = df.loc[
        df[signal_column].notna() & df[return_column].notna(),
        ["Date", "Symbol", signal_column, return_column],
    ].copy()

    result["Date"] = pd.to_datetime(result["Date"])

    if result.duplicated(["Date", "Symbol"]).any():
        raise ValueError("Duplicate Date/Symbol observations found.")

    return result.sort_values(["Date", "Symbol"]).reset_index(drop=True)


def _spearman_ic(signal: np.ndarray, returns: np.ndarray) -> float:
    """Calculate Spearman rank correlation without relying on scipy."""
    if len(signal) < 2:
        return np.nan

    signal_rank = pd.Series(signal).rank(method="average").to_numpy(dtype=float)
    return_rank = pd.Series(returns).rank(method="average").to_numpy(dtype=float)

    signal_centered = signal_rank - signal_rank.mean()
    return_centered = return_rank - return_rank.mean()

    denominator = np.sqrt(
        np.sum(signal_centered ** 2)
        * np.sum(return_centered ** 2)
    )

    if denominator <= 0:
        return np.nan

    return float(
        np.sum(signal_centered * return_centered) / denominator
    )


def _portfolio_return(
    signal: np.ndarray,
    returns: np.ndarray,
    *,
    portfolio_type: str,
    n_quantiles: int = DEFAULT_N_QUANTILES,
    gross_exposure: float = DEFAULT_GROSS_EXPOSURE,
) -> float:
    """
    Construct one-date Q1/Q10 long-short return.

    Quantile assignment follows the NB04 construction logic:
    rank first, then split the ranks into n_quantiles groups.

    Equal-weighted:
        Q10 receives +50%, Q1 receives -50%, equally within each side.

    Signal-weighted:
        Q10/Q1 receive +50%/-50%, with absolute signal magnitude determining
        relative weight within each side.
    """
    if len(signal) == 0:
        return np.nan

    if len(signal) < n_quantiles:
        return np.nan

    ranks = pd.Series(signal).rank(
        method="first",
        ascending=True,
    ).to_numpy(dtype=float)

    quantiles = (
        pd.qcut(
            ranks,
            q=n_quantiles,
            labels=False,
            duplicates="drop",
        ).astype(int)
        + 1
    )

    long_mask = quantiles == n_quantiles
    short_mask = quantiles == 1

    n_long = int(long_mask.sum())
    n_short = int(short_mask.sum())

    if n_long == 0 or n_short == 0:
        return np.nan

    long_total = gross_exposure / 2.0
    short_total = -gross_exposure / 2.0

    if portfolio_type == "equal_weighted":
        long_weights = np.full(n_long, long_total / n_long)
        short_weights = np.full(n_short, short_total / n_short)

    elif portfolio_type == "signal_weighted":
        long_signal = np.abs(signal[long_mask])
        short_signal = np.abs(signal[short_mask])

        long_sum = float(long_signal.sum())
        short_sum = float(short_signal.sum())

        if long_sum > 0:
            long_weights = long_total * long_signal / long_sum
        else:
            long_weights = np.full(n_long, long_total / n_long)

        if short_sum > 0:
            short_weights = short_total * short_signal / short_sum
        else:
            short_weights = np.full(n_short, short_total / n_short)

    else:
        raise ValueError(
            "portfolio_type must be 'equal_weighted' or 'signal_weighted'"
        )

    return float(
        np.dot(long_weights, returns[long_mask])
        + np.dot(short_weights, returns[short_mask])
    )


def _portfolio_statistics(
    returns: pd.Series,
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> Dict[str, float]:
    """Calculate the same basic descriptive portfolio statistics used in NB04."""
    series = pd.Series(returns).dropna().astype(float)

    if series.empty:
        return {
            "total_return": np.nan,
            "annualized_return": np.nan,
            "annualized_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "maximum_drawdown": np.nan,
            "n_periods": 0,
        }

    wealth = (1.0 + series).cumprod()

    total_return = float(wealth.iloc[-1] - 1.0)
    annualized_return = float(
        wealth.iloc[-1] ** (periods_per_year / len(series)) - 1.0
    )

    daily_vol = float(series.std(ddof=1))
    annualized_vol = daily_vol * np.sqrt(periods_per_year)

    sharpe = (
        float(series.mean() / daily_vol * np.sqrt(periods_per_year))
        if daily_vol > 0
        else np.nan
    )

    drawdown = wealth / wealth.cummax() - 1.0

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": sharpe,
        "maximum_drawdown": float(drawdown.min()),
        "n_periods": int(len(series)),
    }


def _hac_standard_error(
    series: pd.Series,
    *,
    max_lag: int = DEFAULT_HAC_MAX_LAG,
) -> float:
    """Bartlett-kernel HAC standard error matching the project's inference logic."""
    x = pd.Series(series).dropna().astype(float).to_numpy()
    n = len(x)

    if n < 2:
        return np.nan

    centered = x - x.mean()
    gamma_0 = float(np.mean(centered * centered))

    lag_limit = min(int(max_lag), n - 1)
    long_run_variance = gamma_0

    for lag in range(1, lag_limit + 1):
        covariance = float(
            np.mean(centered[lag:] * centered[:-lag])
        )
        weight = 1.0 - lag / (lag_limit + 1.0)
        long_run_variance += 2.0 * weight * covariance

    long_run_variance = max(long_run_variance, 0.0)

    return float(np.sqrt(long_run_variance / n))


def _hac_mean_inference(
    series: pd.Series,
    *,
    max_lag: int = DEFAULT_HAC_MAX_LAG,
) -> Dict[str, float]:
    """Two-sided HAC inference for a mean return/IC series."""
    clean = pd.Series(series).dropna().astype(float)

    if clean.empty:
        return {
            "mean": np.nan,
            "hac_se": np.nan,
            "t_statistic": np.nan,
            "p_value_two_sided": np.nan,
            "n": 0,
        }

    mean_value = float(clean.mean())
    hac_se = _hac_standard_error(clean, max_lag=max_lag)

    if not np.isfinite(hac_se) or hac_se <= 0:
        return {
            "mean": mean_value,
            "hac_se": np.nan,
            "t_statistic": np.nan,
            "p_value_two_sided": np.nan,
            "n": int(len(clean)),
        }

    t_stat = mean_value / hac_se

    # Normal approximation, consistent with the project's HAC inference.
    p_value = float(
        math.erfc(abs(t_stat) / np.sqrt(2.0))
    )

    return {
        "mean": mean_value,
        "hac_se": float(hac_se),
        "t_statistic": float(t_stat),
        "p_value_two_sided": p_value,
        "n": int(len(clean)),
    }


def _prepare_date_arrays(
    df: pd.DataFrame,
    *,
    signal_column: str,
    return_column: str,
) -> list[tuple[pd.Timestamp, np.ndarray, np.ndarray]]:
    """Convert the panel into date-level arrays for efficient permutations."""
    arrays = []

    for date, group in df.groupby("Date", sort=True):
        signal = group[signal_column].to_numpy(dtype=float)
        returns = group[return_column].to_numpy(dtype=float)

        if len(signal) < DEFAULT_N_QUANTILES:
            continue

        arrays.append((date, signal, returns))

    if not arrays:
        raise ValueError("No dates contain enough observations for permutation tests.")

    return arrays


def _observed_series(
    date_arrays: list[tuple[pd.Timestamp, np.ndarray, np.ndarray]],
    *,
    portfolio_type: str,
    n_quantiles: int,
    gross_exposure: float,
) -> tuple[pd.Series, pd.Series]:
    ic_values = []
    portfolio_values = []
    dates = []

    for date, signal, returns in date_arrays:
        ic = _spearman_ic(signal, returns)
        portfolio = _portfolio_return(
            signal,
            returns,
            portfolio_type=portfolio_type,
            n_quantiles=n_quantiles,
            gross_exposure=gross_exposure,
        )

        if np.isfinite(ic) and np.isfinite(portfolio):
            dates.append(date)
            ic_values.append(ic)
            portfolio_values.append(portfolio)

    return (
        pd.Series(ic_values, index=pd.DatetimeIndex(dates), name="ic"),
        pd.Series(
            portfolio_values,
            index=pd.DatetimeIndex(dates),
            name="portfolio_return",
        ),
    )


def _permutation_series(
    date_arrays: list[tuple[pd.Timestamp, np.ndarray, np.ndarray]],
    *,
    portfolio_type: str,
    n_quantiles: int,
    gross_exposure: float,
    n_permutations: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate permutation distributions of mean IC and mean daily portfolio return.

    Signals are permuted independently within each date. This is the core
    placebo operation.
    """
    rng = np.random.default_rng(random_seed)

    mean_ic_null = np.empty(n_permutations, dtype=float)
    mean_portfolio_null = np.empty(n_permutations, dtype=float)

    for b in range(n_permutations):
        ic_values = []
        portfolio_values = []

        for _, signal, returns in date_arrays:
            permuted_signal = rng.permutation(signal)

            ic = _spearman_ic(permuted_signal, returns)
            portfolio = _portfolio_return(
                permuted_signal,
                returns,
                portfolio_type=portfolio_type,
                n_quantiles=n_quantiles,
                gross_exposure=gross_exposure,
            )

            if np.isfinite(ic) and np.isfinite(portfolio):
                ic_values.append(ic)
                portfolio_values.append(portfolio)

        mean_ic_null[b] = float(np.mean(ic_values))
        mean_portfolio_null[b] = float(np.mean(portfolio_values))

    return mean_ic_null, mean_portfolio_null


def _empirical_one_sided_p(
    null_values: np.ndarray,
    observed_value: float,
) -> float:
    """Positive-effect empirical permutation p-value with +1 correction."""
    null_values = np.asarray(null_values, dtype=float)
    null_values = null_values[np.isfinite(null_values)]

    if len(null_values) == 0 or not np.isfinite(observed_value):
        return np.nan

    return float(
        (1.0 + np.sum(null_values >= observed_value))
        / (len(null_values) + 1.0)
    )


def _null_summary(
    null_values: np.ndarray,
    observed_value: float,
    *,
    statistic_name: str,
) -> Dict[str, float | str]:
    null_values = np.asarray(null_values, dtype=float)
    null_values = null_values[np.isfinite(null_values)]

    return {
        "statistic": statistic_name,
        "observed": float(observed_value),
        "null_mean": float(np.mean(null_values)),
        "null_std": float(np.std(null_values, ddof=1)),
        "null_p2_5": float(np.quantile(null_values, 0.025)),
        "null_p50": float(np.quantile(null_values, 0.50)),
        "null_p97_5": float(np.quantile(null_values, 0.975)),
        "empirical_p_one_sided": _empirical_one_sided_p(
            null_values,
            observed_value,
        ),
        "n_permutations": int(len(null_values)),
    }


def run_placebo_permutation_test(
    panel: pd.DataFrame,
    *,
    portfolio_types: Sequence[str] = (
        "equal_weighted",
        "signal_weighted",
    ),
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    n_quantiles: int = DEFAULT_N_QUANTILES,
    gross_exposure: float = DEFAULT_GROSS_EXPOSURE,
    hac_max_lag: int = DEFAULT_HAC_MAX_LAG,
) -> Dict[str, object]:
    """
    Run the complete NIFTY100 placebo/permutation experiment.

    Returns
    -------
    dict
        Contains observed IC/portfolio series, HAC inference, null
        distributions, null summaries, and metadata for each portfolio type.
    """
    if n_permutations < 100:
        raise ValueError("Use at least 100 permutations for an empirical null.")

    prepared = _validate_analysis_panel(panel)
    date_arrays = _prepare_date_arrays(
        prepared,
        signal_column=DEFAULT_SIGNAL,
        return_column=DEFAULT_FORWARD_RETURN,
    )

    results: Dict[str, object] = {}

    for portfolio_type in portfolio_types:
        if portfolio_type not in {"equal_weighted", "signal_weighted"}:
            raise ValueError(
                "portfolio_types must contain only "
                "'equal_weighted' and/or 'signal_weighted'"
            )

        observed_ic, observed_portfolio = _observed_series(
            date_arrays,
            portfolio_type=portfolio_type,
            n_quantiles=n_quantiles,
            gross_exposure=gross_exposure,
        )

        null_ic, null_portfolio = _permutation_series(
            date_arrays,
            portfolio_type=portfolio_type,
            n_quantiles=n_quantiles,
            gross_exposure=gross_exposure,
            n_permutations=n_permutations,
            random_seed=random_seed,
        )

        ic_hac = _hac_mean_inference(
            observed_ic,
            max_lag=hac_max_lag,
        )
        portfolio_hac = _hac_mean_inference(
            observed_portfolio,
            max_lag=hac_max_lag,
        )

        results[portfolio_type] = {
            "observed_ic": observed_ic,
            "observed_portfolio_returns": observed_portfolio,
            "observed_ic_hac": ic_hac,
            "observed_portfolio_hac": portfolio_hac,
            "null_mean_ic": null_ic,
            "null_mean_portfolio_return": null_portfolio,
            "ic_null_summary": _null_summary(
                null_ic,
                float(observed_ic.mean()),
                statistic_name="mean_ic",
            ),
            "portfolio_null_summary": _null_summary(
                null_portfolio,
                float(observed_portfolio.mean()),
                statistic_name="mean_daily_portfolio_return",
            ),
        }

    return {
        "results": results,
        "metadata": {
            "signal": DEFAULT_SIGNAL,
            "forecast_return": DEFAULT_FORWARD_RETURN,
            "start_date": str(DEFAULT_START_DATE.date()),
            "end_date": str(DEFAULT_END_DATE.date()),
            "n_quantiles": n_quantiles,
            "gross_exposure": gross_exposure,
            "n_permutations": n_permutations,
            "random_seed": random_seed,
            "hac_max_lag": hac_max_lag,
            "permutation_scheme": (
                "independent cross-sectional permutation of signal values "
                "within each trading date"
            ),
        },
    }


def results_to_tables(
    result: Dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert the nested result into notebook-friendly tables."""
    rows = []
    null_rows = []
    metadata = result["metadata"]

    for portfolio_type, payload in result["results"].items():
        ic_hac = payload["observed_ic_hac"]
        portfolio_hac = payload["observed_portfolio_hac"]

        ic_summary = payload["ic_null_summary"]
        portfolio_summary = payload["portfolio_null_summary"]

        portfolio_stats = _portfolio_statistics(
            payload["observed_portfolio_returns"]
        )

        rows.append(
            {
                "portfolio_type": portfolio_type,
                **portfolio_stats,
                "mean_ic": float(payload["observed_ic"].mean()),
                "ic_hac_se": ic_hac["hac_se"],
                "ic_hac_t": ic_hac["t_statistic"],
                "ic_hac_p_two_sided": ic_hac["p_value_two_sided"],
                "portfolio_mean_daily_return": float(
                    payload["observed_portfolio_returns"].mean()
                ),
                "portfolio_hac_se": portfolio_hac["hac_se"],
                "portfolio_hac_t": portfolio_hac["t_statistic"],
                "portfolio_hac_p_two_sided": portfolio_hac[
                    "p_value_two_sided"
                ],
                "ic_permutation_p_one_sided": ic_summary[
                    "empirical_p_one_sided"
                ],
                "portfolio_permutation_p_one_sided": portfolio_summary[
                    "empirical_p_one_sided"
                ],
            }
        )

        null_rows.extend(
            [
                {
                    "portfolio_type": portfolio_type,
                    **ic_summary,
                },
                {
                    "portfolio_type": portfolio_type,
                    **portfolio_summary,
                },
            ]
        )

    summary = pd.DataFrame(rows)
    null_summary = pd.DataFrame(null_rows)

    metadata_df = pd.DataFrame([metadata])

    return summary, null_summary, metadata_df


__all__ = [
    "prepare_placebo_panel",
    "run_placebo_permutation_test",
    "results_to_tables",
]
