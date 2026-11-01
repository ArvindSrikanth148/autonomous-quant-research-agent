"""
Universe robustness analysis for the conditional reversal experiment.

Canonical NB04 specification
----------------------------
Development sample : 2015-01-01 through 2021-12-31
Baseline signal    : reversal_5d
Forecast return    : forward_return_1d

States
------
volatility  -> rolling_volatility_20
liquidity   -> average_dollar_volume
illiquidity -> rolling_amihud
volume      -> volume_zscore
shock       -> return_zscore_20

Conditional signal
------------------
S_cond = S * (1 + lambda * Z)
lambda = 0.25

Portfolio
---------
Q10 long
Q1 short
Q2-Q9 zero
Signal-magnitude weighted within Q1/Q10
+50% long / -50% short
Gross exposure = 1

Inference
---------
Incremental return = R_conditional - R_baseline
Bartlett HAC, max lag = 5, 95% CI
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from src.data.features.returns import add_return_features
from src.data.features.volatility import add_volatility_features
from src.data.features.volume import add_volume_features
from src.data.features.liquidity import (
    calculate_dollar_volume,
    calculate_average_dollar_volume,
    calculate_amihud_illiquidity,
    calculate_rolling_amihud,
)
from src.signals.reversal import add_reversal_signals
from src.portfolio.construction import (
    assign_signal_quantiles,
    signal_weighted_long_short_weights,
)


# ---------------------------------------------------------------------
# Canonical specification
# ---------------------------------------------------------------------

DEFAULT_START_DATE = pd.Timestamp("2015-01-01")
DEFAULT_END_DATE = pd.Timestamp("2021-12-31")

DEFAULT_BASELINE_SIGNAL = "reversal_5d"
DEFAULT_FORECAST_RETURN = "forward_return_1d"

DEFAULT_LAMBDA = 0.25
DEFAULT_N_QUANTILES = 10
DEFAULT_GROSS_EXPOSURE = 1.0

DEFAULT_HAC_MAX_LAG = 5
DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_PERIODS_PER_YEAR = 252

STATE_VARIABLES: Dict[str, str] = {
    "volatility": "rolling_volatility_20",
    "liquidity": "average_dollar_volume",
    "illiquidity": "rolling_amihud",
    "volume": "volume_zscore",
    "shock": "return_zscore_20",
}


@dataclass(frozen=True)
class UniverseExperimentSpec:
    """Frozen specification for the universe robustness experiment."""

    baseline_signal: str = DEFAULT_BASELINE_SIGNAL
    forecast_return: str = DEFAULT_FORECAST_RETURN

    start_date: pd.Timestamp = DEFAULT_START_DATE
    end_date: pd.Timestamp = DEFAULT_END_DATE

    state_variables: Optional[Mapping[str, str]] = None

    state_coefficient: float = DEFAULT_LAMBDA

    n_quantiles: int = DEFAULT_N_QUANTILES
    gross_exposure: float = DEFAULT_GROSS_EXPOSURE

    hac_max_lag: int = DEFAULT_HAC_MAX_LAG
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL

    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR

    def __post_init__(self) -> None:
        if self.state_variables is None:
            object.__setattr__(self, "state_variables", dict(STATE_VARIABLES))

        if self.start_date > self.end_date:
            raise ValueError("start_date must be <= end_date")

        if self.n_quantiles < 2:
            raise ValueError("n_quantiles must be >= 2")

        if self.gross_exposure <= 0:
            raise ValueError("gross_exposure must be positive")

        if self.hac_max_lag < 0:
            raise ValueError("hac_max_lag must be >= 0")

        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must lie in (0, 1)")


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def _require_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _validate_panel(df: pd.DataFrame) -> pd.DataFrame:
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
    _require_columns(df, required)

    result = df.copy()
    result["Date"] = pd.to_datetime(result["Date"])
    result["Symbol"] = (
        result["Symbol"].astype(str).str.strip().str.upper()
    )

    result = (
        result
        .sort_values(["Symbol", "Date"])
        .reset_index(drop=True)
    )

    if result.duplicated(["Date", "Symbol"]).any():
        raise ValueError("Duplicate Date/Symbol observations found.")

    return result


# ---------------------------------------------------------------------
# Development sample and feature construction
# ---------------------------------------------------------------------

def restrict_development_window(
    df: pd.DataFrame,
    *,
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp = DEFAULT_END_DATE,
) -> pd.DataFrame:
    """Filter the raw adjusted panel before constructing features."""

    result = _validate_panel(df)

    start_date = pd.Timestamp(start_date)
    end_date = pd.Timestamp(end_date)

    result = result.loc[
        (result["Date"] >= start_date)
        & (result["Date"] <= end_date)
    ].copy()

    return (
        result
        .sort_values(["Symbol", "Date"])
        .reset_index(drop=True)
    )


def prepare_alpha_panel(
    df: pd.DataFrame,
    *,
    start_date: pd.Timestamp = DEFAULT_START_DATE,
    end_date: pd.Timestamp = DEFAULT_END_DATE,
) -> pd.DataFrame:
    """
    Construct the NB04 feature panel.

    Important: the development window is applied BEFORE feature
    construction, matching the NB04 notebook.
    """

    result = restrict_development_window(
        df,
        start_date=start_date,
        end_date=end_date,
    )

    # Returns
    result = add_return_features(
        result,
        price_column="Close_adjusted",
        periods=(1, 2, 3, 5, 10),
    )

    # Reversal signals
    result = add_reversal_signals(
        result,
        lookback_periods=(1, 2, 3, 5, 10),
    )

    # One-day-ahead return
    result["forward_return_1d"] = (
        result.groupby("Symbol")["Close_adjusted"].shift(-1)
        / result["Close_adjusted"]
        - 1.0
    )

    # Volatility
    result = add_volatility_features(
        result,
        return_column="log_return_1d",
        windows=(5, 20),
    )

    # Volume
    result = add_volume_features(
        result,
        volume_column="Volume",
        window=20,
    )

    # Dollar volume
    result = calculate_dollar_volume(
        result,
        price_column="Close_adjusted",
        volume_column="Volume",
        dollar_volume_column="dollar_volume",
    )

    # Average dollar volume
    result = calculate_average_dollar_volume(
        result,
        dollar_volume_column="dollar_volume",
        window=20,
        date_column="Date",
        group_column="Symbol",
        adv_column="average_dollar_volume",
    )

    # Daily Amihud
    result = calculate_amihud_illiquidity(
        result,
        return_column="log_return_1d",
        dollar_volume_column="dollar_volume",
        illiquidity_column="amihud_illiquidity",
    )

    # Rolling Amihud
    result = calculate_rolling_amihud(
        result,
        illiquidity_column="amihud_illiquidity",
        window=20,
        date_column="Date",
        group_column="Symbol",
        rolling_column="rolling_amihud",
    )

    return (
        result
        .sort_values(["Date", "Symbol"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# State and conditional signal
# ---------------------------------------------------------------------

def standardize_state_cross_sectionally(
    df: pd.DataFrame,
    *,
    state_column: str,
    date_column: str = "Date",
    output_column: str = "state_zscore",
) -> pd.DataFrame:
    """Cross-sectional z-score using sample standard deviation."""

    _require_columns(df, [date_column, state_column])

    result = df.copy()
    grouped = result.groupby(date_column)[state_column]

    mean = grouped.transform("mean")
    std = grouped.transform(lambda x: x.std(ddof=1))

    result[output_column] = np.where(
        std.notna() & (std != 0),
        (result[state_column] - mean) / std,
        np.nan,
    )

    return result


def apply_continuous_state_scaling(
    df: pd.DataFrame,
    *,
    signal_column: str,
    state_column: str,
    state_coefficient: float = DEFAULT_LAMBDA,
    output_column: str = "conditional_signal",
) -> pd.DataFrame:
    """Construct S_cond = S * (1 + lambda * Z)."""

    _require_columns(df, [signal_column, state_column])

    result = df.copy()
    result[output_column] = (
        result[signal_column]
        * (1.0 + state_coefficient * result[state_column])
    )

    return result


# ---------------------------------------------------------------------
# Canonical signal-weighted portfolio
# ---------------------------------------------------------------------

def build_signal_weighted_portfolio_returns(
    df: pd.DataFrame,
    *,
    signal_column: str,
    return_column: str = DEFAULT_FORECAST_RETURN,
    n_quantiles: int = DEFAULT_N_QUANTILES,
    gross_exposure: float = DEFAULT_GROSS_EXPOSURE,
) -> pd.Series:
    """
    Build the canonical NB04 signal-weighted long-short portfolio.

    Q1  -> short
    Q10 -> long
    Q2-Q9 -> zero

    Within Q1 and Q10, absolute signal magnitude determines
    relative position size.
    """

    _require_columns(
        df,
        ["Date", "Symbol", signal_column, return_column],
    )

    working = (
        df[["Date", "Symbol", signal_column, return_column]]
        .dropna()
        .copy()
    )

    if working.empty:
        return pd.Series(dtype=float, name="portfolio_return")

    # IMPORTANT:
    # assign_signal_quantiles uses quantile_column, not output_column.
    working = assign_signal_quantiles(
        working,
        signal_column=signal_column,
        n_quantiles=n_quantiles,
        date_column="Date",
        quantile_column="signal_quantile",
    )

    # IMPORTANT:
    # signal_weighted_long_short_weights returns a DataFrame
    # containing the weight column.
    working = signal_weighted_long_short_weights(
        working,
        signal_column=signal_column,
        quantile_column="signal_quantile",
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
        date_column="Date",
        weight_column="weight",
    )

    working["weighted_return"] = (
        working["weight"] * working[return_column]
    )

    return (
        working.groupby("Date")["weighted_return"]
        .sum()
        .rename("portfolio_return")
        .sort_index()
    )


# ---------------------------------------------------------------------
# Portfolio statistics
# ---------------------------------------------------------------------

def calculate_portfolio_statistics(
    returns: pd.Series,
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> Dict[str, float]:

    series = pd.Series(returns).dropna().astype(float)

    if series.empty:
        return {
            "total_return": np.nan,
            "annualized_return": np.nan,
            "annualized_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "max_drawdown": np.nan,
            "n_periods": 0,
        }

    wealth = (1.0 + series).cumprod()
    total_return = wealth.iloc[-1] - 1.0
    n_periods = len(series)

    annualized_return = (
        wealth.iloc[-1] ** (periods_per_year / n_periods)
        - 1.0
    )

    annualized_volatility = (
        series.std(ddof=1) * np.sqrt(periods_per_year)
    )

    if annualized_volatility > 0:
        sharpe_ratio = (
            series.mean()
            / series.std(ddof=1)
            * np.sqrt(periods_per_year)
        )
    else:
        sharpe_ratio = np.nan

    running_max = wealth.cummax()
    drawdown = wealth / running_max - 1.0

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": drawdown.min(),
        "n_periods": n_periods,
    }


# ---------------------------------------------------------------------
# Incremental return and HAC inference
# ---------------------------------------------------------------------

def calculate_incremental_returns(
    baseline_returns: pd.Series,
    conditional_returns: pd.Series,
) -> pd.Series:

    aligned = pd.concat(
        [
            pd.Series(baseline_returns, name="baseline"),
            pd.Series(conditional_returns, name="conditional"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    return (
        aligned["conditional"] - aligned["baseline"]
    ).rename("incremental_return")


def summarize_incremental_returns(
    incremental_returns: pd.Series,
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> Dict[str, float]:

    series = pd.Series(incremental_returns).dropna().astype(float)

    if series.empty:
        return {
            "mean_daily_incremental": np.nan,
            "annualized_incremental": np.nan,
            "n_periods": 0,
        }

    return {
        "mean_daily_incremental": series.mean(),
        "annualized_incremental": series.mean() * periods_per_year,
        "n_periods": len(series),
    }


def infer_incremental_return(
    incremental_returns: pd.Series,
    *,
    max_lag: int = DEFAULT_HAC_MAX_LAG,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> Dict[str, float]:
    """Bartlett-kernel HAC inference for mean incremental return."""

    series = pd.Series(incremental_returns).dropna().astype(float)
    n = len(series)

    if n == 0:
        return {
            "mean_incremental": np.nan,
            "hac_standard_error": np.nan,
            "t_statistic": np.nan,
            "p_value_two_sided": np.nan,
            "confidence_interval_lower": np.nan,
            "confidence_interval_upper": np.nan,
            "n_periods": 0,
            "max_lag": max_lag,
            "confidence_level": confidence_level,
        }

    x = series.to_numpy(dtype=float)
    mean = x.mean()
    demeaned = x - mean

    gamma_0 = np.mean(demeaned * demeaned)
    bandwidth = min(int(max_lag), n - 1)

    omega = gamma_0

    for lag in range(1, bandwidth + 1):
        gamma_k = np.mean(
            demeaned[lag:] * demeaned[:-lag]
        )
        bartlett_weight = 1.0 - lag / (bandwidth + 1.0)
        omega += 2.0 * bartlett_weight * gamma_k

    omega = max(float(omega), 0.0)
    hac_standard_error = np.sqrt(omega / n)

    if hac_standard_error > 0:
        t_statistic = mean / hac_standard_error
    else:
        t_statistic = np.nan

    normal = NormalDist()

    if np.isfinite(t_statistic):
        p_value = 2.0 * (
            1.0 - normal.cdf(abs(t_statistic))
        )
    else:
        p_value = np.nan

    alpha = 1.0 - confidence_level
    critical_value = normal.inv_cdf(1.0 - alpha / 2.0)
    margin = critical_value * hac_standard_error

    return {
        "mean_incremental": mean,
        "hac_standard_error": hac_standard_error,
        "t_statistic": t_statistic,
        "p_value_two_sided": p_value,
        "confidence_interval_lower": mean - margin,
        "confidence_interval_upper": mean + margin,
        "n_periods": n,
        "max_lag": bandwidth,
        "confidence_level": confidence_level,
    }


# ---------------------------------------------------------------------
# Single-state experiment
# ---------------------------------------------------------------------

def run_state_experiment(
    df: pd.DataFrame,
    *,
    state_name: str,
    state_column: str,
    spec: UniverseExperimentSpec,
) -> Dict[str, object]:

    _require_columns(
        df,
        [
            spec.baseline_signal,
            spec.forecast_return,
            state_column,
        ],
    )

    # 1. Cross-sectional state standardization.
    state_df = standardize_state_cross_sectionally(
        df,
        state_column=state_column,
        date_column="Date",
        output_column="state_zscore",
    )

    # 2. Construct conditional signal.
    state_df = apply_continuous_state_scaling(
        state_df,
        signal_column=spec.baseline_signal,
        state_column="state_zscore",
        state_coefficient=spec.state_coefficient,
        output_column="conditional_signal",
    )

    # 3. Common evaluation sample.
    experiment_df = (
        state_df
        .dropna(
            subset=[
                spec.baseline_signal,
                "conditional_signal",
                spec.forecast_return,
            ]
        )
        .copy()
    )

    # 4. Baseline portfolio.
    baseline_returns = build_signal_weighted_portfolio_returns(
        experiment_df,
        signal_column=spec.baseline_signal,
        return_column=spec.forecast_return,
        n_quantiles=spec.n_quantiles,
        gross_exposure=spec.gross_exposure,
    )

    # 5. Conditional portfolio.
    conditional_returns = build_signal_weighted_portfolio_returns(
        experiment_df,
        signal_column="conditional_signal",
        return_column=spec.forecast_return,
        n_quantiles=spec.n_quantiles,
        gross_exposure=spec.gross_exposure,
    )

    # 6. Portfolio statistics.
    baseline_statistics = calculate_portfolio_statistics(
        baseline_returns,
        periods_per_year=spec.periods_per_year,
    )

    conditional_statistics = calculate_portfolio_statistics(
        conditional_returns,
        periods_per_year=spec.periods_per_year,
    )

    # 7. Incremental return.
    incremental_returns = calculate_incremental_returns(
        baseline_returns,
        conditional_returns,
    )

    incremental_statistics = summarize_incremental_returns(
        incremental_returns,
        periods_per_year=spec.periods_per_year,
    )

    incremental_inference = infer_incremental_return(
        incremental_returns,
        max_lag=spec.hac_max_lag,
        confidence_level=spec.confidence_level,
    )

    comparison = pd.DataFrame(
        {
            "baseline": baseline_statistics,
            "conditional": conditional_statistics,
        }
    )

    comparison["difference"] = (
        comparison["conditional"] - comparison["baseline"]
    )

    return {
        "state_name": state_name,
        "state_column": state_column,
        "data": experiment_df,
        "baseline_returns": baseline_returns,
        "conditional_returns": conditional_returns,
        "incremental_returns": incremental_returns,
        "baseline_statistics": baseline_statistics,
        "conditional_statistics": conditional_statistics,
        "comparison": comparison,
        "incremental_statistics": incremental_statistics,
        "incremental_inference": incremental_inference,
    }


# ---------------------------------------------------------------------
# Universe experiment
# ---------------------------------------------------------------------

def run_universe_experiment(
    df: pd.DataFrame,
    *,
    universe_name: str,
    spec: Optional[UniverseExperimentSpec] = None,
) -> Dict[str, object]:

    if spec is None:
        spec = UniverseExperimentSpec()

    prepared = prepare_alpha_panel(
        df,
        start_date=spec.start_date,
        end_date=spec.end_date,
    )

    state_results = {}
    comparison_rows = []
    incremental_statistics_rows = []
    incremental_inference_rows = []

    for state_name, state_column in spec.state_variables.items():
        result = run_state_experiment(
            prepared,
            state_name=state_name,
            state_column=state_column,
            spec=spec,
        )

        state_results[state_name] = result

        comparison = (
            result["comparison"]
            .copy()
            .reset_index()
            .rename(columns={"index": "metric"})
        )
        comparison.insert(0, "state_variable", state_name)
        comparison_rows.append(comparison)

        incremental_statistics = pd.DataFrame(
            [result["incremental_statistics"]]
        )
        incremental_statistics.insert(
            0, "state_variable", state_name
        )
        incremental_statistics_rows.append(
            incremental_statistics
        )

        incremental_inference = pd.DataFrame(
            [result["incremental_inference"]]
        )
        incremental_inference.insert(
            0, "state_variable", state_name
        )
        incremental_inference_rows.append(
            incremental_inference
        )

    portfolio_comparison = pd.concat(
        comparison_rows,
        ignore_index=True,
    )

    incremental_statistics = pd.concat(
        incremental_statistics_rows,
        ignore_index=True,
    )

    incremental_inference = pd.concat(
        incremental_inference_rows,
        ignore_index=True,
    )

    metadata = {
        "universe": universe_name,
        "development_start": spec.start_date,
        "development_end": spec.end_date,
        "baseline_signal": spec.baseline_signal,
        "forecast_return": spec.forecast_return,
        "lambda": spec.state_coefficient,
        "n_quantiles": spec.n_quantiles,
        "gross_exposure": spec.gross_exposure,
        "hac_max_lag": spec.hac_max_lag,
        "confidence_level": spec.confidence_level,
        "n_rows": len(prepared),
        "n_symbols": prepared["Symbol"].nunique(),
        "date_min": prepared["Date"].min(),
        "date_max": prepared["Date"].max(),
    }

    return {
        "prepared_panel": prepared,
        "state_results": state_results,
        "portfolio_comparison": portfolio_comparison,
        "incremental_statistics": incremental_statistics,
        "incremental_inference": incremental_inference,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------
# Project loader
# ---------------------------------------------------------------------

def run_from_project(
    *,
    project_root: Path | str,
    universe_panels: Mapping[str, Path | str],
    spec: Optional[UniverseExperimentSpec] = None,
) -> Dict[str, Dict[str, object]]:

    project_root = Path(project_root)

    if spec is None:
        spec = UniverseExperimentSpec()

    results: Dict[str, Dict[str, object]] = {}

    for universe_name, panel_path in universe_panels.items():
        path = Path(panel_path)

        if not path.is_absolute():
            path = project_root / path

        if not path.exists():
            raise FileNotFoundError(
                f"Panel not found for {universe_name}: {path}"
            )

        panel = pd.read_parquet(path)

        results[universe_name] = run_universe_experiment(
            panel,
            universe_name=universe_name,
            spec=spec,
        )

    return results


# ---------------------------------------------------------------------
# Combination helpers
# ---------------------------------------------------------------------

def combine_universe_comparisons(
    results: Mapping[str, Dict[str, object]],
) -> pd.DataFrame:

    frames = []

    for universe_name, result in results.items():
        frame = result["portfolio_comparison"].copy()
        frame.insert(0, "universe", universe_name)
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def combine_universe_incremental_statistics(
    results: Mapping[str, Dict[str, object]],
) -> pd.DataFrame:

    frames = []

    for universe_name, result in results.items():
        frame = result["incremental_statistics"].copy()
        frame.insert(0, "universe", universe_name)
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def combine_universe_incremental_inference(
    results: Mapping[str, Dict[str, object]],
) -> pd.DataFrame:

    frames = []

    for universe_name, result in results.items():
        frame = result["incremental_inference"].copy()
        frame.insert(0, "universe", universe_name)
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


__all__ = [
    "DEFAULT_START_DATE",
    "DEFAULT_END_DATE",
    "DEFAULT_BASELINE_SIGNAL",
    "DEFAULT_FORECAST_RETURN",
    "DEFAULT_LAMBDA",
    "DEFAULT_N_QUANTILES",
    "DEFAULT_GROSS_EXPOSURE",
    "DEFAULT_HAC_MAX_LAG",
    "DEFAULT_CONFIDENCE_LEVEL",
    "STATE_VARIABLES",
    "UniverseExperimentSpec",
    "restrict_development_window",
    "prepare_alpha_panel",
    "standardize_state_cross_sectionally",
    "apply_continuous_state_scaling",
    "build_signal_weighted_portfolio_returns",
    "calculate_portfolio_statistics",
    "calculate_incremental_returns",
    "summarize_incremental_returns",
    "infer_incremental_return",
    "run_state_experiment",
    "run_universe_experiment",
    "run_from_project",
    "combine_universe_comparisons",
    "combine_universe_incremental_statistics",
    "combine_universe_incremental_inference",
]
