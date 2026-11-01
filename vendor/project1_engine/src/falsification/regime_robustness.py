"""
Regime robustness analysis for the frozen short-term reversal experiment.

This module is deliberately built on the already-validated NB04/NB07
research stack. It does NOT define a new signal or a new portfolio.

Canonical specification inherited from NB04 / universe_robustness.py:
    - development sample: 2015-01-01 through 2021-12-31
    - signal: reversal_5d
    - forward return: forward_return_1d
    - Q10 long / Q1 short
    - signal-magnitude weighted within each tail
    - +50% long / -50% short
    - gross exposure: 1.0
    - HAC maximum lag: 5
    - annualization: 252

Regime variables are deliberately defined at the DATE level, rather than
using stock-level state observations as independent regimes:

    volatility:
        cross-sectional median rolling_volatility_20

    liquidity:
        cross-sectional median average_dollar_volume

    volume:
        cross-sectional median volume_zscore

    shock:
        cross-sectional median absolute return_zscore_20

    market:
        20-day cumulative return of the equal-weighted universe return

For every regime variable, dates are split into LOW/HIGH using the median
of that DATE-level regime series over the fixed development sample. The
50/50 split is fixed in advance and is not chosen to maximize returns.

The module reuses prepare_alpha_panel() from universe_robustness.py, so the
development-window restriction and feature-construction order remain
identical to NB04.

This is a robustness analysis, not a parameter-selection exercise.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.falsification.universe_robustness import (
    DEFAULT_START_DATE,
    DEFAULT_END_DATE,
    DEFAULT_BASELINE_SIGNAL,
    DEFAULT_FORECAST_RETURN,
    DEFAULT_N_QUANTILES,
    DEFAULT_GROSS_EXPOSURE,
    DEFAULT_HAC_MAX_LAG,
    DEFAULT_CONFIDENCE_LEVEL,
    prepare_alpha_panel,
)
from src.portfolio.construction import (
    assign_signal_quantiles,
    signal_weighted_long_short_weights,
    calculate_portfolio_returns,
    calculate_turnover,
)


DEFAULT_PERIODS_PER_YEAR = 252
DEFAULT_COST_BPS = 5.0

REGIME_STATE_COLUMNS: Dict[str, str] = {
    "volatility": "rolling_volatility_20",
    "liquidity": "average_dollar_volume",
    "volume": "volume_zscore",
    "shock": "return_zscore_20",
}

REGIME_NAMES = tuple(REGIME_STATE_COLUMNS.keys()) + ("market",)


@dataclass(frozen=True)
class RegimeRobustnessSpec:
    """Frozen configuration for the regime-robustness experiment."""

    start_date: pd.Timestamp = DEFAULT_START_DATE
    end_date: pd.Timestamp = DEFAULT_END_DATE
    baseline_signal: str = DEFAULT_BASELINE_SIGNAL
    forecast_return: str = DEFAULT_FORECAST_RETURN
    n_quantiles: int = DEFAULT_N_QUANTILES
    gross_exposure: float = DEFAULT_GROSS_EXPOSURE
    hac_max_lag: int = DEFAULT_HAC_MAX_LAG
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR
    cost_bps: float = DEFAULT_COST_BPS
    include_market_regime: bool = True

    def __post_init__(self) -> None:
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
        if self.periods_per_year <= 0:
            raise ValueError("periods_per_year must be positive")
        if self.cost_bps < 0:
            raise ValueError("cost_bps must be non-negative")


def _normal_two_sided_p_value(t_stat: float) -> float:
    if not np.isfinite(t_stat):
        return np.nan
    return float(2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t_stat) / sqrt(2.0)))))


def _z_value(confidence_level: float) -> float:
    """
    Standard-normal critical value for the common confidence levels used here.

    The project uses 95% confidence intervals in the canonical NB04/NB07
    analysis. The explicit mapping avoids introducing scipy as a new
    project dependency.
    """
    common = {
        0.90: 1.6448536269514722,
        0.95: 1.959963984540054,
        0.99: 2.5758293035489004,
    }
    if confidence_level not in common:
        raise ValueError(
            "This module supports confidence levels 0.90, 0.95, and 0.99."
        )
    return common[confidence_level]


def bartlett_hac_standard_error(
    series: pd.Series,
    max_lag: int = DEFAULT_HAC_MAX_LAG,
) -> float:
    """
    Compute the Bartlett/Newey-West HAC standard error of the sample mean.

    This follows the same mean-series HAC construction used by the
    conditional-alpha inference in the existing research stack.
    """
    values = pd.Series(series).dropna().astype(float).to_numpy()

    n = len(values)
    if n < 2:
        return np.nan

    centered = values - values.mean()
    bandwidth = min(int(max_lag), n - 1)

    gamma0 = float(np.dot(centered, centered) / n)
    omega = gamma0

    for lag in range(1, bandwidth + 1):
        gamma = float(
            np.dot(centered[lag:], centered[:-lag]) / n
        )
        weight = 1.0 - lag / (bandwidth + 1.0)
        omega += 2.0 * weight * gamma

    if omega < 0 and omega > -1e-15:
        omega = 0.0

    if omega < 0:
        return np.nan

    return float(np.sqrt(omega / n))


def infer_hac_mean(
    series: pd.Series,
    *,
    max_lag: int = DEFAULT_HAC_MAX_LAG,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> Dict[str, float]:
    """HAC inference for the mean of a time series."""
    values = pd.Series(series).dropna().astype(float)

    n = len(values)
    if n == 0:
        return {
            "mean": np.nan,
            "hac_se": np.nan,
            "t_stat": np.nan,
            "p_value_two_sided": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "n": 0,
            "max_lag": 0,
        }

    mean = float(values.mean())
    se = bartlett_hac_standard_error(values, max_lag=max_lag)

    if not np.isfinite(se) or se <= 0:
        t_stat = np.nan
        p_value = np.nan
        ci_lower = np.nan
        ci_upper = np.nan
    else:
        t_stat = mean / se
        p_value = _normal_two_sided_p_value(t_stat)
        z = _z_value(confidence_level)
        ci_lower = mean - z * se
        ci_upper = mean + z * se

    return {
        "mean": mean,
        "hac_se": se,
        "t_stat": t_stat,
        "p_value_two_sided": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n": int(n),
        "max_lag": int(min(max_lag, max(n - 1, 0))),
    }


def _prepare_market_regime_series(panel: pd.DataFrame) -> pd.Series:
    """
    Construct the market regime variable from the same panel.

    The market return is the equal-weighted cross-sectional simple return
    of the universe. The regime variable is its 20-day compounded return.

    This is explicitly an equal-weighted universe factor, not the published
    cap-weighted NIFTY index return.
    """
    required = {"Date", "Symbol", "return_1d"}
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(
            f"Missing required columns for market regime: {missing}"
        )

    market_daily = (
        panel.dropna(subset=["return_1d"])
        .groupby("Date")["return_1d"]
        .mean()
        .sort_index()
    )

    # Compounding log returns over 20 observations is equivalent to
    # exp(sum(log return)) - 1.
    market_20d = (
        market_daily.rolling(20, min_periods=20)
        .sum()
        .pipe(np.exp)
        .sub(1.0)
        .rename("market_return_20")
    )

    return market_20d


def build_regime_series(
    panel: pd.DataFrame,
    *,
    include_market_regime: bool = True,
) -> pd.DataFrame:
    """
    Build one DATE-level regime variable for each pre-specified regime.

    Stock-level states are aggregated cross-sectionally by DATE using the
    median. This prevents individual stocks from being treated as separate
    regime observations.
    """
    required = {"Date"}
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = panel.copy()
    data["Date"] = pd.to_datetime(data["Date"])

    output = pd.DataFrame(
        index=pd.Index(
            sorted(data["Date"].dropna().unique()),
            name="Date",
        )
    )

    for regime_name, state_column in REGIME_STATE_COLUMNS.items():
        if state_column not in data.columns:
            raise ValueError(
                f"Required regime state column not found: {state_column}"
            )

        daily_state = (
            data.groupby("Date")[state_column]
            .median()
            .rename(f"{regime_name}_state")
        )

        output = output.join(daily_state, how="left")

    if include_market_regime:
        market_return_20 = _prepare_market_regime_series(data)
        output = output.join(market_return_20, how="left")

    return output.reset_index()


def _classify_low_high(
    values: pd.Series,
) -> Tuple[pd.Series, float]:
    """
    Split a date-level regime variable at its sample median.

    Equal-to-median observations are assigned to HIGH. The rule is fixed
    and does not depend on portfolio performance.
    """
    valid = pd.Series(values).dropna()
    if valid.empty:
        raise ValueError("Cannot classify an empty regime series.")

    threshold = float(valid.median())
    labels = pd.Series(index=values.index, dtype="object")
    labels.loc[values.notna()] = np.where(
        values.loc[values.notna()] < threshold,
        "low",
        "high",
    )
    return labels, threshold


def add_regime_labels(
    panel: pd.DataFrame,
    *,
    include_market_regime: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Attach LOW/HIGH regime labels to the canonical alpha panel.

    Returns
    -------
    labeled_panel:
        Original panel with date-level regime variables and labels.
    thresholds:
        One fixed sample-median threshold per regime.
    """
    regime_series = build_regime_series(
        panel,
        include_market_regime=include_market_regime,
    )

    labeled = panel.copy()
    labeled["Date"] = pd.to_datetime(labeled["Date"])

    threshold_rows = []

    for regime_name in REGIME_NAMES:
        if regime_name == "market" and not include_market_regime:
            continue

        value_column = (
            "market_return_20"
            if regime_name == "market"
            else f"{regime_name}_state"
        )

        labels, threshold = _classify_low_high(
            regime_series[value_column]
        )

        regime_series[f"{regime_name}_regime"] = labels

        threshold_rows.append(
            {
                "regime": regime_name,
                "value_column": value_column,
                "threshold": threshold,
                "split_rule": "sample_median",
            }
        )

    keep_columns = ["Date"]
    for regime_name in REGIME_NAMES:
        if regime_name == "market" and not include_market_regime:
            continue
        keep_columns.extend(
            [
                (
                    "market_return_20"
                    if regime_name == "market"
                    else f"{regime_name}_state"
                ),
                f"{regime_name}_regime",
            ]
        )

    regime_series = regime_series[keep_columns]

    labeled = labeled.merge(
        regime_series,
        on="Date",
        how="left",
        validate="many_to_one",
    )

    thresholds = pd.DataFrame(threshold_rows)

    return labeled, thresholds


def build_signal_weighted_portfolio(
    panel: pd.DataFrame,
    *,
    signal_column: str = DEFAULT_BASELINE_SIGNAL,
    return_column: str = DEFAULT_FORECAST_RETURN,
    n_quantiles: int = DEFAULT_N_QUANTILES,
    gross_exposure: float = DEFAULT_GROSS_EXPOSURE,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Build the exact signal-weighted Q10/Q1 portfolio used by NB04/NB07.

    Returns weighted observations, daily portfolio returns, and daily
    one-way turnover.
    """
    required = {
        "Date",
        "Symbol",
        signal_column,
        return_column,
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    working = panel[
        ["Date", "Symbol", signal_column, return_column]
    ].dropna().copy()

    working = assign_signal_quantiles(
        working,
        signal_column=signal_column,
        n_quantiles=n_quantiles,
        date_column="Date",
        quantile_column="signal_quantile",
    )

    working = signal_weighted_long_short_weights(
        working,
        signal_column=signal_column,
        quantile_column="signal_quantile",
        date_column="Date",
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
        weight_column="weight",
    )

    portfolio_returns = calculate_portfolio_returns(
        working,
        weight_column="weight",
        return_column=return_column,
        date_column="Date",
    )

    turnover = calculate_turnover(
        working,
        weight_column="weight",
        date_column="Date",
        group_column="Symbol",
    )

    daily_returns = (
        portfolio_returns.set_index("Date")["portfolio_return"]
        .sort_index()
        .rename("gross_return")
    )

    daily_turnover = (
        turnover.set_index("Date")["turnover"]
        .sort_index()
        .rename("turnover")
    )

    return working, daily_returns, daily_turnover


def _portfolio_statistics(
    returns: pd.Series,
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
) -> Dict[str, float]:
    values = pd.Series(returns).dropna().astype(float)

    if values.empty:
        return {
            "total_return": np.nan,
            "annualized_return": np.nan,
            "annualized_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "maximum_drawdown": np.nan,
            "n_periods": 0,
        }

    cumulative = (1.0 + values).cumprod()
    total_return = float(cumulative.iloc[-1] - 1.0)

    n = len(values)
    terminal = float(cumulative.iloc[-1])

    if terminal > 0:
        annualized_return = float(
            terminal ** (periods_per_year / n) - 1.0
        )
    else:
        annualized_return = np.nan

    annualized_volatility = float(
        values.std(ddof=1) * np.sqrt(periods_per_year)
    )

    mean_return = float(values.mean())
    sharpe = (
        mean_return / values.std(ddof=1) * np.sqrt(periods_per_year)
        if values.std(ddof=1) > 0
        else np.nan
    )

    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1.0

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "maximum_drawdown": float(drawdown.min()),
        "n_periods": int(n),
    }


def _net_returns(
    gross_returns: pd.Series,
    turnover: pd.Series,
    *,
    cost_bps: float,
) -> pd.Series:
    aligned = pd.concat(
        [
            gross_returns.rename("gross_return"),
            turnover.rename("turnover"),
        ],
        axis=1,
    ).dropna()

    cost_rate = cost_bps / 10_000.0
    return (
        aligned["gross_return"]
        - cost_rate * aligned["turnover"]
    ).rename("net_return")


def _regime_metric_table(
    daily_values: pd.Series,
    regime_labels: pd.Series,
    *,
    metric_name: str,
    spec: RegimeRobustnessSpec,
) -> pd.DataFrame:
    data = pd.concat(
        [
            pd.Series(daily_values, name="value"),
            pd.Series(regime_labels, name="regime"),
        ],
        axis=1,
    ).dropna()

    rows = []

    for regime in ("low", "high"):
        subset = data.loc[data["regime"] == regime, "value"]
        inference = infer_hac_mean(
            subset,
            max_lag=spec.hac_max_lag,
            confidence_level=spec.confidence_level,
        )
        row = {
            "metric": metric_name,
            "regime": regime,
            **inference,
        }
        rows.append(row)

    low = data.loc[data["regime"] == "low", "value"]
    high = data.loc[data["regime"] == "high", "value"]

    # Reweight the mutually exclusive daily observations so that the mean
    # of the transformed series equals mean(high) - mean(low).
    p_high = float((data["regime"] == "high").mean())
    p_low = float((data["regime"] == "low").mean())

    if p_high > 0 and p_low > 0:
        difference_series = pd.Series(
            np.where(
                data["regime"].eq("high"),
                data["value"] / p_high,
                -data["value"] / p_low,
            ),
            index=data.index,
            name="high_minus_low",
        )

        difference_inference = infer_hac_mean(
            difference_series,
            max_lag=spec.hac_max_lag,
            confidence_level=spec.confidence_level,
        )

        rows.append(
            {
                "metric": metric_name,
                "regime": "high_minus_low",
                **difference_inference,
            }
        )

    return pd.DataFrame(rows)


def _daily_ic_series(
    panel: pd.DataFrame,
    *,
    signal_column: str,
    return_column: str,
) -> pd.Series:
    rows = []

    for date, group in panel.groupby("Date"):
        sample = group[[signal_column, return_column]].dropna()

        if len(sample) < 3:
            continue

        if sample[signal_column].nunique() < 2:
            continue

        if sample[return_column].nunique() < 2:
            continue

        ic = sample[signal_column].corr(sample[return_column])

        if np.isfinite(ic):
            rows.append((date, float(ic)))

    if not rows:
        return pd.Series(dtype=float, name="ic")

    return pd.Series(
        dict(rows),
        name="ic",
    ).sort_index()


def run_regime_robustness(
    raw_panel: pd.DataFrame,
    *,
    universe_name: str,
    spec: Optional[RegimeRobustnessSpec] = None,
) -> Dict[str, object]:
    """
    Run regime robustness on one existing adjusted research panel.

    No price downloading or corporate-action processing occurs here.
    """
    if spec is None:
        spec = RegimeRobustnessSpec()

    prepared = prepare_alpha_panel(
        raw_panel,
        start_date=spec.start_date,
        end_date=spec.end_date,
    )

    labeled, thresholds = add_regime_labels(
        prepared,
        include_market_regime=spec.include_market_regime,
    )

    _, portfolio_returns, turnover = build_signal_weighted_portfolio(
        labeled,
        signal_column=spec.baseline_signal,
        return_column=spec.forecast_return,
        n_quantiles=spec.n_quantiles,
        gross_exposure=spec.gross_exposure,
    )

    daily_ic = _daily_ic_series(
        labeled,
        signal_column=spec.baseline_signal,
        return_column=spec.forecast_return,
    )

    portfolio_frame = pd.concat(
        [
            portfolio_returns.rename("gross_return"),
            turnover.rename("turnover"),
        ],
        axis=1,
    )

    regime_columns = [
        f"{name}_regime"
        for name in REGIME_NAMES
        if name != "market" or spec.include_market_regime
    ]

    regime_daily = (
        labeled[
            ["Date"] + regime_columns
        ]
        .drop_duplicates("Date")
        .set_index("Date")
        .sort_index()
    )

    portfolio_frame = portfolio_frame.join(
        regime_daily,
        how="left",
    )

    cost_rate = spec.cost_bps / 10_000.0
    portfolio_frame["net_return"] = (
        portfolio_frame["gross_return"]
        - cost_rate * portfolio_frame["turnover"]
    )

    ic_rows = []
    portfolio_rows = []

    for regime_name in REGIME_NAMES:
        if regime_name == "market" and not spec.include_market_regime:
            continue

        regime_column = f"{regime_name}_regime"

        ic_table = _regime_metric_table(
            daily_ic,
            regime_daily[regime_column],
            metric_name="IC",
            spec=spec,
        )
        ic_table.insert(0, "universe", universe_name)
        ic_table.insert(1, "regime_name", regime_name)
        ic_rows.append(ic_table)

        gross_table = _regime_metric_table(
            portfolio_frame["gross_return"],
            portfolio_frame[regime_column],
            metric_name="gross_portfolio_return",
            spec=spec,
        )
        net_table = _regime_metric_table(
            portfolio_frame["net_return"],
            portfolio_frame[regime_column],
            metric_name="net_portfolio_return",
            spec=spec,
        )

        for regime_label in ("low", "high"):
            gross_subset = portfolio_frame.loc[
                portfolio_frame[regime_column] == regime_label,
                "gross_return",
            ]
            net_subset = portfolio_frame.loc[
                portfolio_frame[regime_column] == regime_label,
                "net_return",
            ]
            turnover_subset = portfolio_frame.loc[
                portfolio_frame[regime_column] == regime_label,
                "turnover",
            ]

            gross_stats = _portfolio_statistics(
                gross_subset,
                periods_per_year=spec.periods_per_year,
            )
            net_stats = _portfolio_statistics(
                net_subset,
                periods_per_year=spec.periods_per_year,
            )

            portfolio_rows.append(
                {
                    "universe": universe_name,
                    "regime_name": regime_name,
                    "regime": regime_label,
                    "gross_annualized_return": gross_stats["annualized_return"],
                    "gross_annualized_volatility": gross_stats["annualized_volatility"],
                    "gross_sharpe": gross_stats["sharpe_ratio"],
                    "gross_max_drawdown": gross_stats["maximum_drawdown"],
                    "net_annualized_return": net_stats["annualized_return"],
                    "net_sharpe": net_stats["sharpe_ratio"],
                    "net_max_drawdown": net_stats["maximum_drawdown"],
                    "mean_daily_turnover": float(turnover_subset.mean()),
                    "n_periods": int(len(gross_subset)),
                    "cost_bps": spec.cost_bps,
                }
            )

        # Add high-minus-low inference for gross and net return.
        for table in (gross_table, net_table):
            comparison = table.loc[
                table["regime"] == "high_minus_low"
            ]
            if comparison.empty:
                # A median split can legitimately produce one populated side
                # when all regime values equal the median. Keep the result
                # schema stable and report the undefined comparison as empty.
                row = {
                    "metric": table["metric"].iloc[0],
                    "regime": "high_minus_low",
                    "mean": np.nan,
                    "hac_se": np.nan,
                    "t_stat": np.nan,
                    "p_value_two_sided": np.nan,
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "n": 0,
                    "max_lag": 0,
                }
            else:
                row = comparison.iloc[0].to_dict()
            portfolio_rows.append(
                {
                    "universe": universe_name,
                    "regime_name": regime_name,
                    "regime": "high_minus_low",
                    "gross_annualized_return": np.nan,
                    "gross_annualized_volatility": np.nan,
                    "gross_sharpe": np.nan,
                    "gross_max_drawdown": np.nan,
                    "net_annualized_return": np.nan,
                    "net_sharpe": np.nan,
                    "net_max_drawdown": np.nan,
                    "mean_daily_turnover": np.nan,
                    "n_periods": row["n"],
                    "cost_bps": spec.cost_bps,
                    "comparison_metric": table["metric"].iloc[0],
                    "difference_mean_daily": row["mean"],
                    "difference_hac_se": row["hac_se"],
                    "difference_t_stat": row["t_stat"],
                    "difference_p_value": row["p_value_two_sided"],
                    "difference_ci_lower": row["ci_lower"],
                    "difference_ci_upper": row["ci_upper"],
                }
            )

    ic_results = pd.concat(ic_rows, ignore_index=True)
    portfolio_results = pd.DataFrame(portfolio_rows)

    metadata = {
        "universe": universe_name,
        "start_date": str(spec.start_date.date()),
        "end_date": str(spec.end_date.date()),
        "baseline_signal": spec.baseline_signal,
        "forecast_return": spec.forecast_return,
        "n_rows": int(len(prepared)),
        "n_symbols": int(prepared["Symbol"].nunique()),
        "date_min": str(prepared["Date"].min().date()),
        "date_max": str(prepared["Date"].max().date()),
        "n_dates": int(prepared["Date"].nunique()),
        "n_quantiles": spec.n_quantiles,
        "gross_exposure": spec.gross_exposure,
        "hac_max_lag": spec.hac_max_lag,
        "confidence_level": spec.confidence_level,
        "cost_bps": spec.cost_bps,
        "regime_split": "sample_median",
        "include_market_regime": spec.include_market_regime,
    }

    return {
        "prepared_panel": labeled,
        "regime_thresholds": thresholds,
        "daily_ic": daily_ic,
        "daily_portfolio": portfolio_frame,
        "ic_regime_inference": ic_results,
        "portfolio_regime_results": portfolio_results,
        "metadata": metadata,
    }


def run_from_project(
    project_root: str | Path,
    *,
    universes: Sequence[str] = ("NIFTY100", "NIFTY50"),
    spec: Optional[RegimeRobustnessSpec] = None,
) -> Dict[str, Dict[str, object]]:
    """Load the existing processed panels and run the frozen experiment."""
    root = Path(project_root).resolve()

    paths = {
        "NIFTY100": root / "data" / "processed" / "nifty100_research_panel.parquet",
        "NIFTY50": root / "data" / "processed" / "nifty50_research_panel.parquet",
    }

    results = {}

    for universe in universes:
        key = str(universe).upper()

        if key not in paths:
            raise ValueError(
                f"Unsupported universe '{universe}'. "
                f"Available: {sorted(paths)}"
            )

        path = paths[key]

        if not path.exists():
            raise FileNotFoundError(
                f"Required research panel not found: {path}"
            )

        raw = pd.read_parquet(path)

        results[key] = run_regime_robustness(
            raw,
            universe_name=key,
            spec=spec,
        )

    return results


__all__ = [
    "RegimeRobustnessSpec",
    "REGIME_STATE_COLUMNS",
    "REGIME_NAMES",
    "bartlett_hac_standard_error",
    "infer_hac_mean",
    "build_regime_series",
    "add_regime_labels",
    "build_signal_weighted_portfolio",
    "run_regime_robustness",
    "run_from_project",
]
