from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolio.construction import (
    build_equal_weight_long_short_portfolio,
    calculate_turnover,
)


# ---------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------

def validate_subperiod_inputs(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
) -> None:
    required = {
        date_column,
        signal_column,
        return_column,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
        raise TypeError(
            f"{date_column} must be datetime-like."
        )


def validate_subperiods(
    subperiods: dict[str, tuple[str, str]],
) -> None:
    if not subperiods:
        raise ValueError("subperiods cannot be empty.")

    for name, (start, end) in subperiods.items():
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)

        if start_ts > end_ts:
            raise ValueError(
                f"Subperiod '{name}' has start after end."
            )


# ---------------------------------------------------------------------
# SUBPERIOD ASSIGNMENT
# ---------------------------------------------------------------------

def assign_subperiods(
    df: pd.DataFrame,
    subperiods: dict[str, tuple[str, str]],
    date_column: str = "Date",
) -> pd.DataFrame:
    """
    Assign each observation to a predefined chronological subperiod.

    Parameters
    ----------
    df:
        Security-level research panel.

    subperiods:
        Mapping:

            {
                "2015-2017": ("2015-01-01", "2017-12-31"),
                ...
            }

    Returns
    -------
    pd.DataFrame
        Copy of df with a new `subperiod` column.
    """

    validate_subperiods(subperiods)

    result = df.copy()

    result["subperiod"] = pd.NA

    for name, (start, end) in subperiods.items():
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)

        mask = (
            (result[date_column] >= start_ts)
            & (result[date_column] <= end_ts)
        )

        result.loc[mask, "subperiod"] = name

    return result


# ---------------------------------------------------------------------
# CROSS-SECTIONAL IC
# ---------------------------------------------------------------------

def calculate_daily_ic(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
) -> pd.DataFrame:
    """
    Calculate one cross-sectional Spearman IC observation per date.
    """

    records = []

    for date, group in df.groupby(date_column):

        subset = group[
            [signal_column, return_column]
        ].dropna()

        if len(subset) < 3:
            continue

        ic = subset[signal_column].corr(
            subset[return_column],
            method="spearman",
        )

        if pd.isna(ic):
            continue

        records.append(
            {
                date_column: date,
                "IC": float(ic),
                "n_stocks": int(len(subset)),
            }
        )

    return pd.DataFrame(records)


def summarize_ic(
    daily_ic: pd.DataFrame,
) -> dict[str, float]:
    """
    Summarize the time series of daily cross-sectional IC.
    """

    if daily_ic.empty:
        return {
            "mean_ic": np.nan,
            "median_ic": np.nan,
            "std_ic": np.nan,
            "ic_t_stat": np.nan,
            "positive_ic_fraction": np.nan,
            "ic_observations": 0,
        }

    ic = pd.to_numeric(
        daily_ic["IC"],
        errors="coerce",
    ).dropna()

    if len(ic) == 0:
        return {
            "mean_ic": np.nan,
            "median_ic": np.nan,
            "std_ic": np.nan,
            "ic_t_stat": np.nan,
            "positive_ic_fraction": np.nan,
            "ic_observations": 0,
        }

    mean_ic = float(ic.mean())
    std_ic = float(ic.std(ddof=1))

    if len(ic) > 1 and std_ic > 0:
        t_stat = (
            mean_ic
            / (std_ic / np.sqrt(len(ic)))
        )
    else:
        t_stat = np.nan

    return {
        "mean_ic": mean_ic,
        "median_ic": float(ic.median()),
        "std_ic": std_ic,
        "ic_t_stat": float(t_stat),
        "positive_ic_fraction": float(
            (ic > 0).mean()
        ),
        "ic_observations": int(len(ic)),
    }


# ---------------------------------------------------------------------
# PORTFOLIO PERFORMANCE
# ---------------------------------------------------------------------

def calculate_portfolio_statistics(
    portfolio_returns: pd.Series,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """
    Calculate basic portfolio performance statistics.

    Sharpe uses a zero risk-free rate, consistent with
    the existing development/OOS analysis.
    """

    returns = pd.to_numeric(
        portfolio_returns,
        errors="coerce",
    ).dropna()

    if returns.empty:
        return {
            "total_return": np.nan,
            "annualized_return": np.nan,
            "annualized_volatility": np.nan,
            "sharpe_ratio": np.nan,
            "maximum_drawdown": np.nan,
            "portfolio_observations": 0,
        }

    wealth = (1.0 + returns).cumprod()

    total_return = wealth.iloc[-1] - 1.0

    annualized_return = (
        wealth.iloc[-1]
        ** (periods_per_year / len(returns))
        - 1.0
    )

    volatility = (
        returns.std(ddof=1)
        * np.sqrt(periods_per_year)
    )

    if returns.std(ddof=1) > 0:
        sharpe = (
            returns.mean()
            / returns.std(ddof=1)
            * np.sqrt(periods_per_year)
        )
    else:
        sharpe = np.nan

    running_max = wealth.cummax()

    drawdown = (
        wealth / running_max
    ) - 1.0

    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(volatility),
        "sharpe_ratio": float(sharpe),
        "maximum_drawdown": float(drawdown.min()),
        "portfolio_observations": int(len(returns)),
    }


def calculate_turnover_statistics(
    turnover: pd.DataFrame,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """
    Summarize daily one-way portfolio turnover.
    """

    if turnover.empty:
        return {
            "mean_daily_turnover": np.nan,
            "median_daily_turnover": np.nan,
            "annualized_turnover": np.nan,
        }

    values = pd.to_numeric(
        turnover["turnover"],
        errors="coerce",
    ).dropna()

    if values.empty:
        return {
            "mean_daily_turnover": np.nan,
            "median_daily_turnover": np.nan,
            "annualized_turnover": np.nan,
        }

    return {
        "mean_daily_turnover": float(values.mean()),
        "median_daily_turnover": float(values.median()),
        "annualized_turnover": float(
            values.mean() * periods_per_year
        ),
    }


# ---------------------------------------------------------------------
# COMPLETE SUBPERIOD ANALYSIS
# ---------------------------------------------------------------------

def run_subperiod_stability_analysis(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    subperiods: dict[str, tuple[str, str]],
    date_column: str = "Date",
    group_column: str = "Symbol",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """
    Run the frozen reversal strategy independently in each
    predefined chronological subperiod.

    The signal specification and portfolio construction are
    unchanged across all periods.
    """

    validate_subperiod_inputs(
        df=df,
        signal_column=signal_column,
        return_column=return_column,
        date_column=date_column,
    )

    data = assign_subperiods(
        df=df,
        subperiods=subperiods,
        date_column=date_column,
    )

    results = []

    for period_name, (start, end) in subperiods.items():

        period = data[
            data["subperiod"] == period_name
        ].copy()

        if period.empty:
            continue

        # -------------------------------------------------------------
        # IC
        # -------------------------------------------------------------

        daily_ic = calculate_daily_ic(
            df=period,
            signal_column=signal_column,
            return_column=return_column,
            date_column=date_column,
        )

        ic_summary = summarize_ic(
            daily_ic
        )

        # -------------------------------------------------------------
        # PORTFOLIO
        # -------------------------------------------------------------

        valid_portfolio_data = period[
            [
                date_column,
                group_column,
                signal_column,
                return_column,
            ]
        ].dropna(
            subset=[
                signal_column,
                return_column,
            ]
        )

        if valid_portfolio_data.empty:
            portfolio_summary = {
                "total_return": np.nan,
                "annualized_return": np.nan,
                "annualized_volatility": np.nan,
                "sharpe_ratio": np.nan,
                "maximum_drawdown": np.nan,
                "portfolio_observations": 0,
                "mean_daily_turnover": np.nan,
                "median_daily_turnover": np.nan,
                "annualized_turnover": np.nan,
            }

        else:

            weighted, portfolio_returns, _ = (
                build_equal_weight_long_short_portfolio(
                    df=valid_portfolio_data,
                    signal_column=signal_column,
                    return_column=return_column,
                    n_quantiles=n_quantiles,
                    gross_exposure=gross_exposure,
                    date_column=date_column,
                    group_column=group_column,
                )
            )

            performance = (
                calculate_portfolio_statistics(
                    portfolio_returns=portfolio_returns[
                        "portfolio_return"
                    ],
                    periods_per_year=periods_per_year,
                )
            )

            turnover = calculate_turnover(
                weights=weighted,
                date_column=date_column,
            )

            turnover_stats = (
                calculate_turnover_statistics(
                    turnover=turnover,
                    periods_per_year=periods_per_year,
                )
            )

            portfolio_summary = {
                **performance,
                **turnover_stats,
            }

        results.append(
            {
                "subperiod": period_name,
                "start": pd.Timestamp(start),
                "end": pd.Timestamp(end),
                **ic_summary,
                **portfolio_summary,
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values("start")
        .reset_index(drop=True)
    )