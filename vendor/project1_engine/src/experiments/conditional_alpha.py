"""
Conditional alpha experiment orchestration.

This module compares a baseline reversal signal with a
predefined conditional reversal signal.

Research flow:

    baseline / conditional signal
                ↓
        portfolio construction
                ↓
          portfolio returns
                ↓
       performance diagnostics
                ↓
       incremental return series
                ↓
          HAC statistical test

Baseline signal:

    S_base_(i,t)

Conditional signal:

    S_cond_(i,t) = S_base_(i,t) * f(Z_(i,t))

Portfolio return:

    R_p,t+1 = Σ_i w_(i,t) R_(i,t+1)

Incremental return:

    D_t = R_cond,t - R_base,t

Primary incremental hypothesis:

    H0: E[D_t] = 0
    H1: E[D_t] != 0

Inference on D_t uses HAC standard errors because portfolio
returns are time-series observations and may exhibit
heteroskedasticity and serial dependence.

Important research-design principle:

This module does NOT choose the conditioning variable,
state definition, transformation, or hyperparameters by
optimizing portfolio performance.

Those choices must be specified from the preceding
research analysis and subsequently frozen for validation
and out-of-sample testing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolio.construction import (
    build_equal_weight_long_short_portfolio,
    calculate_turnover,
)

from src.conditional_analysis.conditional_inference import (
    calculate_hac_standard_error,
    calculate_t_statistic,
    calculate_two_sided_p_value,
    calculate_confidence_interval,
)


# ---------------------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------------------

def validate_experiment_inputs(
    df: pd.DataFrame,
    baseline_signal_column: str,
    conditional_signal_column: str,
    return_column: str,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
) -> None:
    """
    Validate the columns and data types required for the experiment.
    """

    required_columns = {
        date_column,
        symbol_column,
        baseline_signal_column,
        conditional_signal_column,
        return_column,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    for column in [
        baseline_signal_column,
        conditional_signal_column,
        return_column,
    ]:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"{column} must be numeric."
            )


# ---------------------------------------------------------------------
# DATA PREPARATION
# ---------------------------------------------------------------------

def prepare_experiment_data(
    df: pd.DataFrame,
    baseline_signal_column: str,
    conditional_signal_column: str,
    return_column: str,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
) -> pd.DataFrame:
    """
    Prepare the common evaluation sample used by both strategies.

    The baseline and conditional strategies are evaluated on the
    same security-date observations so that the comparison is
    paired and does not arise simply from different samples.
    """

    validate_experiment_inputs(
        df=df,
        baseline_signal_column=baseline_signal_column,
        conditional_signal_column=conditional_signal_column,
        return_column=return_column,
        date_column=date_column,
        symbol_column=symbol_column,
    )

    result = df[
        [
            date_column,
            symbol_column,
            baseline_signal_column,
            conditional_signal_column,
            return_column,
        ]
    ].copy()

    result[date_column] = pd.to_datetime(
        result[date_column]
    )

    result = result.dropna(
        subset=[
            baseline_signal_column,
            conditional_signal_column,
            return_column,
        ]
    )

    result = (
        result
        .sort_values([date_column, symbol_column])
        .reset_index(drop=True)
    )

    return result


# ---------------------------------------------------------------------
# PORTFOLIO RETURN HANDLING
# ---------------------------------------------------------------------

def extract_portfolio_return_series(
    portfolio_returns: pd.DataFrame | pd.Series,
    date_column: str = "Date",
    return_column: str = "portfolio_return",
) -> pd.Series:
    """
    Convert portfolio-return output into a Date-indexed Series.

    The portfolio construction engine returns a DataFrame containing:

        Date
        portfolio_return

    This helper converts it into:

        index = Date
        values = portfolio return
    """

    if isinstance(portfolio_returns, pd.Series):

        result = pd.to_numeric(
            portfolio_returns,
            errors="coerce",
        ).dropna()

        if result.empty:
            raise ValueError(
                "Portfolio return series contains no valid observations."
            )

        return result

    required = {
        date_column,
        return_column,
    }

    missing = required - set(portfolio_returns.columns)

    if missing:
        raise ValueError(
            f"Missing portfolio-return columns: {sorted(missing)}"
        )

    result = portfolio_returns[
        [date_column, return_column]
    ].copy()

    result[date_column] = pd.to_datetime(
        result[date_column]
    )

    result[return_column] = pd.to_numeric(
        result[return_column],
        errors="coerce",
    )

    result = (
        result
        .dropna(subset=[return_column])
        .sort_values(date_column)
        .drop_duplicates(subset=[date_column])
    )

    if result.empty:
        raise ValueError(
            "Portfolio return series contains no valid observations."
        )

    return result.set_index(date_column)[return_column]


# ---------------------------------------------------------------------
# PORTFOLIO PERFORMANCE
# ---------------------------------------------------------------------

def calculate_portfolio_statistics(
    portfolio_returns: pd.Series,
    periods_per_year: int = 252,
) -> dict:
    """
    Calculate descriptive portfolio performance statistics.

    Statistics:

        total return
        annualized geometric return
        annualized volatility
        Sharpe ratio
        maximum drawdown
        number of observations

    The prototype Sharpe ratio assumes a zero risk-free rate.

    A more complete risk-adjusted framework, including an explicit
    risk-free rate and factor-adjusted returns, belongs to later
    risk-analysis stages.
    """

    returns = pd.to_numeric(
        portfolio_returns,
        errors="coerce",
    ).dropna()

    if returns.empty:
        raise ValueError(
            "Portfolio return series contains no valid observations."
        )

    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year must be positive."
        )

    if (returns <= -1).any():
        raise ValueError(
            "Portfolio returns contain values <= -100%, "
            "which make cumulative wealth invalid."
        )

    cumulative_growth = (
        1.0 + returns
    ).cumprod()

    total_return = (
        cumulative_growth.iloc[-1] - 1.0
    )

    annualized_return = (
        cumulative_growth.iloc[-1]
        ** (periods_per_year / len(returns))
        - 1.0
    )

    daily_volatility = returns.std(
        ddof=1
    )

    annualized_volatility = (
        daily_volatility
        * np.sqrt(periods_per_year)
    )

    # Zero-risk-free-rate Sharpe for the prototype.
    mean_daily_return = returns.mean()

    sharpe_ratio = (
        mean_daily_return
        / daily_volatility
        * np.sqrt(periods_per_year)
        if daily_volatility > 0
        else np.nan
    )

    running_max = cumulative_growth.cummax()

    drawdown = (
        cumulative_growth / running_max
    ) - 1.0

    maximum_drawdown = drawdown.min()

    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(
            annualized_volatility
        ),
        "sharpe_ratio": float(sharpe_ratio),
        "maximum_drawdown": float(
            maximum_drawdown
        ),
        "n_periods": int(len(returns)),
    }


# ---------------------------------------------------------------------
# TURNOVER STATISTICS
# ---------------------------------------------------------------------

def calculate_turnover_statistics(
    turnover: pd.Series | pd.DataFrame,
    periods_per_year: int = 252,
    date_column: str = "Date",
    turnover_column: str = "turnover",
) -> dict:
    """
    Calculate descriptive turnover statistics.

    Turnover is one-way portfolio turnover:

        TO_t = 1/2 Σ_i |w_i,t - w_i,t-1|

    The annualized turnover approximation is:

        annual_turnover ≈ mean(TO_t) * 252
    """

    if isinstance(turnover, pd.DataFrame):

        if turnover_column not in turnover.columns:
            raise ValueError(
                f"Missing turnover column: {turnover_column}"
            )

        values = pd.to_numeric(
            turnover[turnover_column],
            errors="coerce",
        ).dropna()

    else:

        values = pd.to_numeric(
            turnover,
            errors="coerce",
        ).dropna()

    if values.empty:
        return {
            "mean_daily_turnover": np.nan,
            "median_daily_turnover": np.nan,
            "p95_daily_turnover": np.nan,
            "annualized_turnover": np.nan,
            "n_periods": 0,
        }

    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year must be positive."
        )

    return {
        "mean_daily_turnover": float(
            values.mean()
        ),
        "median_daily_turnover": float(
            values.median()
        ),
        "p95_daily_turnover": float(
            values.quantile(0.95)
        ),
        "annualized_turnover": float(
            values.mean() * periods_per_year
        ),
        "n_periods": int(len(values)),
    }


# ---------------------------------------------------------------------
# SIGNAL → PORTFOLIO
# ---------------------------------------------------------------------

def run_signal_portfolio(
    df: pd.DataFrame,
    signal_column: str,
    return_column: str,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
    periods_per_year: int = 252,
) -> dict:
    """
    Construct and evaluate an equal-weighted long-short portfolio
    for a supplied signal.

    The SAME portfolio construction specification is used for
    baseline and conditional signals.

    Default:

        n_quantiles = 10
        long  = Q10
        short = Q1
        gross exposure = 1.0

    Therefore approximately:

        +50% long exposure
        -50% short exposure
    """

    (
        weighted,
        portfolio_returns,
        exposure,
    ) = build_equal_weight_long_short_portfolio(
        df=df,
        signal_column=signal_column,
        return_column=return_column,
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
        date_column=date_column,
        group_column=symbol_column,
    )

    return_series = extract_portfolio_return_series(
        portfolio_returns=portfolio_returns,
        date_column=date_column,
    )

    turnover = calculate_turnover(
        weights=weighted,
        weight_column="weight",
        date_column=date_column,
        group_column=symbol_column,
    )

    performance_statistics = calculate_portfolio_statistics(
        portfolio_returns=return_series,
        periods_per_year=periods_per_year,
    )

    turnover_statistics = calculate_turnover_statistics(
        turnover=turnover,
        periods_per_year=periods_per_year,
    )

    return {
        "weights": weighted,
        "portfolio_returns": return_series,
        "turnover": turnover,
        "exposure_statistics": exposure,
        "performance_statistics": performance_statistics,
        "turnover_statistics": turnover_statistics,
    }


# ---------------------------------------------------------------------
# DESCRIPTIVE COMPARISON
# ---------------------------------------------------------------------

def compare_portfolios(
    baseline_result: dict,
    conditional_result: dict,
) -> pd.DataFrame:
    """
    Compare descriptive performance and turnover statistics.

    This function does NOT perform statistical inference.
    """

    baseline_stats = baseline_result[
        "performance_statistics"
    ]

    conditional_stats = conditional_result[
        "performance_statistics"
    ]

    baseline_turnover = baseline_result[
        "turnover_statistics"
    ]

    conditional_turnover = conditional_result[
        "turnover_statistics"
    ]

    metrics = [
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "maximum_drawdown",
        "n_periods",
    ]

    comparison = pd.DataFrame(
        {
            "baseline": [
                baseline_stats[metric]
                for metric in metrics
            ],
            "conditional": [
                conditional_stats[metric]
                for metric in metrics
            ],
        },
        index=metrics,
    )

    comparison["difference"] = (
        comparison["conditional"]
        - comparison["baseline"]
    )

    turnover_metrics = [
        "mean_daily_turnover",
        "median_daily_turnover",
        "p95_daily_turnover",
        "annualized_turnover",
    ]

    turnover_comparison = pd.DataFrame(
        {
            "baseline": [
                baseline_turnover[metric]
                for metric in turnover_metrics
            ],
            "conditional": [
                conditional_turnover[metric]
                for metric in turnover_metrics
            ],
        },
        index=turnover_metrics,
    )

    turnover_comparison["difference"] = (
        turnover_comparison["conditional"]
        - turnover_comparison["baseline"]
    )

    comparison = pd.concat(
        [
            comparison,
            turnover_comparison,
        ]
    )

    return comparison


# ---------------------------------------------------------------------
# INCREMENTAL RETURN
# ---------------------------------------------------------------------

def calculate_return_difference(
    baseline_returns: pd.Series,
    conditional_returns: pd.Series,
) -> pd.Series:
    """
    Calculate the paired daily incremental return:

        D_t = R_cond,t - R_base,t

    The two return series are aligned by DATE rather than by
    positional index.
    """

    baseline = pd.to_numeric(
        baseline_returns,
        errors="coerce",
    ).rename("baseline")

    conditional = pd.to_numeric(
        conditional_returns,
        errors="coerce",
    ).rename("conditional")

    aligned = pd.concat(
        [
            baseline,
            conditional,
        ],
        axis=1,
        join="inner",
    ).dropna()

    if aligned.empty:
        raise ValueError(
            "Baseline and conditional return series have "
            "no common valid dates."
        )

    difference = (
        aligned["conditional"]
        - aligned["baseline"]
    )

    difference.name = (
        "conditional_minus_baseline"
    )

    return difference


# ---------------------------------------------------------------------
# INCREMENTAL RETURN DESCRIPTIVES
# ---------------------------------------------------------------------

def summarize_incremental_returns(
    incremental_returns: pd.Series,
    periods_per_year: int = 252,
) -> dict:
    """
    Calculate descriptive statistics for the incremental return:

        D_t = R_cond,t - R_base,t
    """

    difference = pd.to_numeric(
        incremental_returns,
        errors="coerce",
    ).dropna()

    if difference.empty:
        raise ValueError(
            "Incremental return series contains no valid observations."
        )

    if periods_per_year <= 0:
        raise ValueError(
            "periods_per_year must be positive."
        )

    mean_difference = difference.mean()

    annualized_difference = (
        mean_difference
        * periods_per_year
    )

    annualized_volatility = (
        difference.std(ddof=1)
        * np.sqrt(periods_per_year)
    )

    incremental_sharpe = (
        mean_difference
        / difference.std(ddof=1)
        * np.sqrt(periods_per_year)
        if difference.std(ddof=1) > 0
        else np.nan
    )

    return {
        "mean_daily_incremental_return": float(
            mean_difference
        ),
        "annualized_incremental_return": float(
            annualized_difference
        ),
        "annualized_incremental_volatility": float(
            annualized_volatility
        ),
        "incremental_sharpe": float(
            incremental_sharpe
        ),
        "n_periods": int(
            len(difference)
        ),
    }


# ---------------------------------------------------------------------
# HAC INFERENCE ON INCREMENTAL RETURNS
# ---------------------------------------------------------------------

def infer_incremental_return(
    incremental_returns: pd.Series,
    max_lag: int = 5,
    confidence_level: float = 0.95,
) -> dict:
    """
    Test whether the conditional portfolio produces statistically
    significant incremental returns relative to the baseline.

    Hypotheses:

        H0: E[D_t] = 0

        H1: E[D_t] != 0

    where:

        D_t = R_cond,t - R_base,t

    HAC standard errors account for heteroskedasticity and
    serial correlation in the incremental return series.

    The test is two-sided because we are testing whether the
    conditional specification differs from the baseline, rather
    than assuming in advance that the difference must be positive.
    """

    difference = pd.to_numeric(
        incremental_returns,
        errors="coerce",
    ).dropna()

    if difference.empty:
        raise ValueError(
            "Incremental return series contains no valid observations."
        )

    if max_lag < 0:
        raise ValueError(
            "max_lag must be non-negative."
        )

    mean_difference = float(
        difference.mean()
    )

    hac_se = calculate_hac_standard_error(
        difference,
        max_lag=max_lag,
    )

    t_statistic = calculate_t_statistic(
        mean_difference,
        hac_se,
    )

    p_value = calculate_two_sided_p_value(
        t_statistic
    )

    ci_lower, ci_upper = (
        calculate_confidence_interval(
            estimate=mean_difference,
            standard_error=hac_se,
            confidence_level=confidence_level,
        )
    )

    return {
        "mean_incremental_return": mean_difference,
        "hac_standard_error": float(hac_se),
        "t_statistic": float(t_statistic),
        "p_value_two_sided": float(p_value),
        "confidence_interval_lower": float(
            ci_lower
        ),
        "confidence_interval_upper": float(
            ci_upper
        ),
        "n_periods": int(
            len(difference)
        ),
        "max_lag": int(max_lag),
        "confidence_level": float(
            confidence_level
        ),
    }


# ---------------------------------------------------------------------
# COMPLETE EXPERIMENT
# ---------------------------------------------------------------------

def run_conditional_alpha_experiment(
    df: pd.DataFrame,
    baseline_signal_column: str,
    conditional_signal_column: str,
    return_column: str,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
    n_quantiles: int = 10,
    gross_exposure: float = 1.0,
    periods_per_year: int = 252,
    hac_max_lag: int = 5,
    confidence_level: float = 0.95,
) -> dict:
    """
    Run the complete baseline-vs-conditional experiment.

    Pipeline:

        1. Validate input data.
        2. Construct common evaluation sample.
        3. Construct baseline portfolio.
        4. Construct conditional portfolio.
        5. Calculate portfolio statistics.
        6. Calculate turnover statistics.
        7. Compare baseline and conditional portfolios.
        8. Construct paired incremental return series.
        9. Calculate incremental-return descriptives.
       10. Perform HAC inference on incremental returns.

    This module does NOT perform:

        - transaction-cost modeling,
        - factor adjustment,
        - parameter optimization,
        - multiple-testing correction,
        - out-of-sample testing,
        - placebo tests,
        - bootstrap validation.

    Those belong to later research/validation stages.
    """

    # -------------------------------------------------------------
    # 1. Prepare common sample
    # -------------------------------------------------------------

    data = prepare_experiment_data(
        df=df,
        baseline_signal_column=baseline_signal_column,
        conditional_signal_column=conditional_signal_column,
        return_column=return_column,
        date_column=date_column,
        symbol_column=symbol_column,
    )

    # -------------------------------------------------------------
    # 2. Baseline portfolio
    # -------------------------------------------------------------

    baseline_result = run_signal_portfolio(
        df=data,
        signal_column=baseline_signal_column,
        return_column=return_column,
        date_column=date_column,
        symbol_column=symbol_column,
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
        periods_per_year=periods_per_year,
    )

    # -------------------------------------------------------------
    # 3. Conditional portfolio
    # -------------------------------------------------------------

    conditional_result = run_signal_portfolio(
        df=data,
        signal_column=conditional_signal_column,
        return_column=return_column,
        date_column=date_column,
        symbol_column=symbol_column,
        n_quantiles=n_quantiles,
        gross_exposure=gross_exposure,
        periods_per_year=periods_per_year,
    )

    # -------------------------------------------------------------
    # 4. Descriptive comparison
    # -------------------------------------------------------------

    comparison = compare_portfolios(
        baseline_result=baseline_result,
        conditional_result=conditional_result,
    )

    # -------------------------------------------------------------
    # 5. Incremental return
    # -------------------------------------------------------------

    incremental_returns = calculate_return_difference(
        baseline_returns=baseline_result[
            "portfolio_returns"
        ],
        conditional_returns=conditional_result[
            "portfolio_returns"
        ],
    )

    incremental_statistics = (
        summarize_incremental_returns(
            incremental_returns=incremental_returns,
            periods_per_year=periods_per_year,
        )
    )

    # -------------------------------------------------------------
    # 6. Statistical inference
    # -------------------------------------------------------------

    incremental_inference = (
        infer_incremental_return(
            incremental_returns=incremental_returns,
            max_lag=hac_max_lag,
            confidence_level=confidence_level,
        )
    )

    return {
        "data": data,

        "baseline": baseline_result,

        "conditional": conditional_result,

        "comparison": comparison,

        "incremental_returns": incremental_returns,

        "incremental_statistics": (
            incremental_statistics
        ),

        "incremental_inference": (
            incremental_inference
        ),
    }