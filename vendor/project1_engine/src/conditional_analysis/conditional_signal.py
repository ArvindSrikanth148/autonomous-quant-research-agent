"""
Conditional reversal signal construction.

Transforms a baseline reversal signal into a candidate
conditional signal using an externally selected state variable.

The module constructs signals only. It does not select states
because they are significant, test hypotheses, or construct portfolios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def validate_signal_inputs(
    df: pd.DataFrame,
    signal_column: str,
    state_column: str,
) -> None:
    """Validate numeric signal and conditioning-variable columns."""
    required = {signal_column, state_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    for column in (signal_column, state_column):
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(f"{column} must be numeric.")


def validate_panel_keys(
    df: pd.DataFrame,
    date_column: str = "Date",
    symbol_column: str = "Symbol",
) -> None:
    """Validate the multi-security research-panel keys."""
    required = {date_column, symbol_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required panel columns: {sorted(missing)}")
    if df[[date_column, symbol_column]].isna().any().any():
        raise ValueError("Date and Symbol cannot contain missing values.")
    if df.duplicated([date_column, symbol_column]).any():
        raise ValueError("Duplicate (Date, Symbol) observations detected.")


def preserve_baseline_signal(
    df: pd.DataFrame,
    signal_column: str = "reversal_signal",
    output_column: str = "conditional_signal",
) -> pd.DataFrame:
    """Return the baseline signal unchanged."""
    if signal_column not in df.columns:
        raise ValueError(f"Missing signal column: {signal_column}")
    result = df.copy()
    result[output_column] = result[signal_column]
    return result


def apply_state_gate(
    df: pd.DataFrame,
    signal_column: str,
    state_column: str,
    active_state: int | float,
    output_column: str = "conditional_signal",
) -> pd.DataFrame:
    """
    Activate the signal only in the selected state.

    Inactive observations are represented by NaN rather than zero.
    This preserves eligibility information for downstream portfolio
    construction; zero would be interpreted as a genuine neutral signal.
    """
    validate_signal_inputs(df, signal_column, state_column)
    result = df.copy()
    result[output_column] = result[signal_column].where(
        result[state_column] == active_state
    )
    return result


def apply_binary_state_scaling(
    df: pd.DataFrame,
    signal_column: str,
    state_column: str,
    low_state_multiplier: float = 1.0,
    high_state_multiplier: float = 1.0,
    output_column: str = "conditional_signal",
) -> pd.DataFrame:
    """Scale the signal differently in predefined 0/1 states."""
    validate_signal_inputs(df, signal_column, state_column)
    states = set(df[state_column].dropna().unique())
    invalid = states - {0, 1}
    if invalid:
        raise ValueError(
            "Binary state scaling requires state values 0 or 1. "
            f"Found: {sorted(invalid)}"
        )
    result = df.copy()
    result[output_column] = np.where(
        result[state_column] == 1,
        result[signal_column] * high_state_multiplier,
        result[signal_column] * low_state_multiplier,
    )
    result.loc[result[state_column].isna(), output_column] = np.nan
    return result


def apply_continuous_state_scaling(
    df: pd.DataFrame,
    signal_column: str,
    state_column: str,
    state_coefficient: float,
    output_column: str = "conditional_signal",
) -> pd.DataFrame:
    """Apply S_cond = S * (1 + lambda Z)."""
    validate_signal_inputs(df, signal_column, state_column)
    result = df.copy()
    result[output_column] = (
        result[signal_column]
        * (1.0 + state_coefficient * result[state_column])
    )
    return result


def apply_clipped_state_scaling(
    df: pd.DataFrame,
    signal_column: str,
    state_column: str,
    state_coefficient: float,
    minimum_multiplier: float = 0.0,
    maximum_multiplier: float = 2.0,
    output_column: str = "conditional_signal",
) -> pd.DataFrame:
    """Apply continuous state scaling with a bounded multiplier."""
    validate_signal_inputs(df, signal_column, state_column)
    if minimum_multiplier > maximum_multiplier:
        raise ValueError("minimum_multiplier cannot exceed maximum_multiplier.")
    result = df.copy()
    multiplier = (
        1.0 + state_coefficient * result[state_column]
    ).clip(
        lower=minimum_multiplier,
        upper=maximum_multiplier,
    )
    result[output_column] = result[signal_column] * multiplier
    return result


def winsorize_state(
    df: pd.DataFrame,
    state_column: str,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
    output_column: str | None = None,
    date_column: str | None = "Date",
    cross_sectional: bool = True,
) -> pd.DataFrame:
    """
    Winsorize a conditioning variable.

    By default, quantiles are computed separately within each date,
    preventing future dates from influencing today's state transformation.
    """
    if state_column not in df.columns:
        raise ValueError(f"Missing state column: {state_column}")
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("Quantiles must satisfy 0 <= lower < upper <= 1.")

    result = df.copy()
    output = output_column or state_column

    if cross_sectional:
        if date_column is None or date_column not in result.columns:
            raise ValueError(
                "date_column is required for cross-sectional winsorization."
            )
        result[date_column] = pd.to_datetime(result[date_column])
        result[output] = result.groupby(date_column)[state_column].transform(
            lambda x: x.clip(
                lower=x.quantile(lower_quantile),
                upper=x.quantile(upper_quantile),
            )
        )
    else:
        lower = result[state_column].quantile(lower_quantile)
        upper = result[state_column].quantile(upper_quantile)
        result[output] = result[state_column].clip(lower=lower, upper=upper)

    return result


def standardize_state_cross_sectionally(
    df: pd.DataFrame,
    state_column: str,
    date_column: str = "Date",
    output_column: str | None = None,
) -> pd.DataFrame:
    """Standardize Z within each date using the cross-sectional mean and SD."""
    required = {state_column, date_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    output = output_column or f"{state_column}_zscore"

    def zscore(x: pd.Series) -> pd.Series:
        std = x.std(ddof=1)
        if pd.isna(std) or std == 0:
            return pd.Series(np.nan, index=x.index)
        return (x - x.mean()) / std

    result[output] = result.groupby(date_column)[state_column].transform(zscore)
    return result
