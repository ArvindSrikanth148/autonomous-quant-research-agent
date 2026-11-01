"""
Statistical inference for signal-decay analysis.

This module evaluates horizon-specific Information Coefficients.

For each forecast horizon h:

    IC_t(h) = Corr_i(S_(i,t), R_(i,t -> t+h))

The primary inference uses HAC/Newey-West standard errors.
Non-overlapping estimates are retained as a robustness check.

Multiple-testing correction is deliberately handled later in
the validation/falsification stage.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd


def validate_ic_decay_data(
    ic_df: pd.DataFrame,
    horizon_column: str = "horizon",
    ic_column: str = "IC",
) -> None:
    """Validate horizon-specific IC observations."""

    required = {horizon_column, ic_column}
    missing = required - set(ic_df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if ic_df.empty:
        raise ValueError("IC decay DataFrame is empty.")

    if not pd.api.types.is_numeric_dtype(ic_df[horizon_column]):
        raise TypeError(
            f"{horizon_column} must be numeric."
        )

    if not pd.api.types.is_numeric_dtype(ic_df[ic_column]):
        raise TypeError(
            f"{ic_column} must be numeric."
        )


def validate_horizon(horizon: int) -> None:
    """Validate one positive forecast horizon."""

    if (
        not isinstance(horizon, (int, np.integer))
        or isinstance(horizon, bool)
        or horizon <= 0
    ):
        raise ValueError(
            "horizon must be a positive integer."
        )


def validate_horizons(
    horizons: tuple[int, ...],
) -> None:
    """Validate a collection of positive, unique horizons."""

    if not horizons:
        raise ValueError("horizons cannot be empty.")

    for horizon in horizons:
        validate_horizon(horizon)

    if len(set(horizons)) != len(horizons):
        raise ValueError(
            "horizons must not contain duplicates."
        )


def validate_hac_bandwidth(
    bandwidth: int,
) -> None:
    """Validate a positive HAC bandwidth."""

    if (
        not isinstance(bandwidth, (int, np.integer))
        or isinstance(bandwidth, bool)
    ):
        raise TypeError("bandwidth must be an integer.")

    if bandwidth < 1:
        raise ValueError(
            "bandwidth must be at least 1."
        )


def calculate_mean_ic_by_horizon(
    ic_df: pd.DataFrame,
    horizon_column: str = "horizon",
    ic_column: str = "IC",
) -> pd.DataFrame:
    """
    Calculate mean IC, standard deviation and observation
    count separately for each horizon.
    """

    validate_ic_decay_data(
        ic_df,
        horizon_column,
        ic_column,
    )

    data = ic_df[
        [horizon_column, ic_column]
    ].dropna()

    return (
        data.groupby(horizon_column)[ic_column]
        .agg(
            mean_ic="mean",
            std_ic="std",
            observations="count",
        )
        .reset_index()
        .sort_values(horizon_column)
        .reset_index(drop=True)
    )


def _clean_values(
    values: pd.Series,
    min_observations: int = 2,
) -> pd.Series:
    """Convert observations to finite numeric values."""

    cleaned = pd.to_numeric(
        values,
        errors="coerce",
    ).dropna()

    if not np.isfinite(cleaned).all():
        raise ValueError(
            "IC series contains non-finite values."
        )

    if len(cleaned) < min_observations:
        raise ValueError(
            f"At least {min_observations} valid observations "
            "are required."
        )

    return cleaned.astype(float)


def calculate_autocovariance(
    values: pd.Series,
    lag: int,
) -> float:
    """Calculate sample autocovariance at a specified lag."""

    cleaned = _clean_values(values)

    if not isinstance(lag, (int, np.integer)):
        raise TypeError("lag must be an integer.")

    if lag < 0:
        raise ValueError(
            "lag must be non-negative."
        )

    n = len(cleaned)

    if lag >= n:
        raise ValueError(
            "lag must be smaller than the number of observations."
        )

    centered = (
        cleaned.to_numpy()
        - cleaned.mean()
    )

    if lag == 0:
        return float(
            np.mean(centered ** 2)
        )

    return float(
        np.mean(
            centered[lag:]
            * centered[:-lag]
        )
    )


def calculate_hac_standard_error(
    values: pd.Series,
    bandwidth: int,
) -> float:
    """
    Calculate the Newey-West/HAC standard error
    of the sample mean.
    """

    cleaned = _clean_values(values)
    validate_hac_bandwidth(bandwidth)

    n = len(cleaned)
    bandwidth = min(bandwidth, n - 1)

    gamma_0 = calculate_autocovariance(
        cleaned,
        lag=0,
    )

    long_run_variance = gamma_0

    for lag in range(1, bandwidth + 1):
        gamma_k = calculate_autocovariance(
            cleaned,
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

    if long_run_variance < 0:

        if np.isclose(
            long_run_variance,
            0.0,
            atol=1e-12,
        ):
            long_run_variance = 0.0
        else:
            raise ValueError(
                "HAC long-run variance is negative."
            )

    return float(
        np.sqrt(
            long_run_variance / n
        )
    )


def calculate_t_statistic(
    mean_ic: float,
    standard_error: float,
) -> float:
    """Calculate t = mean IC / standard error."""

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
            "standard_error cannot be negative."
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
    """Calculate the upper-tail normal-approximation p-value."""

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


def calculate_confidence_interval(
    mean_ic: float,
    standard_error: float,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Calculate a two-sided normal-approximation confidence interval."""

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
        0.5 + confidence_level / 2
    )

    margin = (
        critical_value
        * standard_error
    )

    return (
        float(mean_ic - margin),
        float(mean_ic + margin),
    )


def infer_horizon(
    horizon_df: pd.DataFrame,
    horizon: int,
    bandwidth: int,
    ic_column: str = "IC",
    confidence_level: float = 0.95,
    min_observations: int = 30,
) -> dict[str, float]:
    """
    Perform statistical inference for one forecast horizon.
    """

    validate_horizon(horizon)
    validate_hac_bandwidth(bandwidth)

    if ic_column not in horizon_df.columns:
        raise ValueError(
            f"Missing IC column: {ic_column}"
        )

    if min_observations < 2:
        raise ValueError(
            "min_observations must be at least 2."
        )

    values = _clean_values(
        horizon_df[ic_column],
        min_observations=min_observations,
    )

    mean_ic = float(values.mean())

    iid_se = float(
        values.std(ddof=1)
        / np.sqrt(len(values))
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

    p_value = calculate_one_sided_p_value(
        hac_t
    )

    ci_low, ci_high = calculate_confidence_interval(
        mean_ic,
        hac_se,
        confidence_level=confidence_level,
    )

    return {
        "horizon": float(horizon),
        "mean_ic": mean_ic,
        "observations": float(len(values)),
        "iid_standard_error": iid_se,
        "iid_t_statistic": iid_t,
        "hac_standard_error": hac_se,
        "hac_t_statistic": hac_t,
        "one_sided_p_value": p_value,
        "confidence_interval_low": ci_low,
        "confidence_interval_high": ci_high,
        "hac_bandwidth": float(bandwidth),
    }


def infer_ic_decay(
    ic_df: pd.DataFrame,
    horizons: tuple[int, ...] | None = None,
    bandwidth: int = 5,
    horizon_column: str = "horizon",
    ic_column: str = "IC",
    confidence_level: float = 0.95,
    min_observations: int = 30,
) -> pd.DataFrame:
    """
    Perform horizon-specific HAC inference across an IC decay curve.
    """

    validate_ic_decay_data(
        ic_df,
        horizon_column,
        ic_column,
    )
    validate_hac_bandwidth(bandwidth)

    if horizons is None:
        horizons = tuple(
            sorted(
                ic_df[horizon_column]
                .dropna()
                .astype(int)
                .unique()
            )
        )
    else:
        validate_horizons(horizons)

    results = []

    for horizon in horizons:

        horizon_data = ic_df.loc[
            ic_df[horizon_column] == horizon
        ]

        if horizon_data.empty:
            continue

        results.append(
            infer_horizon(
                horizon_df=horizon_data,
                horizon=horizon,
                bandwidth=bandwidth,
                ic_column=ic_column,
                confidence_level=confidence_level,
                min_observations=min_observations,
            )
        )

    if not results:
        return pd.DataFrame(
            columns=[
                "horizon",
                "mean_ic",
                "observations",
                "iid_standard_error",
                "iid_t_statistic",
                "hac_standard_error",
                "hac_t_statistic",
                "one_sided_p_value",
                "confidence_interval_low",
                "confidence_interval_high",
                "hac_bandwidth",
            ]
        )

    return (
        pd.DataFrame(results)
        .sort_values("horizon")
        .reset_index(drop=True)
    )


def extract_non_overlapping_dates(
    dates: pd.Series,
    horizon: int,
) -> pd.Series:
    """
    Select every h-th chronological date.

    This is a robustness construction intended to reduce
    dependence caused by overlapping h-period forward returns.
    """

    validate_horizon(horizon)

    converted = pd.to_datetime(dates)

    if converted.isna().any():
        raise ValueError(
            "dates contains invalid or missing values."
        )

    ordered_dates = (
        converted
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    keep_dates = set(
        ordered_dates.iloc[::horizon]
    )

    return converted.isin(keep_dates)


def calculate_non_overlapping_ic(
    ic_df: pd.DataFrame,
    horizon: int,
    date_column: str = "Date",
    ic_column: str = "IC",
) -> pd.DataFrame:
    """
    Construct a non-overlapping IC sample for one horizon.

    This is a robustness analysis, not a replacement for
    primary HAC inference.
    """

    validate_horizon(horizon)

    required = {
        date_column,
        ic_column,
    }
    missing = required - set(ic_df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    result = ic_df.copy()

    result[date_column] = pd.to_datetime(
        result[date_column],
        errors="coerce",
    )

    if result[date_column].isna().any():
        raise ValueError(
            f"{date_column} contains invalid or missing dates."
        )

    result = (
        result
        .sort_values(date_column)
        .reset_index(drop=True)
    )

    mask = extract_non_overlapping_dates(
        result[date_column],
        horizon=horizon,
    )

    return (
        result.loc[mask]
        .reset_index(drop=True)
    )


def infer_non_overlapping_horizon(
    horizon_df: pd.DataFrame,
    horizon: int,
    bandwidth: int,
    date_column: str = "Date",
    ic_column: str = "IC",
    confidence_level: float = 0.95,
    min_observations: int = 10,
) -> dict[str, float]:
    """
    Perform inference on the non-overlapping sample for one horizon.

    This remains a robustness test. HAC inference is retained because
    non-overlapping observations are not guaranteed to be independent.
    """

    validate_horizon(horizon)

    non_overlapping = calculate_non_overlapping_ic(
        horizon_df,
        horizon=horizon,
        date_column=date_column,
        ic_column=ic_column,
    )

    values = _clean_values(
        non_overlapping[ic_column],
        min_observations=min_observations,
    )

    mean_ic = float(values.mean())

    iid_se = float(
        values.std(ddof=1)
        / np.sqrt(len(values))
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

    p_value = calculate_one_sided_p_value(
        hac_t
    )

    ci_low, ci_high = calculate_confidence_interval(
        mean_ic,
        hac_se,
        confidence_level=confidence_level,
    )

    return {
        "horizon": float(horizon),
        "mean_ic": mean_ic,
        "observations": float(len(values)),
        "iid_standard_error": iid_se,
        "iid_t_statistic": iid_t,
        "hac_standard_error": hac_se,
        "hac_t_statistic": hac_t,
        "one_sided_p_value": p_value,
        "confidence_interval_low": ci_low,
        "confidence_interval_high": ci_high,
        "hac_bandwidth": float(bandwidth),
    }


def infer_non_overlapping_ic_decay(
    ic_df: pd.DataFrame,
    horizons: tuple[int, ...] | None = None,
    bandwidth: int = 5,
    horizon_column: str = "horizon",
    date_column: str = "Date",
    ic_column: str = "IC",
    confidence_level: float = 0.95,
    min_observations: int = 10,
) -> pd.DataFrame:
    """
    Perform non-overlapping robustness inference across horizons.
    """

    required = {
        horizon_column,
        date_column,
        ic_column,
    }
    missing = required - set(ic_df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not pd.api.types.is_numeric_dtype(
        ic_df[horizon_column]
    ):
        raise TypeError(
            f"{horizon_column} must be numeric."
        )

    validate_hac_bandwidth(bandwidth)

    if horizons is None:
        horizons = tuple(
            sorted(
                ic_df[horizon_column]
                .dropna()
                .astype(int)
                .unique()
            )
        )
    else:
        validate_horizons(horizons)

    results = []

    for horizon in horizons:

        horizon_data = ic_df.loc[
            ic_df[horizon_column] == horizon
        ].copy()

        if horizon_data.empty:
            continue

        results.append(
            infer_non_overlapping_horizon(
                horizon_df=horizon_data,
                horizon=horizon,
                bandwidth=bandwidth,
                date_column=date_column,
                ic_column=ic_column,
                confidence_level=confidence_level,
                min_observations=min_observations,
            )
        )

    columns = [
        "horizon",
        "mean_ic",
        "observations",
        "iid_standard_error",
        "iid_t_statistic",
        "hac_standard_error",
        "hac_t_statistic",
        "one_sided_p_value",
        "confidence_interval_low",
        "confidence_interval_high",
        "hac_bandwidth",
    ]

    if not results:
        return pd.DataFrame(columns=columns)

    return (
        pd.DataFrame(results)
        .sort_values("horizon")
        .reset_index(drop=True)
    )
