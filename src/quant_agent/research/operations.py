"""Safe built-in operations for tabular quantitative research plans."""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from quant_agent.research.signal_evaluator import evaluate_signal
from quant_agent.schemas.signal import SignalExpression


def _series(value: Any, label: str) -> pd.Series:
    if not isinstance(value, pd.Series):
        raise TypeError(f"{label} must resolve to a pandas Series")
    return pd.to_numeric(value, errors="raise").astype(float)


def _valid_pairs(left: pd.Series, right: pd.Series) -> tuple[pd.Series, pd.Series]:
    if not left.index.equals(right.index):
        raise ValueError("Series inputs must have identical indexes and row alignment")
    pair = pd.concat([left.rename("left"), right.rename("right")], axis=1)
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    return pair["left"], pair["right"]


def signal_evaluate(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Evaluate a validated expression tree against the context dataset."""
    dataset = inputs.get("dataset", context.dataset)
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("dataset must resolve to a pandas DataFrame")
    expression = inputs.get("expression")
    if isinstance(expression, dict):
        expression = SignalExpression.model_validate(expression)
    if not isinstance(expression, SignalExpression):
        raise TypeError("expression must be a SignalExpression or its validated dictionary")
    features = inputs.get("feature_columns", context.feature_columns)
    features = list(features)
    if context.target_column in features:
        raise ValueError("The target column cannot be used as a signal feature")
    return {
        "signal": evaluate_signal(
            expression,
            dataset,
            feature_columns=list(features),
            timestamp_column=inputs.get("timestamp_column", context.timestamp_column),
            entity_column=inputs.get("entity_column", context.entity_column),
        ),
        "expression": expression.model_dump(mode="json"),
    }


def cross_sectional_ic(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Calculate daily Pearson IC and Spearman Rank IC for a candidate signal."""
    signal = _series(inputs.get("signal"), "signal")
    dataset = inputs.get("dataset", context.dataset)
    target_column = inputs.get("target_column", context.target_column)
    date_column = inputs.get("timestamp_column", context.timestamp_column)
    if target_column not in dataset.columns:
        raise ValueError(f"Target column is missing: {target_column!r}")
    if date_column not in dataset.columns:
        raise ValueError(f"Timestamp column is missing: {date_column!r}")
    target = pd.to_numeric(dataset[target_column], errors="raise").astype(float)
    left, right = _valid_pairs(signal, target)
    dates = dataset.loc[left.index, date_column]
    aligned = pd.DataFrame({"date": dates, "signal": left, "target": right})
    rows: list[dict[str, Any]] = []
    for date, group in aligned.groupby("date", sort=True):
        if len(group) < int(inputs.get("min_observations", 3)):
            continue
        if group["signal"].nunique() < 2 or group["target"].nunique() < 2:
            ic = rank_ic = np.nan
        else:
            ic = group["signal"].corr(group["target"], method="pearson")
            rank_ic = group["signal"].corr(group["target"], method="spearman")
        rows.append({"date": date, "observations": len(group), "ic": ic, "rank_ic": rank_ic})
    daily = pd.DataFrame(rows, columns=["date", "observations", "ic", "rank_ic"])
    if daily.empty:
        raise ValueError("No dates have enough usable observations for IC evaluation")
    return {
        "daily_metrics": daily,
        "mean_ic": _finite_mean(daily["ic"]),
        "mean_rank_ic": _finite_mean(daily["rank_ic"]),
        "ic_observations": int(daily["ic"].notna().sum()),
        "rank_ic_observations": int(daily["rank_ic"].notna().sum()),
        "rows_evaluated": int(len(left)),
    }


def correlation(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Compare two row-aligned numeric series using Pearson or Spearman correlation."""
    left, right = _valid_pairs(_series(inputs.get("left"), "left"), _series(inputs.get("right"), "right"))
    method = inputs.get("method", "spearman")
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'")
    value = left.corr(right, method=method) if len(left) >= 2 else np.nan
    return {"correlation": _finite_or_none(value), "method": method, "observations": len(left)}


def subgroup_ic(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Evaluate mean daily IC separately across values of a categorical subgroup."""
    signal = _series(inputs.get("signal"), "signal")
    dataset = inputs.get("dataset", context.dataset)
    target_column = inputs.get("target_column", context.target_column)
    group_column = inputs.get("group_column")
    date_column = inputs.get("timestamp_column", context.timestamp_column)
    for column in (target_column, group_column, date_column):
        if not isinstance(column, str) or column not in dataset:
            raise ValueError(f"Required subgroup column is missing: {column!r}")
    target = pd.to_numeric(dataset[target_column], errors="raise")
    frame = pd.DataFrame({
        "date": dataset[date_column],
        "group": dataset[group_column],
        "signal": signal,
        "target": target,
    }).replace([np.inf, -np.inf], np.nan).dropna()
    minimum = int(inputs.get("min_observations", 3))
    rows = []
    for (label, date), group in frame.groupby(["group", "date"], sort=True, dropna=False):
        if len(group) < minimum or group.signal.nunique() < 2 or group.target.nunique() < 2:
            continue
        rows.append({"group": label, "date": date, "ic": group.signal.corr(group.target),
                     "rank_ic": group.signal.corr(group.target, method="spearman"),
                     "observations": len(group)})
    daily = pd.DataFrame(rows, columns=["group", "date", "ic", "rank_ic", "observations"])
    if daily.empty:
        raise ValueError("No subgroup/date cells have enough usable observations")
    summary = daily.groupby("group", dropna=False).agg(
        mean_ic=("ic", "mean"), mean_rank_ic=("rank_ic", "mean"),
        dates=("date", "nunique"), observations=("observations", "sum")
    ).reset_index()
    return {"daily_metrics": daily, "summary": summary}


def paired_ic_comparison(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Compare two compatible daily IC series with paired Newey-West inference.

    The estimand is mean(left IC - right IC) on common dates. Bartlett HAC
    standard errors account for short-range serial dependence; inference uses
    a large-sample normal approximation and remains descriptive for short samples.
    """
    left_frame, right_frame = inputs.get("left"), inputs.get("right")
    if not isinstance(left_frame, pd.DataFrame) or not isinstance(right_frame, pd.DataFrame):
        raise TypeError("left and right must be daily IC DataFrames")
    date_column = inputs.get("date_column", "date")
    ic_column = inputs.get("ic_column", "ic")
    for frame, name in ((left_frame, "left"), (right_frame, "right")):
        if date_column not in frame or ic_column not in frame:
            raise ValueError(f"{name} daily IC data must contain {date_column!r} and {ic_column!r}")
        if frame[date_column].duplicated().any():
            raise ValueError(f"{name} daily IC data must have unique dates")
    left = left_frame[[date_column, ic_column]].rename(columns={ic_column: "left_ic"})
    right = right_frame[[date_column, ic_column]].rename(columns={ic_column: "right_ic"})
    left["left_ic"] = pd.to_numeric(left["left_ic"], errors="raise")
    right["right_ic"] = pd.to_numeric(right["right_ic"], errors="raise")
    paired = left.merge(right, on=date_column, how="inner", validate="one_to_one").sort_values(date_column)
    paired = paired.replace([np.inf, -np.inf], np.nan).dropna(subset=["left_ic", "right_ic"])
    n = len(paired)
    if n < 3:
        raise ValueError("paired IC comparison requires at least three common non-missing dates")
    difference = (paired["left_ic"] - paired["right_ic"]).to_numpy(dtype=float)
    mean_difference = float(np.mean(difference))
    max_lag = inputs.get("max_lag", min(int(np.floor(4 * (n / 100) ** (2 / 9))), n - 1))
    if type(max_lag) is not int or not 0 <= max_lag < n:
        raise ValueError("max_lag must be an integer in [0, common_dates - 1]")
    demeaned = difference - mean_difference
    long_run_variance = float(np.dot(demeaned, demeaned) / n)
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        covariance = float(np.dot(demeaned[lag:], demeaned[:-lag]) / n)
        long_run_variance += 2.0 * weight * covariance
    hac_se = float(np.sqrt(max(0.0, long_run_variance) / n))
    zero_variance_tolerance = np.finfo(float).eps * max(
        1.0, abs(float(paired["left_ic"].mean())), abs(float(paired["right_ic"].mean()))
    ) * 10
    degenerate = hac_se <= zero_variance_tolerance
    if degenerate:
        hac_se = 0.0
        t_statistic = p_value = ci_lower = ci_upper = None
    else:
        from scipy.stats import norm
        t_statistic = mean_difference / hac_se
        p_value = float(2.0 * norm.sf(abs(t_statistic)))
        critical = float(norm.ppf(0.975))
        ci_lower, ci_upper = mean_difference - critical * hac_se, mean_difference + critical * hac_se
    comparison = {
        "n_common_dates": n,
        "mean_ic_left": float(paired["left_ic"].mean()),
        "mean_ic_right": float(paired["right_ic"].mean()),
        "mean_ic_difference": mean_difference,
        "hac_standard_error": hac_se,
        "max_lag": max_lag,
        "t_statistic": t_statistic,
        "p_value_two_sided": p_value,
        "confidence_interval_lower": ci_lower,
        "confidence_interval_upper": ci_upper,
        "inference_status": "degenerate_zero_variance" if degenerate else "estimable",
    }
    return {"comparison": comparison, **comparison}


def temporal_split(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Compatibility adapter to Project 1's chronological OOS split.

    The public Project 2 operation ID and result keys remain stable for persisted
    plans. Project 1 owns the partition calculation; this adapter binds the
    execution-context panel and restores its original date representation.
    """
    column = inputs.get("timestamp_column", context.timestamp_column)
    if column not in context.dataset:
        raise ValueError(f"Timestamp column is missing: {column!r}")
    split = pd.Timestamp(inputs["split_date"])
    panel = context.dataset.copy()
    row_id = "__qa_project1_split_row_id__"
    while row_id in panel.columns:
        row_id = f"_{row_id}"
    panel[row_id] = np.arange(len(panel), dtype=np.int64)
    panel[column] = pd.to_datetime(panel[column], errors="raise")
    project1_result = _project1_temporal_split_handler()(
        context,
        {"panel": panel, "split_date": split, "date_column": column},
    )

    def restore_partition(key: str) -> pd.DataFrame:
        positions = project1_result[key][row_id].to_numpy(dtype=np.int64)
        return context.dataset.iloc[positions].copy()

    discovery = restore_partition("result_1")
    validation = restore_partition("result_2")
    return {
        "discovery": discovery,
        "validation": validation,
        "split_date": split,
        "discovery_rows": int(len(discovery)),
        "validation_rows": int(len(validation)),
    }


@lru_cache(maxsize=1)
def _project1_temporal_split_handler() -> Any:
    """Resolve the trusted Project 1 split wrapper once for the compatibility ID."""
    from quant_agent.adapters.project1_operations import build_composable_registry

    registry = build_composable_registry(include_builtin=False)
    return registry.get("p1.validation.oos_split").handler


def permutation_test(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Within-date permutation test for mean cross-sectional IC."""
    signal = _series(inputs.get("signal"), "signal")
    dataset = inputs.get("dataset", context.dataset)
    target_column = inputs.get("target_column", context.target_column)
    date_column = inputs.get("timestamp_column", context.timestamp_column)
    if target_column not in dataset or date_column not in dataset:
        raise ValueError("Target and timestamp columns must exist in the dataset")
    target = pd.to_numeric(dataset[target_column], errors="raise").astype(float)
    left, right = _valid_pairs(signal, target)
    frame = pd.DataFrame({"date": dataset.loc[left.index, date_column], "signal": left, "target": right})
    groups = [g.copy() for _, g in frame.groupby("date", sort=True) if len(g) >= int(inputs.get("min_observations", 3)) and g.signal.nunique() > 1 and g.target.nunique() > 1]
    if not groups:
        raise ValueError("No dates are suitable for permutation testing")
    observed_values = [g.signal.corr(g.target) for g in groups]
    observed = float(np.nanmean(observed_values))
    n = int(inputs.get("n_permutations", 500))
    if not 100 <= n <= 10000:
        raise ValueError("n_permutations must be between 100 and 10000")
    rng = np.random.default_rng(int(inputs.get("random_seed", 42)))
    null = np.empty(n, dtype=float)
    for i in range(n):
        vals = []
        for group in groups:
            shuffled = rng.permutation(group.signal.to_numpy())
            vals.append(pd.Series(shuffled).corr(group.target.reset_index(drop=True)))
        null[i] = np.nanmean(vals)
    p_value = (1 + int(np.sum(np.abs(null) >= abs(observed)))) / (n + 1)
    return {"observed_mean_ic": observed, "permutation_p_value": float(p_value),
            "permutations": n, "random_seed": int(inputs.get("random_seed", 42)),
            "null_mean": float(np.nanmean(null)), "null_std": float(np.nanstd(null, ddof=1))}


def _finite_or_none(value: Any) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None


def _finite_mean(values: pd.Series) -> float | None:
    mean = values.mean()
    return _finite_or_none(mean)


def register_builtin_operations(executor: Any) -> None:
    """Register the standard safe operation library on an executor/registry."""
    executor.register_operation("signal.evaluate", signal_evaluate)
    executor.register_operation("stats.cross_sectional_ic", cross_sectional_ic)
    executor.register_operation("stats.correlation", correlation)
    executor.register_operation("stats.subgroup_ic", subgroup_ic)
    executor.register_operation("validation.temporal_split", temporal_split)
    executor.register_operation("stats.permutation_test", permutation_test)
