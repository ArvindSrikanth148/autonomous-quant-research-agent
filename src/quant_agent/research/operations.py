"""Safe built-in operations for tabular quantitative research plans."""
from __future__ import annotations

from collections.abc import Mapping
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
    target_column = inputs.get("target_column", context.target_column)
    date_column = inputs.get("timestamp_column", context.timestamp_column)
    if target_column not in context.dataset.columns:
        raise ValueError(f"Target column is missing: {target_column!r}")
    if date_column not in context.dataset.columns:
        raise ValueError(f"Timestamp column is missing: {date_column!r}")
    target = pd.to_numeric(context.dataset[target_column], errors="raise").astype(float)
    left, right = _valid_pairs(signal, target)
    dates = context.dataset.loc[left.index, date_column]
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
    target_column = inputs.get("target_column", context.target_column)
    group_column = inputs.get("group_column")
    date_column = inputs.get("timestamp_column", context.timestamp_column)
    for column in (target_column, group_column, date_column):
        if not isinstance(column, str) or column not in context.dataset:
            raise ValueError(f"Required subgroup column is missing: {column!r}")
    target = pd.to_numeric(context.dataset[target_column], errors="raise")
    frame = pd.DataFrame({
        "date": context.dataset[date_column],
        "group": context.dataset[group_column],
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


def temporal_split(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Split a panel chronologically at a specified date, never randomly."""
    column = inputs.get("timestamp_column", context.timestamp_column)
    if column not in context.dataset:
        raise ValueError(f"Timestamp column is missing: {column!r}")
    split = pd.Timestamp(inputs["split_date"])
    timestamps = pd.to_datetime(context.dataset[column], errors="raise")
    discovery_mask = timestamps < split
    validation_mask = timestamps >= split
    if not discovery_mask.any() or not validation_mask.any():
        raise ValueError("Temporal split must leave rows in both discovery and validation sets")
    return {
        "discovery": context.dataset.loc[discovery_mask].copy(),
        "validation": context.dataset.loc[validation_mask].copy(),
        "split_date": split,
        "discovery_rows": int(discovery_mask.sum()),
        "validation_rows": int(validation_mask.sum()),
    }


def permutation_test(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Within-date permutation test for mean cross-sectional IC."""
    signal = _series(inputs.get("signal"), "signal")
    target_column = inputs.get("target_column", context.target_column)
    date_column = inputs.get("timestamp_column", context.timestamp_column)
    if target_column not in context.dataset or date_column not in context.dataset:
        raise ValueError("Target and timestamp columns must exist in the dataset")
    target = pd.to_numeric(context.dataset[target_column], errors="raise").astype(float)
    left, right = _valid_pairs(signal, target)
    frame = pd.DataFrame({"date": context.dataset.loc[left.index, date_column], "signal": left, "target": right})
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
