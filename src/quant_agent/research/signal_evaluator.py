
"""Evaluate constrained signal expressions on normalized research data.

This module evaluates SignalExpression trees produced by the LLM.
It never executes arbitrary Python code.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant_agent.schemas.signal import SignalExpression


def _operator_value(value: Any) -> str:
    """Return a plain string for an operator or enum value."""
    return str(getattr(value, "value", value))


def _validate_inputs(
    df: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: str,
    entity_column: str | None,
) -> None:
    """Validate the data and the columns available to signal expressions."""
    if df.empty:
        raise ValueError("Research dataset must not be empty.")

    if not df.columns.is_unique:
        raise ValueError("Dataset must not contain duplicate column names.")

    if not feature_columns:
        raise ValueError("feature_columns must not be empty.")

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("feature_columns must not contain duplicates.")

    if timestamp_column not in df.columns:
        raise ValueError(
            f"Timestamp column is missing: {timestamp_column!r}"
        )

    if df[timestamp_column].isna().any():
        raise ValueError("Timestamp column contains missing values.")

    if entity_column is not None:
        if entity_column not in df.columns:
            raise ValueError(
                f"Entity column is missing: {entity_column!r}"
            )
        if df[entity_column].isna().any():
            raise ValueError("Entity column contains missing values.")

    reserved = {timestamp_column}
    if entity_column is not None:
        reserved.add(entity_column)

    overlap = reserved.intersection(feature_columns)
    if overlap:
        raise ValueError(
            "Timestamp and entity columns cannot be signal features: "
            f"{sorted(overlap)}"
        )

    missing = set(feature_columns).difference(df.columns)
    if missing:
        raise ValueError(
            f"Declared feature columns are missing: {sorted(missing)}"
        )

    for column in feature_columns:
        if not pd.api.types.is_numeric_dtype(df[column].dtype):
            raise ValueError(f"Signal feature must be numeric: {column!r}")

        if pd.api.types.is_bool_dtype(df[column].dtype):
            raise ValueError(f"Boolean features are unsupported: {column!r}")


def evaluate_signal(
    expression: SignalExpression,
    df: pd.DataFrame,
    *,
    feature_columns: list[str],
    timestamp_column: str = "timestamp",
    entity_column: str | None = "entity",
) -> pd.Series:
    """Evaluate a validated expression and return one value per input row.

    The result retains the input DataFrame's index. Only explicitly declared
    feature columns can be referenced by feature nodes.
    """
    if not isinstance(expression, SignalExpression):
        raise TypeError("expression must be a SignalExpression instance.")

    _validate_inputs(
        df,
        feature_columns,
        timestamp_column,
        entity_column,
    )

    allowed_features = set(feature_columns)

    def evaluate_node(node: SignalExpression) -> pd.Series:
        kind = _operator_value(node.kind)

        if kind == "feature":
            feature = node.feature
            if feature not in allowed_features:
                raise ValueError(
                    f"Feature is not allowlisted: {feature!r}"
                )
            return df[feature].astype(float)

        if kind == "constant":
            return pd.Series(
                float(node.value),
                index=df.index,
                dtype=float,
            )

        children = node.children
        operator = (
            _operator_value(node.operator)
            if node.operator is not None
            else None
        )

        if kind == "unary":
            values = evaluate_node(children[0])

            if operator == "negate":
                return -values

            if operator == "absolute":
                return values.abs()

            if operator == "log":
                # Non-positive values are undefined for the real logarithm. Keep
                # row alignment and represent those observations as missing.
                return np.log(values.where(values > 0))

            if operator == "rank":
                return values.groupby(
                    df[timestamp_column], sort=False
                ).rank(method="average", pct=True)

            if operator == "zscore":
                groups = values.groupby(
                    df[timestamp_column], sort=False
                )
                means = groups.transform("mean")
                stds = groups.transform(
                    lambda group: group.std(ddof=0)
                )
                return (values - means) / stds.mask(stds == 0)

            raise ValueError(f"Unsupported unary operator: {operator!r}")

        if kind == "binary":
            left = evaluate_node(children[0])
            right = evaluate_node(children[1])

            if operator == "add":
                return left + right

            if operator == "subtract":
                return left - right

            if operator == "multiply":
                return left * right

            if operator == "divide":
                return left / right.mask(right == 0)

            raise ValueError(f"Unsupported binary operator: {operator!r}")

        if kind == "rolling":
            if entity_column is None:
                raise ValueError(
                    "Rolling expressions require an entity column."
                )

            values = evaluate_node(children[0])
            window = node.window

            def calculate(group: pd.Series) -> pd.Series:
                rolling = group.rolling(
                    window=window,
                    min_periods=window,
                )

                if operator == "mean":
                    return rolling.mean()
                if operator == "std":
                    return rolling.std()
                if operator == "sum":
                    return rolling.sum()
                if operator == "min":
                    return rolling.min()
                if operator == "max":
                    return rolling.max()

                raise ValueError(
                    f"Unsupported rolling operator: {operator!r}"
                )

            # The dataset adapter is responsible for chronological sorting.
            return values.groupby(
                df[entity_column], sort=False
            ).transform(calculate)

        raise ValueError(f"Unsupported expression kind: {kind!r}")

    result = evaluate_node(expression)

    if not isinstance(result, pd.Series) or len(result) != len(df):
        raise RuntimeError(
            "Signal evaluation must return exactly one value per row."
        )

    result = result.astype(float)
    result.name = "candidate_signal"

    # Keep infinities from propagating into downstream statistical metrics.
    return result.replace([np.inf, -np.inf], np.nan)
