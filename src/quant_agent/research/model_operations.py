"""Small deterministic model operations for chronological research plans."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


def _numeric_matrix(frame: Any, features: list[str], target: str | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise TypeError("model input must be a non-empty pandas DataFrame")
    if not features or len(features) != len(set(features)):
        raise ValueError("feature_columns must be non-empty and unique")
    required = set(features) | ({target} if target else set())
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"model input is missing columns: {sorted(missing)}")
    x = frame[features].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("model features must be finite and contain no missing values")
    y = None
    if target:
        y = pd.to_numeric(frame[target], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("model target must be finite and contain no missing values")
    return x, y


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, Any]:
    means = x.mean(axis=0)
    scales = x.std(axis=0, ddof=0)
    scales[scales == 0] = 1.0
    z = (x - means) / scales
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return {
        "model_type": "ridge_linear",
        "means": means.tolist(),
        "scales": scales.tolist(),
        "intercept": float(coefficients[0]),
        "coefficients": coefficients[1:].tolist(),
        "alpha": float(alpha),
    }


def _predict(model: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    if model.get("model_type") != "ridge_linear":
        raise ValueError("model_type must be 'ridge_linear'")
    means = np.asarray(model.get("means"), dtype=float)
    scales = np.asarray(model.get("scales"), dtype=float)
    coefficients = np.asarray(model.get("coefficients"), dtype=float)
    if x.shape[1] != len(means) or len(scales) != len(means) or len(coefficients) != len(means):
        raise ValueError("model coefficients do not match feature_columns")
    if not np.isfinite(means).all() or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("model scaling parameters are invalid")
    return float(model.get("intercept")) + ((x - means) / scales) @ coefficients


def fit_ridge_with_validation(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Choose alpha by validation MSE, then refit the frozen choice on development data.

    The only supported estimator is standardized linear Ridge with an unpenalized
    intercept. Validation observations choose alpha; the returned final model is
    refit on the concatenated train+validation development sample. Final OOS rows
    are never accepted by this operation.
    """
    train = inputs.get("train_df")
    validation = inputs.get("validation_df")
    features = inputs.get("feature_columns")
    target = inputs.get("target_column")
    date_column = inputs.get("date_column", "Date")
    if not isinstance(features, list) or not all(isinstance(c, str) for c in features):
        raise TypeError("feature_columns must be a list of column names")
    if not isinstance(target, str) or not isinstance(date_column, str):
        raise TypeError("target_column and date_column must be strings")
    if target in features or date_column in features:
        raise ValueError("feature_columns cannot include the target or date column")
    for label, frame in (("train_df", train), ("validation_df", validation)):
        if not isinstance(frame, pd.DataFrame) or date_column not in frame:
            raise ValueError(f"{label} must contain datetime column {date_column!r}")
        if not pd.api.types.is_datetime64_any_dtype(frame[date_column]):
            raise TypeError(f"{label}.{date_column} must be datetime-like")
        if frame[date_column].isna().any():
            raise ValueError(f"{label}.{date_column} cannot contain missing values")
    if train.empty or validation.empty or train[date_column].max() >= validation[date_column].min():
        raise ValueError("train_df must be non-empty and strictly earlier than validation_df")

    alphas = inputs.get("alphas", [0.01, 0.1, 1.0, 10.0])
    if not isinstance(alphas, list) or not alphas:
        raise ValueError("alphas must be a non-empty list of positive numbers")
    numeric_alphas = [float(a) for a in alphas]
    if any(not np.isfinite(a) or a <= 0 for a in numeric_alphas):
        raise ValueError("alphas must contain finite positive numbers")
    if len(set(numeric_alphas)) != len(numeric_alphas):
        raise ValueError("alphas must not contain duplicates")

    x_train, y_train = _numeric_matrix(train, features, target)
    x_valid, y_valid = _numeric_matrix(validation, features, target)
    assert y_train is not None and y_valid is not None
    scores: list[tuple[float, float]] = []
    for alpha in sorted(numeric_alphas):
        candidate = _fit_ridge(x_train, y_train, alpha)
        candidate["feature_columns"] = features
        predictions = _predict(candidate, x_valid)
        scores.append((float(np.mean((y_valid - predictions) ** 2)), alpha))
    validation_mse, selected_alpha = min(scores)

    development = pd.concat([train, validation], ignore_index=True)
    x_development, y_development = _numeric_matrix(development, features, target)
    assert y_development is not None
    model = _fit_ridge(x_development, y_development, selected_alpha)
    model["feature_columns"] = list(features)
    model["date_column"] = date_column
    model["validation_end"] = validation[date_column].max().isoformat()
    return {
        "model": model,
        "selected_alpha": selected_alpha,
        "validation_mse": validation_mse,
        "validation_rows": int(len(validation)),
        "development_rows": int(len(development)),
    }


def predict_ridge(context: Any, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Apply a fitted, frozen Ridge model to one supplied partition."""
    frame = inputs.get("panel")
    model = inputs.get("model")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise TypeError("panel must be a non-empty pandas DataFrame")
    if not isinstance(model, Mapping) or model.get("model_type") != "ridge_linear":
        raise ValueError("model must be a fitted ridge_linear mapping")
    features = model.get("feature_columns")
    if not isinstance(features, list) or not features:
        raise ValueError("model feature_columns are invalid")
    date_column = inputs.get("date_column", model.get("date_column", "Date"))
    if not isinstance(date_column, str) or date_column not in frame:
        raise ValueError(f"prediction panel must contain date column {date_column!r}")
    if not pd.api.types.is_datetime64_any_dtype(frame[date_column]) or frame[date_column].isna().any():
        raise TypeError(f"prediction panel {date_column!r} must contain non-missing datetime values")
    validation_end = model.get("validation_end")
    if validation_end is not None and frame[date_column].min() <= pd.Timestamp(validation_end):
        raise ValueError("prediction panel must be strictly later than the model-selection validation period")
    x, _ = _numeric_matrix(frame, features)
    output_column = inputs.get("output_column", "prediction")
    if not isinstance(output_column, str) or not output_column:
        raise ValueError("output_column must be a non-empty string")
    result = frame.copy()
    result[output_column] = _predict(model, x)
    return {"data": result, "row_count": len(result), "columns": list(result.columns)}
