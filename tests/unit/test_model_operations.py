"""Independent checks for the deliberately small Ridge fitting contract."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_agent.research.model_operations import fit_ridge_with_validation, predict_ridge


def test_ridge_validation_selects_alpha_against_closed_form_reference_and_refits_development():
    train = pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=6),
        "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "y": [0.2, 1.0, 1.7, 3.4, 3.6, 5.8],
    })
    validation = pd.DataFrame({
        "Date": pd.date_range("2025-01-07", periods=3),
        "x": [6.0, 7.0, 8.0],
        "y": [6.1, 7.4, 8.2],
    })
    alphas = [0.01, 0.1, 1.0, 10.0]

    x_train = train.x.to_numpy()
    y_train = train.y.to_numpy()
    mean = x_train.mean()
    scale = x_train.std(ddof=0)
    z_train = (x_train - mean) / scale
    scores = {}
    for alpha in alphas:
        slope = np.dot(z_train, y_train - y_train.mean()) / (np.dot(z_train, z_train) + alpha)
        intercept = y_train.mean()
        prediction = intercept + ((validation.x.to_numpy() - mean) / scale) * slope
        scores[alpha] = float(np.mean((validation.y.to_numpy() - prediction) ** 2))
    expected_alpha = min(scores, key=lambda alpha: (scores[alpha], alpha))

    result = fit_ridge_with_validation(None, {
        "train_df": train,
        "validation_df": validation,
        "feature_columns": ["x"],
        "target_column": "y",
        "date_column": "Date",
        "alphas": alphas,
    })
    model = result["model"]
    combined_x = pd.concat([train.x, validation.x]).to_numpy()
    combined_y = pd.concat([train.y, validation.y]).to_numpy()
    combined_z = (combined_x - combined_x.mean()) / combined_x.std(ddof=0)
    expected_final_slope = np.dot(
        combined_z, combined_y - combined_y.mean()
    ) / (np.dot(combined_z, combined_z) + expected_alpha)

    assert result["selected_alpha"] == expected_alpha
    assert result["validation_mse"] == pytest.approx(scores[expected_alpha])
    assert result["development_rows"] == len(train) + len(validation)
    assert model["feature_columns"] == ["x"]
    assert model["coefficients"][0] == pytest.approx(expected_final_slope)
    assert model["intercept"] == pytest.approx(combined_y.mean())


def test_ridge_rejects_overlapping_dates_invalid_candidates_and_nonfinite_values():
    train = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=3), "x": [1., 2., 3.], "y": [1., 2., 3.]})
    valid = pd.DataFrame({"Date": pd.date_range("2025-01-03", periods=2), "x": [4., 5.], "y": [4., 5.]})
    args = {"train_df": train, "validation_df": valid, "feature_columns": ["x"], "target_column": "y"}
    with pytest.raises(ValueError, match="strictly earlier"):
        fit_ridge_with_validation(None, args)
    valid["Date"] = pd.date_range("2025-01-04", periods=2)
    with pytest.raises(ValueError, match="finite positive"):
        fit_ridge_with_validation(None, {**args, "alphas": [0.0, 1.0]})
    train.loc[0, "x"] = np.inf
    with pytest.raises(ValueError, match="features must be finite"):
        fit_ridge_with_validation(None, {**args, "alphas": [1.0]})


def test_frozen_ridge_prediction_adds_declared_signal_without_refitting():
    model = {
        "model_type": "ridge_linear", "feature_columns": ["x"], "means": [2.0],
        "scales": [1.0], "intercept": 5.0, "coefficients": [3.0], "alpha": 1.0,
        "date_column": "Date", "validation_end": "2025-02-01T00:00:00",
    }
    frame = pd.DataFrame({"Date": pd.date_range("2025-02-02", periods=2), "x": [1.0, 3.0]})
    result = predict_ridge(None, {"model": model, "panel": frame, "output_column": "score"})
    assert result["data"]["score"].tolist() == pytest.approx([2.0, 8.0])
    assert "score" not in frame
    with pytest.raises(ValueError, match="strictly later than the model-selection validation period"):
        predict_ridge(None, {"model": model, "panel": frame.assign(Date=pd.Timestamp("2025-02-01"))})
    with pytest.raises(ValueError, match="fitted ridge_linear"):
        predict_ridge(None, {"model": {"model_type": "arbitrary"}, "panel": frame})
