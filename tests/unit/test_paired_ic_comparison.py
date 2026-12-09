from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_agent.research.operations import paired_ic_comparison


def test_paired_ic_uses_common_dates_and_hac_difference() -> None:
    left = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=6),
                         "ic": [0.1, 0.2, -0.1, 0.3, 0.0, 0.4]})
    right = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=6),
                          "ic": [0.0, 0.1, -0.2, 0.2, 0.1, 0.0]})
    result = paired_ic_comparison(None, {"left": left, "right": right, "max_lag": 1})
    paired = left.merge(right, on="date", suffixes=("_left", "_right"))
    difference = paired.ic_left.to_numpy() - paired.ic_right.to_numpy()
    centered = difference - difference.mean()
    variance = centered @ centered / len(centered)
    variance += (1 - 1 / 2) * 2 * (centered[1:] @ centered[:-1]) / len(centered)
    assert result["n_common_dates"] == 5
    assert result["mean_ic_difference"] == pytest.approx(float(difference.mean()))
    assert result["hac_standard_error"] == pytest.approx(np.sqrt(max(0, variance) / 5))
    assert result["inference_status"] == "estimable"
    assert result["confidence_interval_lower"] < result["confidence_interval_upper"]


def test_paired_ic_does_not_claim_inference_for_degenerate_or_short_samples() -> None:
    dates = pd.date_range("2024-01-01", periods=4)
    same_difference = pd.DataFrame({"date": dates, "ic": [0.2, 0.3, 0.4, 0.5]})
    shifted = pd.DataFrame({"date": dates, "ic": [0.1, 0.2, 0.3, 0.4]})
    result = paired_ic_comparison(None, {"left": same_difference, "right": shifted})
    assert result["inference_status"] == "degenerate_zero_variance"
    assert result["p_value_two_sided"] is None
    assert result["confidence_interval_lower"] is None

    with pytest.raises(ValueError, match="at least three common"):
        paired_ic_comparison(None, {
            "left": same_difference.iloc[:2], "right": shifted.iloc[2:],
        })
