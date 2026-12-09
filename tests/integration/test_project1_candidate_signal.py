
"""Tests for constrained candidate-signal expression evaluation."""

import numpy as np
import pandas as pd
import pytest

from quant_agent.adapters.project1_bridge import (
    ALLOWED_FEATURES,
    SIGNAL_OPERATION,
    _evaluate_expression,
    _json_safe_number,
    evaluate_signal_ic,
)


@pytest.fixture
def panel() -> pd.DataFrame:
    """Create a small panel with two dates and three symbols per date."""
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-01",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-02",
                    "2025-01-02",
                ]
            ),
            "Symbol": ["A", "B", "C", "A", "B", "C"],
            "return_5d": [0.03, -0.02, 0.01, 0.01, -0.04, 0.02],
            "Volume": [100.0, 300.0, 200.0, 400.0, 100.0, 200.0],
            "forward_return_1d": [0.01, -0.01, 0.02, 0.03, -0.02, 0.01],
        }
    )


def feature(name: str) -> dict:
    """Build a feature expression node."""
    return {"kind": "feature", "feature": name}


def test_feature_node_returns_requested_column(panel):
    result = _evaluate_expression(feature("return_5d"), panel)

    pd.testing.assert_series_equal(
        result,
        panel["return_5d"],
        check_names=False,
    )


def test_constant_node_broadcasts_to_all_rows(panel):
    result = _evaluate_expression(
        {"kind": "constant", "value": 2.5},
        panel,
    )

    assert len(result) == len(panel)
    assert (result == 2.5).all()


def test_binary_expression_combines_two_features(panel):
    expression = {
        "kind": "binary",
        "operator": "add",
        "children": [
            feature("return_5d"),
            feature("Volume"),
        ],
    }

    result = _evaluate_expression(expression, panel)

    expected = panel["return_5d"] + panel["Volume"]
    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_nested_reversal_volume_rank_expression(panel):
    expression = {
        "kind": "binary",
        "operator": "multiply",
        "children": [
            {
                "kind": "unary",
                "operator": "negate",
                "children": [feature("return_5d")],
            },
            {
                "kind": "unary",
                "operator": "rank",
                "children": [feature("Volume")],
            },
        ],
    }

    result = _evaluate_expression(expression, panel)

    expected_rank = panel.groupby("Date")["Volume"].rank(pct=True)
    expected = -panel["return_5d"] * expected_rank

    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_zscore_is_computed_within_each_date(panel):
    expression = {
        "kind": "unary",
        "operator": "zscore",
        "children": [feature("Volume")],
    }

    result = _evaluate_expression(expression, panel)

    for _, indices in panel.groupby("Date").groups.items():
        values = result.loc[indices]
        assert values.mean() == pytest.approx(0.0)
        assert values.std(ddof=0) == pytest.approx(1.0)


def test_rolling_mean_is_computed_per_symbol(panel):
    expression = {
        "kind": "rolling",
        "operator": "mean",
        "window": 2,
        "children": [feature("return_5d")],
    }

    result = _evaluate_expression(expression, panel)

    # Each symbol has two observations. The first is insufficient for
    # a full two-observation window; the second is its two-row mean.
    assert result.iloc[:3].isna().all()
    assert result.iloc[3] == pytest.approx((0.03 + 0.01) / 2)
    assert result.iloc[4] == pytest.approx((-0.02 - 0.04) / 2)
    assert result.iloc[5] == pytest.approx((0.01 + 0.02) / 2)


def test_unknown_or_target_feature_is_rejected(panel):
    assert "forward_return_1d" not in ALLOWED_FEATURES

    for name in ("forward_return_1d", "Date", "UnknownFeature"):
        with pytest.raises(ValueError, match="Feature is not allowlisted"):
            _evaluate_expression(feature(name), panel)


def test_division_by_zero_produces_missing_values(panel):
    expression = {
        "kind": "binary",
        "operator": "divide",
        "children": [
            feature("return_5d"),
            {"kind": "constant", "value": 0},
        ],
    }

    result = _evaluate_expression(expression, panel)

    assert result.isna().all()
    assert not np.isinf(result.to_numpy()).any()


def test_invalid_operator_is_rejected(panel):
    expression = {
        "kind": "unary",
        "operator": "execute_python",
        "children": [feature("return_5d")],
    }

    with pytest.raises(ValueError, match="Unsupported unary operator"):
        _evaluate_expression(expression, panel)


def test_expression_depth_is_bounded(panel):
    expression = feature("return_5d")

    for _ in range(22):
        expression = {
            "kind": "unary",
            "operator": "negate",
            "children": [expression],
        }

    with pytest.raises(ValueError, match="maximum depth"):
        _evaluate_expression(expression, panel)


def test_non_finite_numbers_are_json_safe():
    assert _json_safe_number(float("nan")) is None
    assert _json_safe_number(float("inf")) is None
    assert _json_safe_number(0.25) == pytest.approx(0.25)


def test_candidate_operation_rejects_wrong_operation():
    with pytest.raises(ValueError, match="Unsupported operation"):
        evaluate_signal_ic(
            project_root=None,
            request={
                "operation": "some_other_operation",
                "expression": feature("return_5d"),
            },
        )


def test_candidate_operation_requires_expression():
    with pytest.raises(ValueError, match="expression object"):
        evaluate_signal_ic(
            project_root=None,
            request={
                "operation": SIGNAL_OPERATION,
            },
        )
