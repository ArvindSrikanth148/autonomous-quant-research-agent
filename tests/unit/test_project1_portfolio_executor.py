from __future__ import annotations

import pandas as pd
import pytest

from quant_agent.adapters.project1_operations import build_composable_registry


NEW_OPERATIONS = {
    "p1.portfolio.returns",
    "p1.portfolio.exposure_statistics",
}


def weighted_positions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02"]
            ),
            "Symbol": ["A", "B", "A", "B"],
            "weight": [0.6, -0.4, 0.5, -0.5],
            "forward_return_1d": [0.1, 0.2, -0.1, 0.3],
        }
    )


def test_portfolio_operations_are_registered_once() -> None:
    names = build_composable_registry().names()
    assert len(names) == len(set(names))
    assert NEW_OPERATIONS.issubset(names)


def test_portfolio_return_and_exposure_values_match_independent_reference() -> None:
    registry = build_composable_registry()
    positions = weighted_positions()

    returns = registry.get("p1.portfolio.returns").handler(
        None, {"weights": positions}
    )
    exposure = registry.get("p1.portfolio.exposure_statistics").handler(
        None, {"weights": positions}
    )

    assert returns["data"]["portfolio_return"].tolist() == pytest.approx(
        [-0.02, -0.20]
    )
    assert returns["portfolio_returns"].tolist() == pytest.approx([-0.02, -0.20])
    assert returns["portfolio_returns"].index.equals(
        pd.DatetimeIndex(["2025-01-01", "2025-01-02"], name="Date")
    )
    assert returns["portfolio_returns"].name == "portfolio_return"
    assert exposure["data"]["net_exposure"].tolist() == pytest.approx([0.2, 0.0])
    assert exposure["data"]["gross_exposure"].tolist() == pytest.approx([1.0, 1.0])
    assert exposure["data"]["long_exposure"].tolist() == pytest.approx([0.6, 0.5])
    assert exposure["data"]["short_exposure"].tolist() == pytest.approx([0.4, 0.5])
    assert set(returns) == {
        "operation", "project1_function", "data", "row_count", "columns",
        "portfolio_returns",
    }
    assert set(exposure) == {
        "operation", "project1_function", "data", "row_count", "columns"
    }


def test_portfolio_returns_follow_source_missing_pair_behavior() -> None:
    positions = weighted_positions()
    positions.loc[1, "forward_return_1d"] = float("nan")
    result = build_composable_registry().get("p1.portfolio.returns").handler(
        None, {"weights": positions}
    )
    # Project 1 drops the incomplete position; the remaining A position contributes .06.
    assert result["portfolio_returns"].iloc[0] == pytest.approx(0.06)


def test_portfolio_operations_reject_invalid_inputs() -> None:
    registry = build_composable_registry()
    with pytest.raises(ValueError, match="missing inputs"):
        registry.validate_inputs("p1.portfolio.returns", {})
    with pytest.raises(ValueError, match="unsupported inputs"):
        registry.validate_inputs(
            "p1.portfolio.exposure_statistics",
            {"weights": weighted_positions(), "extra": True},
        )
    with pytest.raises(TypeError, match="weights must be a pandas DataFrame"):
        registry.get("p1.portfolio.returns").handler(None, {"weights": []})
    with pytest.raises(ValueError, match="missing columns"):
        registry.get("p1.portfolio.returns").handler(
            None, {"weights": weighted_positions().drop(columns="weight")}
        )
    with pytest.raises(ValueError, match="must be finite"):
        registry.get("p1.portfolio.exposure_statistics").handler(
            None,
            {"weights": weighted_positions().assign(weight=[0.6, -0.4, float("inf"), -0.5])},
        )
    with pytest.raises(TypeError, match="weight must contain numeric values"):
        registry.get("p1.portfolio.exposure_statistics").handler(
            None, {"weights": weighted_positions().assign(weight=["0.6", "-0.4", "0.5", "-0.5"])},
        )
    with pytest.raises(TypeError, match="forward_return_1d must contain numeric values"):
        registry.get("p1.portfolio.returns").handler(
            None,
            {"weights": weighted_positions().assign(forward_return_1d=["0.1", "0.2", "-0.1", "0.3"])},
        )

