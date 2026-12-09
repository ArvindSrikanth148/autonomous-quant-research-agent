
import numpy as np
import pandas as pd
import pytest

from quant_agent.research.signal_evaluator import evaluate_signal
from quant_agent.schemas.signal import SignalExpression


@pytest.fixture
def panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2025-01-01", "2025-01-01",
                    "2025-01-02", "2025-01-02",
                    "2025-01-03", "2025-01-03",
                ]
            ),
            "entity": ["A", "B", "A", "B", "A", "B"],
            "return_5d": [0.02, -0.01, -0.03, 0.01, 0.04, -0.02],
            "Volume": [100.0, 300.0, 200.0, 400.0, 500.0, 100.0],
            "target": [0.01, -0.01, 0.02, 0.00, -0.01, 0.03],
        }
    )


def expression(data: dict) -> SignalExpression:
    return SignalExpression.model_validate(data)


def feature(name: str) -> dict:
    return {"kind": "feature", "feature": name}


def unary(operator: str, child: dict) -> dict:
    return {
        "kind": "unary",
        "operator": operator,
        "children": [child],
    }


def binary(operator: str, left: dict, right: dict) -> dict:
    return {
        "kind": "binary",
        "operator": operator,
        "children": [left, right],
    }


def test_log_maps_nonpositive_values_to_missing(panel):
    panel = panel.copy()
    panel["ratio"] = [1.0, 2.0, 0.0, -1.0, 4.0, 0.5]
    result = evaluate_signal(
        expression(unary("log", feature("ratio"))),
        panel,
        feature_columns=["ratio"],
    )
    assert result.iloc[0] == pytest.approx(0.0)
    assert result.iloc[1] == pytest.approx(np.log(2.0))
    assert result.iloc[2:].isna().tolist() == [True, True, False, False]


def test_feature_node_returns_feature_values(panel):
    result = evaluate_signal(
        expression(feature("return_5d")),
        panel,
        feature_columns=["return_5d", "Volume"],
    )

    np.testing.assert_allclose(
        result.to_numpy(),
        panel["return_5d"].to_numpy(),
    )
    assert result.name == "candidate_signal"


def test_constant_node_broadcasts_to_all_rows(panel):
    result = evaluate_signal(
        expression({"kind": "constant", "value": 2.5}),
        panel,
        feature_columns=["return_5d", "Volume"],
    )

    assert (result == 2.5).all()


def test_negate_and_binary_operations(panel):
    expr = binary(
        "multiply",
        unary("negate", feature("return_5d")),
        feature("Volume"),
    )

    result = evaluate_signal(
        expression(expr),
        panel,
        feature_columns=["return_5d", "Volume"],
    )

    expected = -panel["return_5d"] * panel["Volume"]
    np.testing.assert_allclose(result, expected)


def test_rank_is_calculated_within_each_timestamp(panel):
    result = evaluate_signal(
        expression(unary("rank", feature("Volume"))),
        panel,
        feature_columns=["return_5d", "Volume"],
    )

    # Each date has two observations, so the lower volume ranks 0.5
    # and the higher volume ranks 1.0.
    np.testing.assert_allclose(
        result.to_numpy(),
        [0.5, 1.0, 0.5, 1.0, 1.0, 0.5],
    )


def test_zscore_is_calculated_within_each_timestamp(panel):
    result = evaluate_signal(
        expression(unary("zscore", feature("Volume"))),
        panel,
        feature_columns=["return_5d", "Volume"],
    )

    np.testing.assert_allclose(
        result.to_numpy(),
        [-1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
    )


def test_division_by_zero_returns_missing_value(panel):
    expr = binary(
        "divide",
        feature("return_5d"),
        {"kind": "constant", "value": 0},
    )

    result = evaluate_signal(
        expression(expr),
        panel,
        feature_columns=["return_5d", "Volume"],
    )

    assert result.isna().all()


def test_rolling_mean_is_calculated_per_entity(panel):
    expr = {
        "kind": "rolling",
        "operator": "mean",
        "window": 2,
        "children": [feature("return_5d")],
    }

    result = evaluate_signal(
        expression(expr),
        panel,
        feature_columns=["return_5d", "Volume"],
    )

    # Entity A: first result is missing; then mean(0.02, -0.03) = -0.005.
    # Entity B: first result is missing; then mean(-0.01, 0.01) = 0.
    np.testing.assert_allclose(
        result.iloc[[0, 1, 2, 3]].to_numpy(),
        [np.nan, np.nan, -0.005, 0.0],
        equal_nan=True,
    )


def test_target_column_cannot_be_used_as_a_feature(panel):
    with pytest.raises(ValueError, match="Feature is not allowlisted"):
        evaluate_signal(
            expression(feature("target")),
            panel,
            feature_columns=["return_5d", "Volume"],
        )


def test_timestamp_cannot_be_declared_as_a_feature(panel):
    with pytest.raises(ValueError, match="cannot be signal features"):
        evaluate_signal(
            expression(feature("timestamp")),
            panel,
            feature_columns=["timestamp", "return_5d"],
        )


def test_missing_declared_feature_is_rejected(panel):
    with pytest.raises(ValueError, match="Declared feature columns are missing"):
        evaluate_signal(
            expression(feature("return_5d")),
            panel,
            feature_columns=["return_5d", "nonexistent"],
        )


def test_rolling_requires_entity_column(panel):
    expr = {
        "kind": "rolling",
        "operator": "mean",
        "window": 2,
        "children": [feature("return_5d")],
    }

    with pytest.raises(ValueError, match="require an entity column"):
        evaluate_signal(
            expression(expr),
            panel,
            feature_columns=["return_5d", "Volume"],
            entity_column=None,
        )


def test_input_index_is_preserved(panel):
    panel.index = [10, 20, 30, 40, 50, 60]

    result = evaluate_signal(
        expression(feature("return_5d")),
        panel,
        feature_columns=["return_5d", "Volume"],
    )

    assert result.index.tolist() == panel.index.tolist()
