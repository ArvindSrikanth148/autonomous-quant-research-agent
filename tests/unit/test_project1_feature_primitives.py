from __future__ import annotations

import pandas as pd
import pytest

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.plan_validator import PlanValidationError
from quant_agent.schemas.execution import ExperimentPlan, OperationStep


NEW_OPERATIONS = {
    "p1.alpha.future_returns",
    "p1.decay.forward_returns",
    "p1.features.returns",
    "p1.features.volatility",
    "p1.features.liquidity",
    "p1.features.volume",
}


def market_panel() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Date": "2025-01-01", "Symbol": "A", "Close_adjusted": 100.0, "Volume": 10.0, "Turnover": 1000.0},
            {"Date": "2025-01-02", "Symbol": "A", "Close_adjusted": 110.0, "Volume": 20.0, "Turnover": 2200.0},
            {"Date": "2025-01-03", "Symbol": "A", "Close_adjusted": 121.0, "Volume": 30.0, "Turnover": 3630.0},
            {"Date": "2025-01-01", "Symbol": "B", "Close_adjusted": 40.0, "Volume": 40.0, "Turnover": 1600.0},
            {"Date": "2025-01-02", "Symbol": "B", "Close_adjusted": 50.0, "Volume": 50.0, "Turnover": 2500.0},
            {"Date": "2025-01-03", "Symbol": "B", "Close_adjusted": 60.0, "Volume": 60.0, "Turnover": 3600.0},
        ]
    )


def test_tranche_a_operations_are_registered_once() -> None:
    names = build_composable_registry().names()
    assert len(names) == len(set(names))
    assert NEW_OPERATIONS.issubset(names)


@pytest.mark.parametrize(
    ("operation", "inputs", "expected_columns"),
    [
        (
            "p1.alpha.future_returns",
            {"panel": market_panel(), "horizon": 1},
            {"future_return_1d"},
        ),
        (
            "p1.decay.forward_returns",
            {"panel": market_panel(), "horizons": (1, 2)},
            {"forward_return_1d", "forward_return_2d"},
        ),
        (
            "p1.features.returns",
            {"panel": market_panel(), "periods": (1, 2)},
            {"return_1d", "log_return_1d", "return_2d"},
        ),
    ],
)
def test_return_operations_call_project1_and_return_panel_artifact(
    operation: str, inputs: dict, expected_columns: set[str]
) -> None:
    registry = build_composable_registry()
    result = registry.get(operation).handler(None, inputs)

    assert isinstance(result["data"], pd.DataFrame)
    assert expected_columns.issubset(result["data"].columns)
    assert set(result) == {
        "operation", "project1_function", "data", "row_count", "columns"
    }
    if operation == "p1.decay.forward_returns":
        a_two_day = result["data"].loc[
            (result["data"]["Symbol"] == "A")
            & (result["data"]["Date"] == pd.Timestamp("2025-01-01")),
            "forward_return_2d",
        ].item()
        b_two_day = result["data"].loc[
            (result["data"]["Symbol"] == "B")
            & (result["data"]["Date"] == pd.Timestamp("2025-01-01")),
            "forward_return_2d",
        ].item()
        assert a_two_day == pytest.approx(0.21)
        assert b_two_day == pytest.approx(0.5)


def test_feature_operations_produce_independently_checkable_values() -> None:
    registry = build_composable_registry()
    panel = market_panel()
    returns = registry.get("p1.features.returns").handler(
        None, {"panel": panel, "periods": (1,)}
    )["data"]

    a_second_day = returns.loc[
        (returns["Symbol"] == "A") & (returns["Date"] == pd.Timestamp("2025-01-02")),
        "return_1d",
    ].item()
    b_second_day = returns.loc[
        (returns["Symbol"] == "B") & (returns["Date"] == pd.Timestamp("2025-01-02")),
        "return_1d",
    ].item()
    assert a_second_day == pytest.approx(0.1)
    assert b_second_day == pytest.approx(0.25)

    future = registry.get("p1.alpha.future_returns").handler(
        None, {"panel": panel, "horizon": 1}
    )["data"]
    a_first_day = future.loc[
        (future["Symbol"] == "A") & (future["Date"] == pd.Timestamp("2025-01-01")),
        "future_return_1d",
    ].item()
    b_first_day = future.loc[
        (future["Symbol"] == "B") & (future["Date"] == pd.Timestamp("2025-01-01")),
        "future_return_1d",
    ].item()
    assert a_first_day == pytest.approx(0.1)
    assert b_first_day == pytest.approx(0.25)

    panel_with_returns = panel.assign(
        log_return_1d=panel.groupby("Symbol").cumcount() * 0.01
    )
    volatility = registry.get("p1.features.volatility").handler(
        None,
        {"panel": panel_with_returns, "windows": (2,), "annualize": False},
    )["data"]
    a_second_volatility = volatility.loc[
        (volatility["Symbol"] == "A")
        & (volatility["Date"] == pd.Timestamp("2025-01-02")),
        "rolling_volatility_2",
    ].item()
    assert a_second_volatility == pytest.approx((0.01**2 / 2) ** 0.5)

    liquidity = registry.get("p1.features.liquidity").handler(
        None,
        {"panel": panel_with_returns, "window": 2},
    )["data"]
    a_second_adv = liquidity.loc[
        (liquidity["Symbol"] == "A")
        & (liquidity["Date"] == pd.Timestamp("2025-01-02")),
        "average_dollar_volume",
    ].item()
    a_second_amihud = liquidity.loc[
        (liquidity["Symbol"] == "A")
        & (liquidity["Date"] == pd.Timestamp("2025-01-02")),
        "amihud_illiquidity",
    ].item()
    assert a_second_adv == pytest.approx((1000.0 + 2200.0) / 2)
    assert a_second_amihud == pytest.approx(0.01 / 2200.0)

    volume = registry.get("p1.features.volume").handler(
        None, {"panel": panel, "window": 2}
    )["data"]
    a_second_average = volume.loc[
        (volume["Symbol"] == "A")
        & (volume["Date"] == pd.Timestamp("2025-01-02")),
        "average_volume",
    ].item()
    a_second_ratio = volume.loc[
        (volume["Symbol"] == "A")
        & (volume["Date"] == pd.Timestamp("2025-01-02")),
        "volume_ratio",
    ].item()
    assert a_second_average == pytest.approx(15.0)
    assert a_second_ratio == pytest.approx(20 / 15)


def test_feature_operations_reject_invalid_contract_inputs() -> None:
    registry = build_composable_registry()
    with pytest.raises(ValueError, match="missing inputs"):
        registry.validate_inputs("p1.features.returns", {})

    with pytest.raises(ValueError, match="unsupported inputs"):
        registry.validate_inputs(
            "p1.features.returns",
            {"panel": market_panel(), "unexpected": True},
        )

    with pytest.raises(ValueError, match="horizon must be an integer"):
        registry.get("p1.alpha.future_returns").handler(
            None, {"panel": market_panel(), "horizon": 0}
        )

    with pytest.raises(ValueError, match="windows must be a non-empty sequence"):
        registry.get("p1.features.volatility").handler(
            None,
            {
                "panel": market_panel().assign(log_return_1d=0.01),
                "windows": (),
            },
        )

    duplicate_panel = pd.concat([market_panel(), market_panel().iloc[[0]]])
    with pytest.raises(ValueError, match=r"at most one row per \(Date, Symbol\)"):
        registry.get("p1.features.returns").handler(
            None, {"panel": duplicate_panel}
        )

    with pytest.raises(TypeError, match="panel must be a pandas DataFrame"):
        registry.get("p1.features.returns").handler(None, {"panel": []})
    with pytest.raises(ValueError, match="panel must not be empty"):
        registry.get("p1.features.returns").handler(
            None, {"panel": market_panel().iloc[0:0]}
        )


@pytest.mark.parametrize(
    ("operation", "panel", "inputs", "message"),
    [
        ("p1.alpha.future_returns", market_panel().drop(columns="Close_adjusted"), {}, "Missing price column"),
        ("p1.decay.forward_returns", market_panel().drop(columns="Close_adjusted"), {}, "Missing required columns"),
        ("p1.features.returns", market_panel().drop(columns="Close_adjusted"), {}, "Missing required columns"),
        ("p1.features.volatility", market_panel(), {}, "Missing return column"),
        ("p1.features.liquidity", market_panel().assign(log_return_1d=0.01).drop(columns="Volume"), {}, "Missing required columns"),
        ("p1.features.volume", market_panel().drop(columns="Volume"), {}, "Missing required columns"),
    ],
)
def test_tranche_a_operations_reject_missing_required_columns(
    operation: str, panel: pd.DataFrame, inputs: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_composable_registry().get(operation).handler(
            None, {"panel": panel, **inputs}
        )


def test_tranche_a_operations_reject_invalid_horizon_and_window_values() -> None:
    registry = build_composable_registry()
    panel = market_panel()
    with pytest.raises(ValueError, match="horizon must be an integer"):
        registry.get("p1.alpha.future_returns").handler(
            None, {"panel": panel, "horizon": 1.5}
        )
    with pytest.raises(ValueError, match="horizon must be an integer"):
        registry.get("p1.decay.forward_returns").handler(
            None, {"panel": panel, "horizons": (1, 2.5)}
        )
    with pytest.raises(ValueError, match="period must be an integer"):
        registry.get("p1.features.returns").handler(
            None, {"panel": panel, "periods": (1, 2.5)}
        )
    with pytest.raises(ValueError, match="window must be an integer"):
        registry.get("p1.features.liquidity").handler(
            None, {"panel": panel.assign(log_return_1d=0.01), "window": 1.5}
        )
    with pytest.raises(ValueError, match="volume_threshold must be a finite positive number"):
        registry.get("p1.features.volume").handler(
            None, {"panel": panel, "volume_threshold": float("nan")}
        )


def test_executor_preflight_rejects_unsupported_tranche_a_inputs() -> None:
    panel = market_panel()
    plan = ExperimentPlan(
        name="Reject unsupported feature argument",
        research_question="Does preflight reject fields outside the operation contract?",
        dataset_id="feature_contract_panel",
        steps=[
            OperationStep(
                step_id="returns",
                operation="p1.features.returns",
                inputs={"panel": panel, "arbitrary_argument": True},
            )
        ],
    )
    context = ExecutionContext(
        dataset=panel,
        dataset_id="feature_contract_panel",
        feature_columns=["Close_adjusted"],
        target_column="Close_adjusted",
        timestamp_column="Date",
        entity_column="Symbol",
    )

    with pytest.raises(PlanValidationError, match="unsupported inputs"):
        build_default_executor().execute_plan(plan, context)


def test_return_operations_propagate_missing_price_observations() -> None:
    registry = build_composable_registry()
    panel = market_panel()
    panel.loc[1, "Close_adjusted"] = float("nan")

    future = registry.get("p1.alpha.future_returns").handler(
        None, {"panel": panel}
    )["data"]
    assert future.loc[
        (future["Symbol"] == "A")
        & (future["Date"] == pd.Timestamp("2025-01-01")),
        "future_return_1d",
    ].isna().all()

    with pytest.raises(ValueError, match="contains missing values"):
        registry.get("p1.features.returns").handler(None, {"panel": panel})
