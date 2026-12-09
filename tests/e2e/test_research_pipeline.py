
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_agent.research.experiment_executor import (
    ExecutionContext,
    build_default_executor,
)
from quant_agent.schemas.execution import ExperimentPlan, OperationStep


@pytest.mark.integration
def test_composable_project1_pipeline_runs_through_falsification() -> None:
    """Exercise Project 1 portfolio, costs, risk, and falsification operations."""
    dates = pd.date_range("2025-01-01", periods=12, freq="D")
    symbols = ["A", "B", "C", "D"]
    rows = []

    for day_index, date in enumerate(dates):
        for rank, symbol in enumerate(symbols, start=1):
            rows.append(
                {
                    "Date": date,
                    "Symbol": symbol,
                    "signal": float(rank),
                    "forward_return": (
                        (rank - 2.5) * 0.002
                        + ((day_index % 3) - 1) * 0.0002
                    ),
                }
            )

    panel = (
        pd.DataFrame(rows)
        .sort_values(["Date", "Symbol"])
        .reset_index(drop=True)
    )

    context = ExecutionContext(
        dataset=panel,
        dataset_id="step33_deterministic_panel",
        feature_columns=["signal"],
        target_column="forward_return",
        timestamp_column="Date",
        entity_column="Symbol",
    )

    plan = ExperimentPlan(
        name="Step 3.3 composable research pipeline",
        research_question=(
            "Does the deterministic signal survive transaction costs, "
            "risk evaluation, and subperiod falsification?"
        ),
        dataset_id="step33_deterministic_panel",
        steps=[
            OperationStep(
                step_id="portfolio",
                operation="p1.portfolio.build_equal_weight_long_short",
                inputs={
                    "panel": {"$context": "research_dataset"},
                    "signal_column": "signal",
                    "return_column": "forward_return",
                    "date_column": "Date",
                    "group_column": "Symbol",
                    "n_quantiles": 2,
                    "gross_exposure": 1.0,
                },
            ),
            OperationStep(
                step_id="turnover",
                operation="p1.portfolio.calculate_turnover",
                depends_on=["portfolio"],
                inputs={
                    "weights": {"$ref": "portfolio.result_1"},
                    "date_column": "Date",
                    "group_column": "Symbol",
                },
            ),
            OperationStep(
                step_id="costs",
                operation="p1.costs.transaction_costs",
                depends_on=["turnover"],
                inputs={
                    "turnover": {"$ref": "turnover.turnover"},
                    "cost_rate": 0.001,
                },
            ),
            OperationStep(
                step_id="net_returns",
                operation="p1.costs.net_returns",
                depends_on=["portfolio", "turnover"],
                inputs={
                    "gross_returns": {"$ref": "portfolio.portfolio_returns"},
                    "turnover": {"$ref": "turnover.turnover"},
                    "cost_rate": 0.001,
                },
            ),
            OperationStep(
                step_id="volatility",
                operation="p1.risk.portfolio_volatility",
                depends_on=["net_returns"],
                inputs={
                    "returns": {"$ref": "net_returns.series"},
                },
            ),
            OperationStep(
                step_id="max_drawdown",
                operation="p1.risk.max_drawdown",
                depends_on=["net_returns"],
                inputs={
                    "returns": {"$ref": "net_returns.series"},
                },
            ),
            OperationStep(
                step_id="falsification",
                operation="p1.falsification.subperiod_stability",
                inputs={
                    "panel": {"$context": "research_dataset"},
                    "signal_column": "signal",
                    "return_column": "forward_return",
                    "subperiods": {
                        "first_half": (
                            str(dates[0].date()),
                            str(dates[5].date()),
                        ),
                        "second_half": (
                            str(dates[6].date()),
                            str(dates[-1].date()),
                        ),
                    },
                    "date_column": "Date",
                    "group_column": "Symbol",
                    "n_quantiles": 2,
                    "gross_exposure": 1.0,
                },
            ),
        ],
        output_steps=[
            "net_returns",
            "volatility",
            "max_drawdown",
            "falsification",
        ],
    )

    executor = build_default_executor()
    result = executor.execute_plan(plan, context)
    print("\nFALSIFICATION STEP RESULT:")
    print(result.step_results["falsification"])

    print("\nFALSIFICATION FINAL OUTPUT:")
    print(result.outputs.get("falsification"))
    assert result.status == "succeeded"

    expected_steps = (
        "portfolio",
        "turnover",
        "costs",
        "net_returns",
        "volatility",
        "max_drawdown",
        "falsification",
    )

    for step_id in expected_steps:
        assert step_id in result.step_results, (
            f"Missing result for step {step_id!r}"
        )
        assert result.step_results[step_id]["ok"] is True, (
            f"Step {step_id!r} did not succeed: "
            f"{result.step_results[step_id]}"
        )

    assert "net_returns" in result.outputs
    assert "falsification" in result.outputs


@pytest.mark.integration
def test_tranche_a_feature_operations_compose_through_plan_references() -> None:
    """Pass a generated return panel into Project 1's forward-return operation."""
    panel = pd.DataFrame(
        [
            {"Date": "2025-01-01", "Symbol": "A", "Close_adjusted": 100.0},
            {"Date": "2025-01-02", "Symbol": "A", "Close_adjusted": 110.0},
            {"Date": "2025-01-03", "Symbol": "A", "Close_adjusted": 121.0},
            {"Date": "2025-01-01", "Symbol": "B", "Close_adjusted": 40.0},
            {"Date": "2025-01-02", "Symbol": "B", "Close_adjusted": 50.0},
            {"Date": "2025-01-03", "Symbol": "B", "Close_adjusted": 60.0},
        ]
    )
    context = ExecutionContext(
        dataset=panel,
        dataset_id="tranche_a_return_panel",
        feature_columns=["Close_adjusted"],
        target_column="Close_adjusted",
        timestamp_column="Date",
        entity_column="Symbol",
    )
    plan = ExperimentPlan(
        name="Composable return construction",
        research_question="Do return features and forward outcomes align per security?",
        dataset_id="tranche_a_return_panel",
        steps=[
            OperationStep(
                step_id="returns",
                operation="p1.features.returns",
                inputs={"panel": panel, "periods": (1,)},
            ),
            OperationStep(
                step_id="forward",
                operation="p1.alpha.future_returns",
                depends_on=["returns"],
                inputs={
                    "panel": {"$ref": "returns.data"},
                    "horizon": 1,
                },
            ),
        ],
        output_steps=["forward"],
    )

    result = build_default_executor().execute_plan(plan, context)
    output = result.outputs["forward"]["data"]
    a_first = output.loc[
        (output["Symbol"] == "A") & (output["Date"] == pd.Timestamp("2025-01-01")),
        "future_return_1d",
    ].item()
    b_first = output.loc[
        (output["Symbol"] == "B") & (output["Date"] == pd.Timestamp("2025-01-01")),
        "future_return_1d",
    ].item()

    assert result.status == "succeeded"
    assert a_first == pytest.approx(0.1)
    assert b_first == pytest.approx(0.25)


@pytest.mark.integration
def test_tranche_b_portfolio_returns_and_exposure_compose_through_plan() -> None:
    """Feed built weights through portfolio outcomes, exposure, and costs."""
    dates = pd.date_range("2025-02-01", periods=2, freq="D")
    panel = pd.DataFrame(
        [
            {"Date": dates[0], "Symbol": "A", "signal": 4.0, "forward_return_1d": 0.10},
            {"Date": dates[0], "Symbol": "B", "signal": 1.0, "forward_return_1d": 0.20},
            {"Date": dates[1], "Symbol": "A", "signal": 4.0, "forward_return_1d": -0.10},
            {"Date": dates[1], "Symbol": "B", "signal": 1.0, "forward_return_1d": 0.30},
        ]
    )
    context = ExecutionContext(
        dataset=panel,
        dataset_id="tranche_b_portfolio_panel",
        feature_columns=["signal"],
        target_column="forward_return_1d",
        timestamp_column="Date",
        entity_column="Symbol",
    )
    plan = ExperimentPlan(
        name="Composable portfolio return and exposure",
        research_question="Can portfolio outputs feed downstream cost analysis?",
        dataset_id="tranche_b_portfolio_panel",
        steps=[
            OperationStep(
                step_id="weights",
                operation="p1.portfolio.build_equal_weight_long_short",
                inputs={
                    "panel": {"$context": "research_dataset"},
                    "signal_column": "signal",
                    "return_column": "forward_return_1d",
                    "n_quantiles": 2,
                    "gross_exposure": 1.0,
                },
            ),
            OperationStep(
                step_id="returns",
                operation="p1.portfolio.returns",
                depends_on=["weights"],
                inputs={"weights": {"$ref": "weights.result_1"}},
            ),
            OperationStep(
                step_id="exposure",
                operation="p1.portfolio.exposure_statistics",
                depends_on=["weights"],
                inputs={"weights": {"$ref": "weights.result_1"}},
            ),
            OperationStep(
                step_id="net_returns",
                operation="p1.costs.net_returns",
                depends_on=["returns"],
                inputs={
                    "gross_returns": {"$ref": "returns.portfolio_returns"},
                    "turnover": pd.Series([0.0, 0.0], index=dates),
                    "cost_rate": 0.001,
                },
            ),
        ],
        output_steps=["returns", "exposure", "net_returns"],
    )

    result = build_default_executor().execute_plan(plan, context)
    assert result.status == "succeeded"
    assert result.outputs["returns"]["portfolio_returns"].tolist() == pytest.approx(
        [-0.05, -0.20]
    )
    assert result.outputs["exposure"]["data"]["gross_exposure"].tolist() == pytest.approx(
        [1.0, 1.0]
    )
    assert result.outputs["net_returns"]["series"].tolist() == pytest.approx(
        [-0.05, -0.20]
    )


@pytest.mark.integration
def test_tranche_c_interaction_inference_composes_through_plan_references() -> None:
    """Run daily interaction estimates into their HAC inference step."""
    dates = pd.date_range("2025-03-01", periods=6, freq="D")
    signal = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]
    state = [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0]
    daily_delta = [1.0, 2.0, 4.0, 3.0, 2.0, 1.0]
    rows = []
    for date_index, date in enumerate(dates):
        for row_index, (signal_value, state_value) in enumerate(zip(signal, state)):
            future = (
                2.0 + 3.0 * signal_value + 4.0 * state_value
                + daily_delta[date_index] * signal_value * state_value
                + row_index * 0.01
            )
            rows.append({
                "Date": date,
                "Symbol": f"S{row_index}",
                "signal": signal_value,
                "state": state_value,
                "future": future,
            })
    panel = pd.DataFrame(rows)
    context = ExecutionContext(
        dataset=panel,
        dataset_id="tranche_c_interaction_panel",
        feature_columns=["signal", "state"],
        target_column="future",
        timestamp_column="Date",
        entity_column="Symbol",
    )
    plan = ExperimentPlan(
        name="Conditional interaction inference",
        research_question="Does the interaction coefficient have a nonzero mean?",
        dataset_id="tranche_c_interaction_panel",
        steps=[
            OperationStep(
                step_id="daily_interaction",
                operation="p1.conditional.interaction",
                inputs={
                    "panel": panel,
                    "signal_column": "signal",
                    "state_column": "state",
                    "future_return_column": "future",
                    "date_column": "Date",
                    "min_observations": 8,
                },
            ),
            OperationStep(
                step_id="inference",
                operation="p1.conditional.interaction_inference",
                depends_on=["daily_interaction"],
                inputs={
                    "daily_results": {"$ref": "daily_interaction.data"},
                    "max_lag": 1,
                },
            ),
        ],
        output_steps=["inference"],
    )

    result = build_default_executor().execute_plan(plan, context)
    assert result.status == "succeeded"
    assert result.outputs["inference"]["n_dates"] == 6
    assert result.outputs["inference"]["mean_interaction"] == pytest.approx(
        np.mean(daily_delta)
    )


@pytest.mark.integration
def test_feature_future_return_ic_and_inference_workflow_composes() -> None:
    dates = pd.date_range("2025-06-01", periods=10, freq="D")
    rows = []
    for day_index, date in enumerate(dates):
        for symbol_index in range(5):
            signal = float(symbol_index - 2)
            price = 100.0 + 4.0 * symbol_index + day_index * (symbol_index + 1) ** 1.4
            rows.append({
                "Date": date,
                "Symbol": f"S{symbol_index}",
                "signal": signal,
                "Close_adjusted": price,
            })
    panel = pd.DataFrame(rows)
    context = ExecutionContext(
        dataset=panel,
        dataset_id="feature_future_ic_inference",
        feature_columns=["signal", "Close_adjusted"],
        target_column="Close_adjusted",
        timestamp_column="Date",
        entity_column="Symbol",
    )
    plan = ExperimentPlan(
        name="Feature to IC inference",
        research_question="Does the signal predict the next security-level return?",
        dataset_id="feature_future_ic_inference",
        steps=[
            OperationStep(
                step_id="features",
                operation="p1.features.returns",
                inputs={"panel": panel, "periods": (1,)},
            ),
            OperationStep(
                step_id="future",
                operation="p1.alpha.future_returns",
                depends_on=["features"],
                inputs={"panel": {"$ref": "features.data"}, "horizon": 1},
            ),
            OperationStep(
                step_id="ic",
                operation="p1.alpha.cross_sectional_ic",
                depends_on=["future"],
                inputs={
                    "panel": {"$ref": "future.data"},
                    "signal_column": "signal",
                    "return_column": "future_return_1d",
                    "date_column": "Date",
                    "min_observations": 4,
                },
            ),
            OperationStep(
                step_id="inference",
                operation="p1.alpha.ic_inference",
                depends_on=["ic"],
                inputs={
                    "daily_ic": {"$ref": "ic.IC"},
                    "bandwidth": 2,
                    "min_observations": 3,
                },
            ),
        ],
        output_steps=["inference"],
    )

    result = build_default_executor().execute_plan(plan, context)
    inference = result.outputs["inference"]
    assert result.status == "succeeded"
    assert inference["n_observations"] == 9
    assert inference["mean_ic"] > 0


@pytest.mark.integration
def test_state_ic_and_state_difference_inference_workflow_composes() -> None:
    dates = pd.date_range("2025-07-01", periods=5, freq="D")
    rows = []
    for day_index, date in enumerate(dates):
        for state, direction in ((0, -1), (1, 1)):
            for symbol_index in range(4):
                signal = float(symbol_index)
                rows.append({
                    "Date": date,
                    "Symbol": f"{state}_{symbol_index}",
                    "signal": signal,
                    "state": state,
                    "future": direction * signal + day_index * 0.02 * signal**2,
                })
    panel = pd.DataFrame(rows)
    context = ExecutionContext(
        dataset=panel,
        dataset_id="state_ic_difference_workflow",
        feature_columns=["signal", "state"],
        target_column="future",
        timestamp_column="Date",
        entity_column="Symbol",
    )
    plan = ExperimentPlan(
        name="State-conditioned IC inference",
        research_question="Does signal IC differ between the two states?",
        dataset_id="state_ic_difference_workflow",
        steps=[
            OperationStep(
                step_id="daily_state_ic",
                operation="p1.conditional.date_state_ic",
                inputs={
                    "panel": panel,
                    "signal_column": "signal",
                    "future_return_column": "future",
                    "state_column": "state",
                    "date_column": "Date",
                    "method": "pearson",
                    "min_observations": 4,
                },
            ),
            OperationStep(
                step_id="state_difference",
                operation="p1.conditional.state_difference_from_daily_ic",
                depends_on=["daily_state_ic"],
                inputs={
                    "daily_state_ic": {"$ref": "daily_state_ic.data"},
                    "state_a": 1,
                    "state_b": 0,
                    "date_column": "Date",
                    "max_lag": 1,
                },
            ),
        ],
        output_steps=["state_difference"],
    )

    result = build_default_executor().execute_plan(plan, context)
    assert result.status == "succeeded"
    assert result.outputs["state_difference"]["n_common_dates"] == 5
    assert result.outputs["state_difference"]["mean_ic_difference"] > 1.9


@pytest.mark.integration
def test_date_level_decay_ic_feeds_overlapping_and_nonoverlapping_inference() -> None:
    dates = pd.date_range("2025-08-01", periods=9, freq="D")
    rows = []
    for day_index, date in enumerate(dates):
        for symbol_index in range(5):
            rows.append({
                "Date": date,
                "Symbol": f"S{symbol_index}",
                "signal": float(symbol_index),
                "Close_adjusted": 80.0 + 5.0 * symbol_index + day_index * (symbol_index + 1) ** 1.3,
            })
    panel = pd.DataFrame(rows)
    context = ExecutionContext(
        dataset=panel,
        dataset_id="date_level_decay_inference",
        feature_columns=["signal", "Close_adjusted"],
        target_column="Close_adjusted",
        timestamp_column="Date",
        entity_column="Symbol",
    )
    plan = ExperimentPlan(
        name="Date-level signal decay inference",
        research_question="Does IC persist across forward-return horizons?",
        dataset_id="date_level_decay_inference",
        steps=[
            OperationStep(
                step_id="ic_observations",
                operation="p1.decay.ic_observations",
                inputs={
                    "panel": panel,
                    "signal_column": "signal",
                    "horizons": (1, 2),
                    "min_observations": 5,
                },
            ),
            OperationStep(
                step_id="overlapping",
                operation="p1.decay.ic_inference",
                depends_on=["ic_observations"],
                inputs={
                    "ic_df": {"$ref": "ic_observations.data"},
                    "horizons": (1, 2),
                    "bandwidth": 1,
                    "min_observations": 3,
                },
            ),
            OperationStep(
                step_id="nonoverlapping",
                operation="p1.decay.non_overlapping_ic_inference",
                depends_on=["ic_observations"],
                inputs={
                    "ic_df": {"$ref": "ic_observations.data"},
                    "horizons": (1, 2),
                    "bandwidth": 1,
                    "min_observations": 3,
                },
            ),
        ],
        output_steps=["overlapping", "nonoverlapping"],
    )

    result = build_default_executor().execute_plan(plan, context)
    assert result.status == "succeeded"
    assert result.outputs["overlapping"]["data"]["horizon"].tolist() == [1, 2]
    assert result.outputs["nonoverlapping"]["data"]["horizon"].tolist() == [1, 2]


@pytest.mark.integration
def test_chronological_splits_compose_into_train_validation_and_test_periods() -> None:
    dates = pd.date_range("2025-09-01", periods=9, freq="D")
    panel = pd.DataFrame({
        "Date": dates,
        "Symbol": ["A"] * len(dates),
        "signal": np.arange(len(dates), dtype=float),
        "target": np.arange(len(dates), dtype=float),
    })
    context = ExecutionContext(
        dataset=panel,
        dataset_id="chronological_three_way_split",
        feature_columns=["signal"],
        target_column="target",
        timestamp_column="Date",
        entity_column="Symbol",
    )
    plan = ExperimentPlan(
        name="Chronological train validation test split",
        research_question="Are training, validation, and test dates disjoint and ordered?",
        dataset_id="chronological_three_way_split",
        steps=[
            OperationStep(
                step_id="train_and_holdout",
                operation="p1.validation.oos_split",
                inputs={"panel": panel, "split_date": dates[5], "date_column": "Date"},
            ),
            OperationStep(
                step_id="validation_and_test",
                operation="p1.validation.oos_split",
                depends_on=["train_and_holdout"],
                inputs={
                    "panel": {"$ref": "train_and_holdout.result_2"},
                    "split_date": dates[7],
                    "date_column": "Date",
                },
            ),
        ],
        output_steps=["train_and_holdout", "validation_and_test"],
    )

    result = build_default_executor().execute_plan(plan, context)
    train = result.outputs["train_and_holdout"]["result_1"]
    validation = result.outputs["validation_and_test"]["result_1"]
    test = result.outputs["validation_and_test"]["result_2"]
    assert result.status == "succeeded"
    assert train["Date"].max() < validation["Date"].min()
    assert validation["Date"].max() < test["Date"].min()


@pytest.mark.integration
def test_chronological_validation_and_frozen_final_oos_evaluation_compose() -> None:
    """Validate a fixed signal on one period, then evaluate it on later OOS dates."""
    dates = pd.date_range("2025-10-01", periods=12, freq="D")
    rows = []
    for date_index, date in enumerate(dates):
        for rank, symbol in enumerate(("A", "B", "C", "D"), start=1):
            rows.append({
                "Date": date,
                "Symbol": symbol,
                # The signal is supplied as a frozen input; no fitting operation
                # exists in the supported operation library.
                "signal": float(rank),
                "forward": (rank - 2.5) * 0.01 + date_index * 0.0001,
            })
    panel = pd.DataFrame(rows)
    context = ExecutionContext(
        dataset=panel,
        dataset_id="validation_to_frozen_oos",
        feature_columns=["signal"],
        target_column="forward",
        timestamp_column="Date",
        entity_column="Symbol",
    )
    plan = ExperimentPlan(
        name="Chronological validation to final OOS",
        research_question="Does a fixed signal retain its behavior on a later untouched period?",
        dataset_id="validation_to_frozen_oos",
        steps=[
            OperationStep(
                step_id="development_and_test",
                operation="p1.validation.oos_split",
                inputs={"panel": panel, "split_date": dates[9], "date_column": "Date"},
            ),
            OperationStep(
                step_id="training_and_validation",
                operation="p1.validation.oos_split",
                depends_on=["development_and_test"],
                inputs={
                    "panel": {"$ref": "development_and_test.result_1"},
                    "split_date": dates[6],
                    "date_column": "Date",
                },
            ),
            OperationStep(
                step_id="validation_evaluation",
                operation="p1.validation.oos_evaluation",
                depends_on=["training_and_validation"],
                inputs={
                    "development_df": {"$ref": "training_and_validation.result_1"},
                    "oos_df": {"$ref": "training_and_validation.result_2"},
                    "signal_column": "signal",
                    "return_column": "forward",
                    "date_column": "Date",
                    "symbol_column": "Symbol",
                    "n_quantiles": 2,
                },
            ),
            OperationStep(
                step_id="final_oos_evaluation",
                operation="p1.validation.oos_evaluation",
                depends_on=["development_and_test"],
                inputs={
                    "development_df": {"$ref": "development_and_test.result_1"},
                    "oos_df": {"$ref": "development_and_test.result_2"},
                    "signal_column": "signal",
                    "return_column": "forward",
                    "date_column": "Date",
                    "symbol_column": "Symbol",
                    "n_quantiles": 2,
                },
            ),
        ],
        output_steps=["validation_evaluation", "final_oos_evaluation"],
    )

    result = build_default_executor().execute_plan(plan, context)
    validation_period = panel.loc[panel["Date"].between(dates[6], dates[8])]
    final_period = panel.loc[panel["Date"] >= dates[9]]
    validation_result = result.outputs["validation_evaluation"]
    final_result = result.outputs["final_oos_evaluation"]

    assert result.status == "succeeded"
    assert validation_result["observations"] == len(validation_period)
    assert validation_result["oos_start"] == dates[6]
    assert validation_result["oos_end"] == dates[8]
    assert final_result["observations"] == len(final_period)
    assert final_result["oos_start"] == dates[9]
    assert final_result["oos_end"] == dates[11]
    assert validation_period["Date"].max() < final_period["Date"].min()
    assert final_result["equal_weighted"]["portfolio_returns"]["portfolio_return"].tolist() == pytest.approx(
        [0.01, 0.01, 0.01]
    )


@pytest.mark.integration
def test_ridge_validation_selection_and_frozen_final_oos_plan() -> None:
    dates = pd.date_range("2025-11-01", periods=12, freq="D")
    rows = []
    for day, date in enumerate(dates):
        for rank, symbol in enumerate(("A", "B", "C", "D"), start=1):
            rows.append({
                "Date": date,
                "Symbol": symbol,
                "feature": float(rank),
                "target": rank * 0.01 + day * 0.001,
            })
    panel = pd.DataFrame(rows)
    context = ExecutionContext(
        dataset=panel,
        dataset_id="chronological_ridge_tuning",
        feature_columns=["feature"],
        target_column="target",
        timestamp_column="Date",
        entity_column="Symbol",
    )
    plan = ExperimentPlan(
        name="Chronological Ridge selection and frozen OOS",
        research_question="Does a validation-selected fixed Ridge signal retain an OOS rank spread?",
        dataset_id="chronological_ridge_tuning",
        required_capabilities=["model.fit_ridge", "model.predict_ridge", "p1.validation.oos_evaluation"],
        steps=[
            OperationStep(
                step_id="train_holdout",
                operation="p1.validation.oos_split",
                inputs={"panel": panel, "split_date": dates[8], "date_column": "Date"},
            ),
            OperationStep(
                step_id="validation_test",
                operation="p1.validation.oos_split",
                depends_on=["train_holdout"],
                inputs={
                    "panel": {"$ref": "train_holdout.result_2"},
                    "split_date": dates[10],
                    "date_column": "Date",
                },
            ),
            OperationStep(
                step_id="fit",
                operation="model.fit_ridge",
                depends_on=["train_holdout", "validation_test"],
                inputs={
                    "train_df": {"$ref": "train_holdout.result_1"},
                    "validation_df": {"$ref": "validation_test.result_1"},
                    "feature_columns": ["feature"],
                    "target_column": "target",
                    "date_column": "Date",
                    "alphas": [0.01, 0.1, 1.0],
                },
            ),
            OperationStep(
                step_id="predict_final_oos",
                operation="model.predict_ridge",
                depends_on=["fit", "validation_test"],
                inputs={
                    "model": {"$ref": "fit.model"},
                    "panel": {"$ref": "validation_test.result_2"},
                    "output_column": "frozen_prediction",
                },
            ),
            OperationStep(
                step_id="evaluate_final_oos",
                operation="p1.validation.oos_evaluation",
                depends_on=["train_holdout", "validation_test", "predict_final_oos"],
                inputs={
                    "development_df": {"$ref": "validation_test.result_1"},
                    "oos_df": {"$ref": "predict_final_oos.data"},
                    "signal_column": "frozen_prediction",
                    "return_column": "target",
                    "date_column": "Date",
                    "symbol_column": "Symbol",
                    "n_quantiles": 2,
                },
            ),
        ],
        output_steps=["fit", "predict_final_oos", "evaluate_final_oos"],
    )

    result = build_default_executor().execute_plan(plan, context)
    fit = result.outputs["fit"]
    predicted_oos = result.outputs["predict_final_oos"]["data"]
    evaluation = result.outputs["evaluate_final_oos"]
    assert result.status == "succeeded"
    assert fit["selected_alpha"] in {0.01, 0.1, 1.0}
    assert fit["development_rows"] == 40
    assert fit["validation_rows"] == 8
    assert predicted_oos["Date"].min() == dates[10]
    assert predicted_oos["Date"].max() == dates[11]
    assert predicted_oos["frozen_prediction"].corr(predicted_oos["feature"]) == pytest.approx(1.0)
    assert evaluation["observations"] == 8
    assert evaluation["equal_weighted"]["portfolio_returns"]["portfolio_return"].tolist() == pytest.approx(
        [0.01, 0.01]
    )
