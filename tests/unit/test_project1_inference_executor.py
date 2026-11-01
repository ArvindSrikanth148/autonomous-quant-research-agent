from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_agent.adapters.project1_operations import build_composable_registry


OPERATIONS = {
    "p1.conditional.state_difference_inference",
    "p1.conditional.interaction_inference",
    "p1.decay.ic_inference",
    "p1.decay.non_overlapping_ic_inference",
    "p1.conditional.date_state_ic",
    "p1.conditional.state_difference_from_daily_ic",
    "p1.decay.ic_observations",
}


def test_inference_operations_are_registered_once() -> None:
    registry = build_composable_registry()
    names = registry.names()
    assert len(names) == len(set(names))
    assert OPERATIONS.issubset(names)


def test_state_difference_handler_matches_paired_hac_reference() -> None:
    registry = build_composable_registry()
    dates = pd.date_range("2025-01-01", periods=4)
    ic_a = pd.Series([0.1, 0.2, 0.3, 0.5], index=dates)
    ic_b = pd.Series([0.0, 0.1, 0.1, 0.2], index=dates)
    result = registry.get("p1.conditional.state_difference_inference").handler(
        None, {"ic_a": ic_a, "ic_b": ic_b, "max_lag": 0}
    )
    differences = np.array([0.1, 0.1, 0.2, 0.3])
    expected_mean = differences.mean()
    expected_hac_se = differences.std(ddof=0) / np.sqrt(len(differences))
    assert result["mean_ic_difference"] == pytest.approx(expected_mean)
    assert result["hac_se"] == pytest.approx(expected_hac_se)
    assert result["n_common_dates"] == 4


def test_interaction_inference_matches_independent_mean_and_hac_reference() -> None:
    daily = pd.DataFrame({"interaction_coefficient": [0.1, 0.2, 0.3]})
    result = build_composable_registry().get(
        "p1.conditional.interaction_inference"
    ).handler(None, {"daily_results": daily, "max_lag": 0})
    expected_se = np.sqrt(1 / 450)
    assert result["mean_interaction"] == pytest.approx(0.2)
    assert result["hac_standard_error"] == pytest.approx(expected_se)
    assert result["n_dates"] == 3


def test_decay_inference_operations_match_independent_references() -> None:
    dates = pd.date_range("2025-01-01", periods=5)
    ic_data = pd.DataFrame(
        {"horizon": [2] * 5, "Date": dates, "IC": [1.0, 2.0, 3.0, 4.0, 5.0]}
    )
    registry = build_composable_registry()
    overlapping = registry.get("p1.decay.ic_inference").handler(
        None,
        {
            "ic_df": ic_data,
            "horizons": (2,),
            "bandwidth": 1,
            "min_observations": 3,
        },
    )["data"].iloc[0]
    non_overlapping = registry.get(
        "p1.decay.non_overlapping_ic_inference"
    ).handler(
        None,
        {
            "ic_df": ic_data,
            "horizons": (2,),
            "bandwidth": 1,
            "min_observations": 3,
        },
    )["data"].iloc[0]
    # Ordinary inference uses all five values (mean 3); non-overlap selects
    # Jan 1, Jan 3, Jan 5, also [1, 3, 5], whose HAC SE is sqrt(8/9).
    assert overlapping["mean_ic"] == pytest.approx(3.0)
    assert overlapping["observations"] == 5
    assert non_overlapping["mean_ic"] == pytest.approx(3.0)
    assert non_overlapping["observations"] == 3
    assert non_overlapping["hac_standard_error"] == pytest.approx(np.sqrt(8 / 9))


def test_inference_contracts_reject_unsupported_inputs_and_invalid_parameters() -> None:
    registry = build_composable_registry()
    with pytest.raises(ValueError, match="missing inputs"):
        registry.validate_inputs("p1.conditional.state_difference_inference", {"ic_a": pd.Series([1.])})
    with pytest.raises(ValueError, match="unsupported inputs"):
        registry.validate_inputs(
            "p1.decay.ic_inference", {"ic_df": pd.DataFrame(), "unknown": 1}
        )
    with pytest.raises(ValueError, match="max_lag"):
        registry.get("p1.conditional.interaction_inference").handler(
            None, {"daily_results": pd.DataFrame({"interaction_coefficient": [0.1, 0.2]}), "max_lag": -1}
        )
    with pytest.raises(ValueError, match="confidence_level"):
        registry.get("p1.decay.ic_inference").handler(
            None,
            {
                "ic_df": pd.DataFrame({"horizon": [1, 1, 1], "IC": [0.1, 0.2, 0.3]}),
                "horizons": (1,),
                "confidence_level": 1.0,
                "min_observations": 3,
            },
        )


def test_state_ic_producer_and_composable_difference_operation() -> None:
    rows = []
    for date_index, date in enumerate(pd.date_range("2025-04-01", periods=4)):
        for state, direction in ((1, 1), (0, -1)):
            for symbol_index in range(3):
                signal = float(symbol_index + 1)
                rows.append({
                    "Date": date,
                    "Symbol": f"state{state}_{symbol_index}",
                    "signal": signal,
                    "future": direction * signal + date_index * 0.03 * signal**2,
                    "state": state,
                })
    panel = pd.DataFrame(rows)
    registry = build_composable_registry()
    daily = registry.get("p1.conditional.date_state_ic").handler(
        None,
        {
            "panel": panel,
            "signal_column": "signal",
            "future_return_column": "future",
            "state_column": "state",
            "method": "pearson",
            "min_observations": 3,
        },
    )
    result = registry.get("p1.conditional.state_difference_from_daily_ic").handler(
        None,
        {
            "daily_state_ic": daily["data"],
            "state_a": 1,
            "state_b": 0,
            "date_column": "Date",
            "max_lag": 1,
        },
    )
    signal_values = np.array([1.0, 2.0, 3.0])
    expected_differences = []
    for date_index in range(4):
        quadratic = date_index * 0.03
        ic_on = np.corrcoef(
            signal_values, signal_values + quadratic * signal_values**2
        )[0, 1]
        ic_off = np.corrcoef(
            signal_values, -signal_values + quadratic * signal_values**2
        )[0, 1]
        expected_differences.append(ic_on - ic_off)
    assert set(daily["data"]["state"]) == {0, 1}
    assert result["n_common_dates"] == 4
    assert result["mean_ic_difference"] == pytest.approx(np.mean(expected_differences))


def test_daily_ic_observations_are_compatible_with_both_decay_inferencers() -> None:
    rows = []
    dates = pd.date_range("2025-05-01", periods=7)
    for day_index, date in enumerate(dates):
        for symbol_index in range(4):
            rows.append({
                "Date": date,
                "Symbol": f"S{symbol_index}",
                "signal": float(symbol_index),
                "Close_adjusted": 100.0 + 3.0 * symbol_index + day_index * (symbol_index + 1) ** 2,
            })
    panel = pd.DataFrame(rows)
    registry = build_composable_registry()
    observations = registry.get("p1.decay.ic_observations").handler(
        None,
        {
            "panel": panel,
            "signal_column": "signal",
            "horizons": (1, 2),
            "min_observations": 4,
        },
    )["data"]
    assert observations.columns.tolist() == ["Date", "horizon", "IC"]
    assert observations.groupby("horizon").size().to_dict() == {1: 6, 2: 5}
    assert observations["IC"].notna().all()
    inference = registry.get("p1.decay.ic_inference").handler(
        None,
        {
            "ic_df": observations,
            "horizons": (1, 2),
            "bandwidth": 1,
            "min_observations": 3,
        },
    )["data"]
    nonoverlap = registry.get(
        "p1.decay.non_overlapping_ic_inference"
    ).handler(
        None,
        {
            "ic_df": observations,
            "horizons": (1, 2),
            "bandwidth": 1,
            "min_observations": 3,
        },
    )["data"]
    assert inference["horizon"].tolist() == [1, 2]
    assert nonoverlap["horizon"].tolist() == [1, 2]
