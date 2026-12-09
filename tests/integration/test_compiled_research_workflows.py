from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.experiment_executor import ExecutionContext, build_default_executor
from quant_agent.research.intent_compiler import (
    CompilationStatus, CompilerContext, compile_research_intent,
)
from quant_agent.schemas.research_intent import ResearchPlanIntent


def _panel() -> pd.DataFrame:
    rows = []
    for date_index, date in enumerate(pd.date_range("2024-01-01", periods=30)):
        for security_index in range(6):
            signal = float(security_index - 2.5) + 0.05 * (date_index % 3)
            rows.append({
                "Date": date,
                "Symbol": f"S{security_index}",
                "signal": signal,
                "reversal": signal,
                "momentum": float((security_index * 5 + date_index) % 7),
                "forward_return_1d": 0.004 * signal + 0.001 * (security_index % 2),
                "target": 0.004 * signal + 0.001 * (security_index % 2),
                "Close": 100.0 + 0.3 * date_index + security_index,
            })
    return pd.DataFrame(rows)


def _context(panel: pd.DataFrame | None = None) -> CompilerContext:
    frame = panel if panel is not None else _panel()
    execution = ExecutionContext(
        dataset=frame, dataset_id="stage5-synthetic-v1",
        feature_columns=["signal", "reversal", "momentum"],
        target_column="target", timestamp_column="Date", entity_column="Symbol",
    )
    return CompilerContext.from_execution_context(
        execution, plan_created_at=datetime(2026, 1, 1, tzinfo=UTC)
    )


def _compile_and_execute(payload: dict) -> tuple[object, object, object]:
    context = _context()
    registry = build_composable_registry()
    intent = ResearchPlanIntent.model_validate(payload)
    result = compile_research_intent(intent, registry, context)
    assert result.status is CompilationStatus.COMPILABLE, [
        item.model_dump() for item in [*result.missing_prerequisites, *result.ambiguities, *result.errors]
    ]
    assert result.plan is not None
    executor = build_default_executor()
    run = executor.execute_plan(result.plan, ExecutionContext(
        dataset=context.dataset, dataset_id=context.dataset_id,
        feature_columns=list(context.feature_columns), target_column=context.target_column,
        timestamp_column=context.timestamp_column, entity_column=context.entity_column,
    ))
    assert run.status == "succeeded"
    return result, run, context


def test_workflow_a_signal_strength_and_permutation_execute_actual_handlers() -> None:
    result, run, _ = _compile_and_execute({
        "research_question": "Does the reversal signal associate with returns and survive within-date permutation?",
        "operations": [
            {"alias": "signal", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "reversal"}},
             "feature_choices": ["reversal"]},
            {"alias": "ic", "operation_id": "stats.cross_sectional_ic",
             "sources": {"signal": {"mode": "selected", "source_kind": "operation_output",
                                      "operation_alias": "signal", "output_key": "signal"}}},
            {"alias": "permutation", "operation_id": "stats.permutation_test",
             "parameters": {"n_permutations": 100, "random_seed": 7},
             "sources": {"signal": {"mode": "selected", "source_kind": "operation_output",
                                      "operation_alias": "signal", "output_key": "signal"}}},
        ],
        "requested_outputs": [
            {"description": "mean cross-sectional IC", "operation_alias": "ic", "output_key": "mean_ic"},
            {"description": "permutation result", "operation_alias": "permutation", "output_key": "permutation_p_value"},
        ],
    })
    ic = run.outputs[result.alias_to_step["ic"]]
    permutation = run.outputs[result.alias_to_step["permutation"]]
    assert np.isfinite(ic["mean_ic"])
    assert 0 <= permutation["permutation_p_value"] <= 1
    assert permutation["permutations"] == 100
    assert result.dependencies[result.alias_to_step["ic"]] == [result.alias_to_step["signal"]]
    assert result.dependencies[result.alias_to_step["permutation"]] == [result.alias_to_step["signal"]]


def test_workflow_b_signal_strength_and_subperiod_stability_execute_project1() -> None:
    result, run, _ = _compile_and_execute({
        "research_question": "Compare overall reversal strength with performance stability across two chronological subperiods.",
        "operations": [
            {"alias": "ic", "operation_id": "p1.alpha.cross_sectional_ic",
             "parameters": {"signal_column": "signal", "return_column": "forward_return_1d"},
             "sources": {"panel": {"mode": "selected", "source_kind": "dataset"}}},
            {"alias": "stability", "operation_id": "p1.falsification.subperiod_stability",
             "parameters": {
                 "signal_column": "signal", "return_column": "forward_return_1d",
                 "subperiods": {"early": ["2024-01-01", "2024-01-15"],
                                "late": ["2024-01-16", "2024-01-30"]},
                 "n_quantiles": 2, "periods_per_year": 252,
             },
             "sources": {"panel": {"mode": "selected", "source_kind": "dataset"}}},
        ],
        "relationships": [{"operation_aliases": ["ic", "stability"], "relationship": "jointly_interpreted"}],
        "requested_outputs": [
            {"description": "daily IC table", "operation_alias": "ic", "output_key": "data"},
            {"description": "subperiod stability metrics", "operation_alias": "stability", "output_key": "data"},
        ],
    })
    assert len(run.outputs[result.alias_to_step["ic"]]["data"]) == 30
    stability = run.outputs[result.alias_to_step["stability"]]["data"]
    assert set(stability["subperiod"]) == {"early", "late"}
    assert {"ic", "stability"} == set(result.alias_to_step)
    assert not result.dependencies[result.alias_to_step["stability"]]


def test_workflow_c_portfolio_turnover_costs_and_net_returns_use_stable_series_ports() -> None:
    result, run, _ = _compile_and_execute({
        "research_question": "Construct a long-short portfolio and measure its turnover costs and net returns.",
        "operations": [
            {"alias": "portfolio", "operation_id": "p1.portfolio.build_equal_weight_long_short",
             "parameters": {"signal_column": "signal", "return_column": "forward_return_1d",
                            "n_quantiles": 2, "gross_exposure": 1.0},
             "sources": {"panel": {"mode": "selected", "source_kind": "dataset"}}},
            {"alias": "turnover", "operation_id": "p1.portfolio.calculate_turnover",
             "sources": {"weights": {"mode": "selected", "source_kind": "operation_output",
                                       "operation_alias": "portfolio", "output_key": "result_1"}}},
            {"alias": "gross", "operation_id": "p1.portfolio.returns",
             "sources": {"weights": {"mode": "selected", "source_kind": "operation_output",
                                       "operation_alias": "portfolio", "output_key": "result_1"}}},
            {"alias": "costs", "operation_id": "p1.costs.transaction_costs",
             "parameters": {"cost_rate": 0.001},
             "sources": {"turnover": {"mode": "selected", "source_kind": "operation_output",
                                        "operation_alias": "turnover", "output_key": "turnover"}}},
            {"alias": "net", "operation_id": "p1.costs.net_returns",
             "parameters": {"cost_rate": 0.001},
             "sources": {
                 "gross_returns": {"mode": "selected", "source_kind": "operation_output",
                                   "operation_alias": "gross", "output_key": "portfolio_returns"},
                 "turnover": {"mode": "selected", "source_kind": "operation_output",
                              "operation_alias": "turnover", "output_key": "turnover"},
             }},
        ],
        "relationships": [{"operation_aliases": ["portfolio", "turnover", "costs", "net"],
                            "relationship": "jointly_interpreted"}],
        "requested_outputs": [
            {"description": "transaction cost series", "operation_alias": "costs", "output_key": "series"},
            {"description": "net portfolio return series", "operation_alias": "net", "output_key": "series"},
        ],
    })
    costs = run.outputs[result.alias_to_step["costs"]]["series"]
    net = run.outputs[result.alias_to_step["net"]]["series"]
    assert isinstance(costs, pd.Series) and isinstance(net, pd.Series)
    assert costs.index.equals(net.index)
    assert len(net) == 30
    assert result.dependencies[result.alias_to_step["turnover"]] == [result.alias_to_step["portfolio"]]
    assert any("date-index identity" in " ".join(value.get("matched_constraints", []))
               for value in run.runtime_compatibility.values())


def test_workflow_e_explicitly_selected_alternative_signals_remain_independent() -> None:
    result, run, _ = _compile_and_execute({
        "research_question": "Compare reversal and momentum as distinct predictive signals.",
        "operations": [
            {"alias": "reversal", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "reversal"}},
             "feature_choices": ["reversal"]},
            {"alias": "momentum", "operation_id": "signal.evaluate",
             "parameters": {"expression": {"kind": "feature", "feature": "momentum"}},
             "feature_choices": ["momentum"]},
            {"alias": "reversal_ic", "operation_id": "stats.cross_sectional_ic",
             "sources": {"signal": {"mode": "selected", "source_kind": "operation_output",
                                      "operation_alias": "reversal", "output_key": "signal"}}},
            {"alias": "momentum_ic", "operation_id": "stats.cross_sectional_ic",
             "sources": {"signal": {"mode": "selected", "source_kind": "operation_output",
                                      "operation_alias": "momentum", "output_key": "signal"}}},
        ],
        "alternatives": [{"alternative_id": "signal_methods", "description": "Compare two selected signals",
                          "operation_aliases": ["reversal", "momentum"], "selection": "compare_selected"}],
        "relationships": [{"operation_aliases": ["reversal_ic", "momentum_ic"], "relationship": "compares"}],
        "requested_outputs": [
            {"description": "reversal mean IC", "operation_alias": "reversal_ic", "output_key": "mean_ic"},
            {"description": "momentum mean IC", "operation_alias": "momentum_ic", "output_key": "mean_ic"},
        ],
    })
    assert np.isfinite(run.outputs[result.alias_to_step["reversal_ic"]]["mean_ic"])
    assert np.isfinite(run.outputs[result.alias_to_step["momentum_ic"]]["mean_ic"])
    assert result.dependencies[result.alias_to_step["reversal_ic"]] == [result.alias_to_step["reversal"]]
    assert result.dependencies[result.alias_to_step["momentum_ic"]] == [result.alias_to_step["momentum"]]
