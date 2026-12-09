from __future__ import annotations

from typing import Any

import pytest

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.operation_contracts import (
    CompatibilityStatus,
    DataFrameSchemaContract,
    LineageContract,
    PortContract,
    RuntimeConnectionEvidence,
    RuntimePortEvidence,
    TemporalContract,
    evaluate_compatibility,
)
from quant_agent.research.operation_registry import OperationDefinition


def _noop(context: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    return {}


def _runtime(**producer: Any) -> RuntimeConnectionEvidence:
    return RuntimeConnectionEvidence(
        producer=RuntimePortEvidence(**producer),
        consumer=RuntimePortEvidence(
            dataset_id=producer.get("dataset_id"),
            entity_universe_id=producer.get("entity_universe_id"),
            row_alignment_id=producer.get("row_alignment_id"),
            date_index_id=producer.get("date_index_id"),
        ),
    )


def test_signal_to_permutation_requires_signal_semantics_and_runtime_alignment() -> None:
    registry = build_composable_registry()
    no_runtime = registry.evaluate_connection(
        "signal.evaluate", "signal", "stats.permutation_test", "signal"
    )
    assert no_runtime.status is CompatibilityStatus.POTENTIAL
    assert "dataset lineage" in no_runtime.missing_evidence
    assert "row-alignment identity" in no_runtime.missing_evidence

    valid = registry.evaluate_connection(
        "signal.evaluate", "signal", "stats.permutation_test", "signal",
        RuntimeConnectionEvidence(
            producer=RuntimePortEvidence(
                dataset_id="prices-v1", row_alignment_id="panel-rows-v1",
                date_index_id="dates-v1", observation_timing="decision_date",
                source_scope="execution_context_dataset",
            ),
            consumer=RuntimePortEvidence(
                dataset_id="prices-v1", row_alignment_id="panel-rows-v1",
                date_index_id="dates-v1",
                source_scope="execution_context_dataset",
            ),
        ),
    )
    assert valid.status is CompatibilityStatus.CONFIRMED

    registry.register(OperationDefinition(
        "custom.portfolio_returns", _noop, output_keys=frozenset({"returns"}),
        output_types={"returns": "series"},
        output_roles={"returns": "portfolio_returns"},
    ))
    unrelated = registry.evaluate_connection(
        "custom.portfolio_returns", "returns", "stats.permutation_test", "signal"
    )
    assert unrelated.status is CompatibilityStatus.INCOMPATIBLE
    assert any("semantic role" in item for item in unrelated.incompatibilities)


def test_project1_ic_table_is_not_mistaken_for_daily_ic_series() -> None:
    registry = build_composable_registry()
    result = registry.evaluate_connection(
        "p1.alpha.cross_sectional_ic", "data", "p1.alpha.ic_inference", "daily_ic"
    )
    table = registry.inspect_contracts("p1.alpha.cross_sectional_ic")["outputs"]["data"]

    assert result.status is CompatibilityStatus.INCOMPATIBLE
    assert "IC" in table.dataframe_schema.produced_columns
    assert table.dataframe_schema.column_roles["IC"] == "daily_ic"
    assert any("structural type" in item for item in result.incompatibilities)
    # The schema identifies a possible future extraction target, but no registered
    # operation currently turns this table column into the required Series port.


def test_portfolio_weights_to_turnover_needs_dataset_and_index_evidence() -> None:
    registry = build_composable_registry()
    missing_runtime = registry.evaluate_connection(
        "p1.portfolio.build_equal_weight_long_short", "result_1",
        "p1.portfolio.calculate_turnover", "weights",
    )
    assert missing_runtime.status is CompatibilityStatus.POTENTIAL
    assert "dataset lineage" in missing_runtime.missing_evidence
    assert "entity-universe lineage" in missing_runtime.missing_evidence

    matching_runtime = RuntimeConnectionEvidence(
        producer=RuntimePortEvidence(
            dataset_id="market-v2", entity_universe_id="universe-17",
            date_index_id="portfolio-dates", schema_roles={
                "date": "Date", "entity": "Symbol", "portfolio_weight": "weight",
            },
        ),
        consumer=RuntimePortEvidence(
            dataset_id="market-v2", entity_universe_id="universe-17",
            date_index_id="portfolio-dates",
        ),
    )
    assert registry.evaluate_connection(
        "p1.portfolio.build_equal_weight_long_short", "result_1",
        "p1.portfolio.calculate_turnover", "weights", matching_runtime,
    ).status is CompatibilityStatus.CONFIRMED

    wrong_dataset = RuntimeConnectionEvidence(
        producer=matching_runtime.producer,
        consumer=RuntimePortEvidence(
            dataset_id="other-market", entity_universe_id="universe-17",
            date_index_id="portfolio-dates",
        ),
    )
    assert registry.evaluate_connection(
        "p1.portfolio.build_equal_weight_long_short", "result_1",
        "p1.portfolio.calculate_turnover", "weights", wrong_dataset,
    ).status is CompatibilityStatus.INCOMPATIBLE

    unrelated = registry.evaluate_connection(
        "p1.alpha.cross_sectional_ic", "data",
        "p1.portfolio.calculate_turnover", "weights",
    )
    assert unrelated.status is CompatibilityStatus.INCOMPATIBLE


def _split_evidence(
    *,
    role: str = "train",
    dataset: str = "dataset-A",
    split: str | None = "split-1",
    start: str = "2024-01-01",
    end: str = "2024-01-31",
    peer_role: str = "validation",
    peer_dataset: str = "dataset-A",
    peer_split: str | None = "split-1",
    peer_start: str = "2024-02-01",
    peer_end: str = "2024-02-29",
) -> RuntimeConnectionEvidence:
    return RuntimeConnectionEvidence(
        producer=RuntimePortEvidence(
            dataset_id=dataset, split_id=split, partition_role=role,
            start_date=start, end_date=end, schema_roles={"date": "Date"},
        ),
        consumer=RuntimePortEvidence(dataset_id=dataset),
        related_inputs={"validation_df": RuntimePortEvidence(
            dataset_id=peer_dataset, split_id=peer_split, partition_role=peer_role,
            start_date=peer_start, end_date=peer_end, schema_roles={"date": "Date"},
        ), "train_df": RuntimePortEvidence(
            dataset_id=peer_dataset, split_id=peer_split, partition_role="train",
            start_date=start, end_date=end,
        )},
    )


def test_temporal_split_to_ridge_checks_role_lineage_and_boundaries() -> None:
    registry = build_composable_registry()
    correct = registry.evaluate_connection(
        "validation.temporal_split", "discovery", "model.fit_ridge", "train_df",
        _split_evidence(),
    )
    assert correct.status is CompatibilityStatus.CONFIRMED
    assert "shared chronological split ancestry" in correct.matched_constraints
    assert "strict chronological partition ordering" in correct.matched_constraints

    swapped = registry.evaluate_connection(
        "validation.temporal_split", "validation", "model.fit_ridge", "train_df",
        _split_evidence(role="validation"),
    )
    assert swapped.status is CompatibilityStatus.INCOMPATIBLE
    assert any("partition role" in item for item in swapped.incompatibilities)

    different_dataset = registry.evaluate_connection(
        "validation.temporal_split", "discovery", "model.fit_ridge", "train_df",
        _split_evidence(peer_dataset="dataset-B"),
    )
    assert different_dataset.status is CompatibilityStatus.INCOMPATIBLE

    different_split = registry.evaluate_connection(
        "validation.temporal_split", "discovery", "model.fit_ridge", "train_df",
        _split_evidence(peer_split="split-2"),
    )
    assert different_split.status is CompatibilityStatus.INCOMPATIBLE
    assert any("split ancestry" in item for item in different_split.incompatibilities)

    no_provenance = registry.evaluate_connection(
        "validation.temporal_split", "discovery", "model.fit_ridge", "train_df",
        _split_evidence(split=None, peer_split=None),
    )
    assert no_provenance.status is CompatibilityStatus.POTENTIAL
    assert "chronological split provenance" in no_provenance.missing_evidence

    invalid_boundary = registry.evaluate_connection(
        "validation.temporal_split", "discovery", "model.fit_ridge", "train_df",
        _split_evidence(end="2024-02-01", peer_start="2024-02-01"),
    )
    assert invalid_boundary.status is CompatibilityStatus.INCOMPATIBLE
    assert any("strictly before" in item for item in invalid_boundary.incompatibilities)


def test_p1_temporal_adapter_declares_the_same_partition_semantics() -> None:
    registry = build_composable_registry()
    result = registry.evaluate_connection(
        "p1.validation.oos_split", "result_1", "model.fit_ridge", "train_df",
        _split_evidence(),
    )
    assert result.status is CompatibilityStatus.CONFIRMED


def test_generic_evaluator_handles_type_role_schema_lineage_and_temporal_constraints() -> None:
    producer = PortContract("series", "daily_ic")
    consumer = PortContract("series", "daily_ic")
    assert evaluate_compatibility(producer, consumer).status is CompatibilityStatus.CONFIRMED
    assert evaluate_compatibility(
        PortContract("series", "portfolio_returns"), consumer
    ).status is CompatibilityStatus.INCOMPATIBLE
    assert evaluate_compatibility(
        PortContract("dataframe", "daily_ic"), consumer
    ).status is CompatibilityStatus.INCOMPATIBLE
    assert evaluate_compatibility(
        PortContract("series"), consumer
    ).status is CompatibilityStatus.POTENTIAL
    assert evaluate_compatibility(
        PortContract(
            "series", "daily_ic",
            temporal=TemporalContract(observation_timing="future_target"),
        ),
        PortContract(
            "series", "daily_ic",
            temporal=TemporalContract(accepted_observation_timings=("decision_date",)),
        ),
    ).status is CompatibilityStatus.INCOMPATIBLE
    assert evaluate_compatibility(
        PortContract("series", "daily_ic"),
        PortContract(
            "series", "daily_ic",
            temporal=TemporalContract(accepted_observation_timings=("decision_date",)),
        ),
    ).status is CompatibilityStatus.POTENTIAL
    assert evaluate_compatibility(
        PortContract("mapping", "fitted_model", temporal=TemporalContract(frozen_model=False)),
        PortContract(
            "mapping", "fitted_model",
            temporal=TemporalContract(requires_frozen_model=True),
        ),
    ).status is CompatibilityStatus.INCOMPATIBLE

    dynamic_output = PortContract(
        "dataframe", "panel",
        DataFrameSchemaContract(dynamic_columns=True),
    )
    schema_input = PortContract(
        "dataframe", "panel",
        DataFrameSchemaContract(required_columns=("Date", "Symbol", "weight")),
    )
    assert evaluate_compatibility(
        dynamic_output, schema_input
    ).status is CompatibilityStatus.POTENTIAL

    static_missing = PortContract(
        "dataframe", "panel", DataFrameSchemaContract(produced_columns=("Date", "Symbol")),
    )
    assert evaluate_compatibility(
        static_missing, schema_input
    ).status is CompatibilityStatus.INCOMPATIBLE

    lineage_input = PortContract(
        "series", "daily_ic", lineage=LineageContract(same_date_index=True),
    )
    assert evaluate_compatibility(producer, lineage_input).status is CompatibilityStatus.POTENTIAL
    assert evaluate_compatibility(
        producer, lineage_input,
        RuntimeConnectionEvidence(
            producer=RuntimePortEvidence(date_index_id="dates-A"),
            consumer=RuntimePortEvidence(date_index_id="dates-B"),
        ),
    ).status is CompatibilityStatus.INCOMPATIBLE


def test_custom_operations_connect_generically_and_unknown_contracts_stay_potential() -> None:
    registry = build_composable_registry()
    assert len(registry.names()) == 68
    assert "signal.evaluate" in registry.names()
    assert "p1.alpha.cross_sectional_ic" in registry.names()
    registry.register(OperationDefinition(
        "custom.signal_source", _noop, output_keys=frozenset({"value"}),
        output_types={"value": "series"},
        output_roles={"value": "predictive_signal"},
        output_contracts={"value": PortContract(
            "series", "predictive_signal",
            lineage=LineageContract(
                same_dataset=True, same_row_alignment=True, same_date_index=True
            ),
            temporal=TemporalContract(observation_timing="decision_date"),
        )},
    ))
    matching = RuntimeConnectionEvidence(
        producer=RuntimePortEvidence(
            dataset_id="D", row_alignment_id="R", date_index_id="T",
            observation_timing="decision_date",
            source_scope="execution_context_dataset",
        ),
        consumer=RuntimePortEvidence(dataset_id="D", row_alignment_id="R", date_index_id="T"),
    )
    assert registry.evaluate_connection(
        "custom.signal_source", "value", "stats.permutation_test", "signal", matching,
    ).status is CompatibilityStatus.CONFIRMED

    registry.register(OperationDefinition(
        "custom.permutation_consumer", _noop, required_inputs=frozenset({"signal"}),
        input_types={"signal": "series"}, input_roles={"signal": "predictive_signal"},
        input_contracts={"signal": PortContract("series", "predictive_signal")},
    ))
    assert registry.evaluate_connection(
        "signal.evaluate", "signal", "custom.permutation_consumer", "signal", matching,
    ).status is CompatibilityStatus.CONFIRMED

    registry.register(OperationDefinition(
        "custom.incomplete_consumer", _noop, required_inputs=frozenset({"value"}),
        input_types={"value": "series"},
    ))
    incomplete = registry.evaluate_connection(
        "signal.evaluate", "signal", "custom.incomplete_consumer", "value", matching,
    )
    assert incomplete.status is CompatibilityStatus.POTENTIAL
    assert any("semantic role" in item for item in incomplete.missing_evidence)
    incomplete_contract = registry.inspect_contracts(
        "custom.incomplete_consumer"
    )["inputs"]["value"]
    assert incomplete_contract.structural_type == "series"
    assert incomplete_contract.semantic_role is None

    registry.register(OperationDefinition(
        "custom.unrelated_source", _noop, output_keys=frozenset({"value"}),
        output_types={"value": "dataframe"}, output_roles={"value": "daily_ic_table"},
    ))
    assert registry.evaluate_connection(
        "custom.unrelated_source", "value", "stats.permutation_test", "signal",
    ).status is CompatibilityStatus.INCOMPATIBLE

    with pytest.raises(ValueError, match="not allowlisted"):
        registry.evaluate_connection(
            "custom.not_registered", "value", "stats.permutation_test", "signal"
        )


def test_untrusted_runtime_identifiers_cannot_confirm_trusted_provenance() -> None:
    result = evaluate_compatibility(
        PortContract("series", "predictive_signal"),
        PortContract("series", "predictive_signal", lineage=LineageContract(
            same_dataset=True, source_scope="execution_context_dataset",
        )),
        _runtime(dataset_id="invented", source_scope="execution_context_dataset"),
        require_trusted=True,
    )
    assert result.status is CompatibilityStatus.POTENTIAL
    assert "dataset lineage" in result.missing_evidence

    wrong_scope = evaluate_compatibility(
        PortContract("series", "predictive_signal"),
        PortContract("series", "predictive_signal", lineage=LineageContract(
            source_scope="execution_context_dataset",
        )),
        RuntimeConnectionEvidence(
            producer=RuntimePortEvidence(source_scope="caller_claimed_scope"),
        ),
    )
    assert wrong_scope.status is CompatibilityStatus.INCOMPATIBLE
    assert any("source scope" in issue for issue in wrong_scope.incompatibilities)


def test_contract_nested_mappings_are_immutable() -> None:
    contract = DataFrameSchemaContract(column_roles={"weight": "portfolio_weight"})
    with pytest.raises(TypeError):
        contract.column_roles["weight"] = "price"


def test_runtime_dataframe_types_and_malformed_dates_are_conservative() -> None:
    dynamic = PortContract(
        "dataframe", "panel",
        DataFrameSchemaContract(required_column_types={"Date": "datetime64[ns]", "weight": "float64"},
                                dynamic_columns=True),
    )
    consumer = PortContract(
        "dataframe", "panel",
        DataFrameSchemaContract(required_column_types={"Date": "datetime64[ns]"},
                                dynamic_columns=True),
    )
    result = evaluate_compatibility(dynamic, consumer, RuntimeConnectionEvidence(
        producer=RuntimePortEvidence(
            columns=("Date", "weight"), column_types={"Date": "object", "weight": "float64"},
        ),
    ))
    assert result.status is CompatibilityStatus.INCOMPATIBLE
    assert any("does not match" in issue for issue in result.incompatibilities)

    malformed = evaluate_compatibility(
        PortContract("dataframe", "train"),
        PortContract("dataframe", "train", lineage=LineageContract(
            requires_split_provenance=True, chronologically_before="validation_df",
        )),
        RuntimeConnectionEvidence(
            producer=RuntimePortEvidence(split_id="split", end_date="not-a-date"),
            related_inputs={"validation_df": RuntimePortEvidence(start_date="2025-02-01")},
        ),
    )
    assert malformed.status is CompatibilityStatus.INCOMPATIBLE
