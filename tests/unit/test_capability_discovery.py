from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from quant_agent.adapters.project1_operations import build_composable_registry
from quant_agent.research.capability_discovery import (
    CapabilityCatalogError, analyze_input_sources, discover_research_capabilities,
    get_operation_details, registry_capability_metrics, search_capabilities,
)
from quant_agent.research.experiment_executor import ExecutionContext
from quant_agent.research.intent_compiler import CompilerContext
from quant_agent.research.operation_contracts import DataFrameSchemaContract, LineageContract, PortContract
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry


def _context() -> CompilerContext:
    dataset = pd.DataFrame({
        "Date": pd.date_range("2025-01-01", periods=4),
        "Symbol": ["A", "B", "A", "B"],
        "reversal": [1.0, -1.0, 0.5, -0.5],
        "target": [0.1, -0.1, 0.05, -0.05],
    })
    execution = ExecutionContext(
        dataset=dataset, dataset_id="capability-test", feature_columns=["reversal"],
        target_column="target", timestamp_column="Date", entity_column="Symbol",
    )
    return CompilerContext.from_execution_context(
        execution, plan_created_at=datetime(2026, 1, 1, tzinfo=UTC)
    )


def test_discovery_preserves_all_registry_operations_when_surface_is_limited() -> None:
    registry = build_composable_registry()
    full = discover_research_capabilities(registry)
    limited = discover_research_capabilities(
        registry, "test reversal signal significance with permutation", limit=5
    )

    assert len(full.operations) == len(full.all_operation_ids) == 68
    assert len(limited.operations) == 68
    assert len(limited.surfaced_operations) == 5
    assert len(limited.omitted_operation_ids) == 63
    assert set(limited.all_operation_ids) == set(limited.omitted_operation_ids) | {
        item["operation_id"] for item in limited.surfaced_operations
    }
    assert "stats.permutation_test" in {
        item["operation_id"] for item in limited.surfaced_operations
    }
    assert "not compatibility proof" in limited.ranking_method


def test_discovery_is_deterministic_and_exposes_stable_vs_conditional_ports() -> None:
    registry = build_composable_registry()
    first = discover_research_capabilities(registry, "daily IC inference", limit=7)
    second = discover_research_capabilities(registry, "daily IC inference", limit=7)

    assert first.model_dump() == second.model_dump()
    assert first.full_metadata_bytes > first.surfaced_payload_bytes
    assert first.full_metadata_bytes > 0 and first.surfaced_payload_bytes > 0
    p1_ic = next(item for item in first.operations
                 if item["operation_id"] == "p1.alpha.cross_sectional_ic")
    assert {item["name"] for item in p1_ic["outputs"]} >= {"data"}
    assert any(item["name"] == "series" for item in p1_ic["conditional_outputs"])
    assert p1_ic["contract_completeness"] == "dynamic_or_ambiguous_outputs"
    assert p1_ic["parameter_details"]
    assert p1_ic["callable_signature"]


def test_discovery_includes_context_and_contract_requirements_without_claiming_proof() -> None:
    registry = build_composable_registry()
    context = _context()
    result = discover_research_capabilities(
        registry, "evaluate reversal signal", available_context=context, limit=10
    )
    signal = next(item for item in result.operations if item["operation_id"] == "signal.evaluate")
    assert signal["source_inference_supported"] is None
    assert signal["unique_source_resolvability"] == "not_evaluated"
    assert signal["runtime_verification_required"] is True
    permutation = next(item for item in result.operations if item["operation_id"] == "stats.permutation_test")
    assert permutation["runtime_verification_required"] is True
    signal_port = next(item for item in signal["outputs"] if item["name"] == "signal")
    assert signal_port["role"] == "predictive_signal"


def test_progressive_discovery_is_compact_and_keeps_every_operation_reachable() -> None:
    registry = build_composable_registry()
    result = search_capabilities(registry, "predictive signal permutation significance", limit=6)
    assert len(result["operations"]) <= 6
    assert result["total_registry_operations"] == 68
    assert result["more_available"] is True
    assert result["response_bytes"] < 4_000
    details = get_operation_details(registry, ["stats.permutation_test"])
    operation = details["operations"][0]
    assert operation["required_inputs"] == ["signal"]
    assert "permutation_p_value" in operation["scientific_outputs"]
    assert "stats.permutation_test" in registry.names()
    compact = next(item for item in result["operations"] if item["id"] == "stats.permutation_test")
    assert compact["required_inputs"] == [{
        "name": "signal", "kind": "source", "type": "series", "role": "predictive_signal",
    }]


def test_zero_overlap_search_reports_no_relevant_match_without_hiding_registry() -> None:
    registry = build_composable_registry()
    result = search_capabilities(registry, "zzqv-unrelated-request-token", limit=6)
    assert result["operations"] == []
    assert result["no_relevant_match"] is True
    assert result["total_registry_operations"] == 68
    # The empty shortlist is not an allowlist: a later objective-specific query can
    # still retrieve an operation outside any initial surface.
    alternate = search_capabilities(registry, "regime subperiod robustness", limit=6)
    assert "p1.falsification.regime_robustness" in {
        item["id"] for item in alternate["operations"]
    }


def test_source_candidate_analysis_does_not_equate_type_match_with_resolution() -> None:
    registry = build_composable_registry()
    report = analyze_input_sources(registry, "stats.permutation_test", "signal", _context())
    assert report["candidate_availability"] == "potential_candidates_only"
    assert report["unique_source_resolvability"] == "unknown"
    assert report["runtime_confirmation_required"] is True
    assert any("signal.evaluate.signal" == item["source"] for item in report["candidates"])


def test_operation_owned_wrapper_classification_preserves_scientific_columns_output() -> None:
    from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry

    registry = OperationRegistry()
    registry.register(OperationDefinition(
        "custom.scientific_columns", lambda context, inputs: {"columns": 7},
        output_keys=frozenset({"columns"}), output_types={"columns": "scalar"},
    ))
    full = discover_research_capabilities(registry)
    output = full.operations[0]["outputs"][0]
    assert output["name"] == "columns"
    assert output["scientific"] is True
    assert output["classification"] == "scientific"


def test_registered_project1_catalog_failure_is_visible(monkeypatch) -> None:
    import quant_agent.adapters.project1_operations as project1

    monkeypatch.setattr(project1, "project1_operation_catalog", lambda: [])
    with pytest.raises(CapabilityCatalogError, match="missing registered operations"):
        discover_research_capabilities(build_composable_registry())


def test_unexpected_catalog_construction_errors_are_not_silenced(monkeypatch):
    import quant_agent.adapters.project1_operations as project1

    def fail():
        raise RuntimeError("controlled catalog failure")

    monkeypatch.setattr(project1, "project1_operation_catalog", fail)
    registry = OperationRegistry()
    registry.register(OperationDefinition("custom.only", lambda c, i: {}, output_keys=frozenset({"v"})))
    with pytest.raises(CapabilityCatalogError, match="controlled catalog failure"):
        discover_research_capabilities(registry)


def test_optional_adapter_import_failure_is_ignored_only_for_custom_registry(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name == "quant_agent.adapters.project1_operations":
            raise ImportError("controlled missing adapter")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    custom = OperationRegistry()
    custom.register(OperationDefinition("custom.only", lambda c, i: {}, output_keys=frozenset({"v"})))
    assert discover_research_capabilities(custom).all_operation_ids == ("custom.only",)

    required = OperationRegistry()
    required.register(OperationDefinition("p1.required", lambda c, i: {}, output_keys=frozenset({"v"})))
    with pytest.raises(CapabilityCatalogError, match="registered but their catalog adapter is unavailable"):
        discover_research_capabilities(required)


def test_discovery_rejects_invalid_limits() -> None:
    registry = build_composable_registry()
    for value in (0, -1, True, 1.5):
        try:
            discover_research_capabilities(registry, limit=value)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid limit must be rejected")


def _source_registry(*, producer_count=0, producer_role="predictive_signal", lineage=False):
    registry = OperationRegistry()
    registry.register(OperationDefinition(
        "custom.consumer", lambda context, inputs: {},
        required_inputs=frozenset({"signal"}), input_contracts={"signal": PortContract(
            "series", "predictive_signal", lineage=LineageContract(same_row_alignment=lineage),
        )},
    ))
    for index in range(producer_count):
        registry.register(OperationDefinition(
            f"custom.producer_{index}", lambda context, inputs: {},
            output_keys=frozenset({"value"}),
            output_contracts={"value": PortContract("series", producer_role)},
        ))
    return registry


def test_source_analysis_distinguishes_none_unique_ambiguous_and_incompatible():
    none = analyze_input_sources(_source_registry(), "custom.consumer", "signal")
    assert none["candidate_availability"] == "none_found"

    one = analyze_input_sources(_source_registry(producer_count=1), "custom.consumer", "signal")
    assert one["unique_source_resolvability"] == "true"
    assert one["explicit_selection"] == "not_required_by_candidate_count"

    many = analyze_input_sources(_source_registry(producer_count=2), "custom.consumer", "signal")
    assert many["unique_source_resolvability"] == "ambiguous"
    assert many["explicit_selection"] == "scientifically_required"

    wrong_role = analyze_input_sources(
        _source_registry(producer_count=1, producer_role="portfolio_returns"),
        "custom.consumer", "signal",
    )
    assert wrong_role["candidate_availability"] == "incompatible_candidates_only"
    assert wrong_role["incompatible_candidates"][0]["status"] == "INCOMPATIBLE"


def test_source_analysis_reports_lineage_potential_and_context_schema_mismatch():
    potential = analyze_input_sources(
        _source_registry(producer_count=1, lineage=True), "custom.consumer", "signal"
    )
    assert potential["candidate_availability"] == "potential_candidates_only"
    assert potential["unique_source_resolvability"] == "unknown"

    registry = OperationRegistry()
    registry.register(OperationDefinition(
        "custom.panel_consumer", lambda context, inputs: {},
        required_inputs=frozenset({"panel"}), input_contracts={"panel": PortContract(
            "dataframe", "panel", DataFrameSchemaContract(required_columns=("missing",)),
        )},
    ))
    context = CompilerContext(
        dataset=pd.DataFrame({"Date": [datetime(2025, 1, 1)], "Symbol": ["A"]}),
        dataset_id="schema-mismatch", feature_columns=(), target_column="target",
        context_resource_types={"research_dataset": "dataframe"},
    )
    report = analyze_input_sources(registry, "custom.panel_consumer", "panel", context)
    assert report["incompatible_candidates"][0]["source"] == "research_dataset"
    assert report["incompatible_candidates"][0]["status"] == "INCOMPATIBLE"


def test_registry_metrics_are_orthogonal_and_do_not_claim_unique_resolution():
    metrics = registry_capability_metrics(build_composable_registry())
    assert metrics["operation_count"] == 68
    assert metrics["stable_scientific_output_ports"] > 0
    assert metrics["operations_with_dynamic_output_keys"] == 33
    assert metrics["unique_source_resolvability"].startswith("not_evaluated")
