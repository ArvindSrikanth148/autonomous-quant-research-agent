from __future__ import annotations

import json
from typing import Any

import pytest

import quant_agent.research.langchain_capabilities as capabilities_module
from quant_agent.research.operation_registry import (
    OperationDefinition,
    OperationRegistry,
    build_builtin_registry,
)
from quant_agent.schemas.signal import SignalExpression


class _FakeStructuredTool:
    def __init__(self, func: Any, name: str, description: str) -> None:
        self.func = func
        self.name = name
        self.description = description
        self.args = {}

    @classmethod
    def from_function(cls, *, func: Any, name: str, description: str) -> _FakeStructuredTool:
        return cls(func=func, name=name, description=description)

    def invoke(self, _input: dict[str, Any] | None = None) -> Any:
        return self.func(**(_input or {}))


@pytest.fixture
def fake_structured_tool(monkeypatch: pytest.MonkeyPatch) -> type[_FakeStructuredTool]:
    monkeypatch.setattr(
        capabilities_module, "_get_structured_tool_factory", lambda: _FakeStructuredTool
    )
    return _FakeStructuredTool


def _handler_must_not_run(_context: Any, _inputs: Any) -> Any:
    raise AssertionError("capability discovery must not invoke operation handlers")


def _definition(
    name: str,
    *,
    required: frozenset[str] = frozenset(),
    optional: frozenset[str] = frozenset(),
    description: str = "",
    output_keys: frozenset[str] = frozenset(),
    input_types: dict[str, str] | None = None,
    output_types: dict[str, str] | None = None,
    allow_dynamic_output_keys: bool = False,
    input_models: dict[str, type] | None = None,
) -> OperationDefinition:
    return OperationDefinition(
        name=name,
        handler=_handler_must_not_run,
        required_inputs=required,
        optional_inputs=optional,
        description=description,
        output_keys=output_keys,
        input_types=input_types or {},
        output_types=output_types or {},
        allow_dynamic_output_keys=allow_dynamic_output_keys,
        input_models=input_models or {},
    )


def test_discovery_projects_registry_contracts_and_never_calls_handlers(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    registry = OperationRegistry()
    registry.register(
        _definition(
            "stats.summary",
            required=frozenset({"signal"}),
            optional=frozenset({"target", "timestamp"}),
            description="Summarize a signal.",
            output_keys=frozenset({"mean", "series"}),
            input_types={"signal": "series"},
            output_types={"mean": "scalar"},
        )
    )
    registry.register(
        _definition(
            "transform.panel",
            required=frozenset({"panel"}),
            output_keys=frozenset({"data", "columns"}),
            input_types={"panel": "dataframe"},
            output_types={"data": "dataframe"},
            allow_dynamic_output_keys=True,
        )
    )

    tool = capabilities_module.create_research_capability_tool(registry)
    discovered = tool.invoke({"query": "*"})

    assert tool.name == "discover_research_capabilities"
    assert "only describes capabilities" in tool.description
    assert discovered == [
        {
            "name": "stats.summary",
            "description": "Summarize a signal.",
            "required_inputs": ["signal"],
            "optional_inputs": ["target", "timestamp"],
            "input_types": {"signal": "series"},
            "output_keys": ["mean", "series"],
            "output_types": {"mean": "scalar"},
            "input_roles": {},
            "output_roles": {},
            "allow_dynamic_output_keys": False,
            "compatible_producers": {"signal": []},
            "type_only_matches_not_semantically_verified": {},
        },
        {
            "name": "transform.panel",
            "description": "",
            "required_inputs": ["panel"],
            "optional_inputs": [],
            "input_types": {"panel": "dataframe"},
            "output_keys": ["columns", "data"],
            "output_types": {"data": "dataframe"},
            "input_roles": {},
            "output_roles": {},
            "allow_dynamic_output_keys": True,
            "compatible_producers": {"panel": []},
            "type_only_matches_not_semantically_verified": {},
        },
    ]
    assert tool.func.__name__ == "discover_research_capabilities"
    assert isinstance(discovered, list)
    json.dumps(discovered)


def test_signal_expression_schema_is_included_in_discovery_contract() -> None:
    registry = OperationRegistry()
    registry.register(_definition(
        "signal.evaluate",
        required=frozenset({"expression"}),
        input_models={"expression": SignalExpression},
    ))
    capability = capabilities_module.create_research_capability_tool(registry).invoke(
        {"query": "*"}
    )[0]

    expression_schema = capability["input_schemas"]["expression"]
    assert expression_schema["$ref"] == "#/$defs/SignalExpression"
    signal_expression_schema = expression_schema["$defs"]["SignalExpression"]
    assert signal_expression_schema["properties"]["kind"]["$ref"] == "#/$defs/ExpressionKind"
    assert expression_schema["$defs"]["ExpressionKind"]["enum"] == [
        "feature", "constant", "unary", "binary", "rolling"
    ]


def test_discovery_reads_registry_updates_on_each_invocation(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    registry = OperationRegistry()
    registry.register(_definition("stats.first"))
    tool = capabilities_module.create_research_capability_tool(registry)

    assert [item["name"] for item in tool.invoke({"query": "*"})] == ["stats.first"]
    registry.register(_definition("stats.added_later", description="Added after construction."))
    assert [item["name"] for item in tool.invoke({"query": "*"})] == [
        "stats.added_later",
        "stats.first",
    ]


def test_discovery_preserves_empty_and_partial_contract_metadata(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    registry = OperationRegistry()
    registry.register(
        _definition(
            "stats.partial",
            required=frozenset({"left", "right"}),
            output_keys=frozenset({"result", "count"}),
            input_types={"left": "series"},
        )
    )
    tool = capabilities_module.create_research_capability_tool(registry)

    assert tool.invoke({"query": "*"}) == [
        {
            "name": "stats.partial",
            "description": "",
            "required_inputs": ["left", "right"],
            "optional_inputs": [],
            "input_types": {"left": "series"},
            "output_keys": ["count", "result"],
            "output_types": {},
            "input_roles": {},
            "output_roles": {},
            "allow_dynamic_output_keys": False,
            "compatible_producers": {"left": []},
            "type_only_matches_not_semantically_verified": {},
        }
    ]


def test_discovery_only_exposes_members_of_the_injected_registry(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    registry = OperationRegistry()
    registry.register(_definition("stats.allowed"))
    tool = capabilities_module.create_research_capability_tool(registry)

    names = {item["name"] for item in tool.invoke({"query": "*"})}
    assert names == {"stats.allowed"}
    with pytest.raises(ValueError, match="not allowlisted"):
        registry.get("stats.not_registered")


def test_significance_query_discovers_reachable_registered_permutation_test(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    registry = build_builtin_registry()
    tool = capabilities_module.create_research_capability_tool(
        registry,
        query="test whether cross-sectional IC is statistically significant using hypothesis testing",
    )

    names = {item["name"] for item in tool.invoke({
        "query": "test whether cross-sectional IC is statistically significant using hypothesis testing"
    })}

    assert "stats.permutation_test" in names
    assert "signal.evaluate" in names


def test_inferential_followup_query_discovers_permutation_test_without_keyword_overlap(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    from quant_agent.adapters.project1_operations import build_composable_registry

    registry = build_composable_registry(include_builtin=True)
    query = (
        "Investigate whether the cross-sectional IC results achieve statistical significance "
        "through hypothesis testing, and assess economic viability in the synthetic universe.\n"
        "Use this deterministic synthetic panel only.. reversal_signal is the negative of the "
        "prior generated period return, and future_return was generated with a positive "
        "coefficient on that signal plus seeded noise.. Discover relevant trusted operations "
        "and treat the main empirical question as whether the signal and next-period returns "
        "have a cross-sectional association; choose robustness and falsification analyses "
        "based on persisted results."
    )
    names = {
        item["name"]
        for item in capabilities_module.create_research_capability_tool(
            registry, query=query
        ).invoke({"query": query})
    }

    assert "stats.permutation_test" in names
    assert "signal.evaluate" in names


def test_query_ranks_relevant_capabilities_and_full_registry_remains_searchable(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    registry = OperationRegistry()
    registry.register(_definition(
        "stats.cross_sectional_ic",
        description="Measure cross-sectional information coefficients for a signal and forward returns.",
        required=frozenset({"signal"}),
        output_keys=frozenset({"mean_ic", "daily_metrics"}),
    ))
    registry.register(_definition(
        "p1.risk.max_drawdown",
        description="Calculate maximum drawdown of portfolio returns.",
        required=frozenset({"returns"}),
        output_keys=frozenset({"max_drawdown"}),
    ))
    registry.register(_definition(
        "signal.evaluate",
        description="Evaluate a validated signal expression against panel features.",
        required=frozenset({"expression"}),
        output_keys=frozenset({"signal"}),
    ))
    relevant = capabilities_module.create_research_capability_tool(
        registry, query="cross-sectional information coefficient signal"
    ).invoke({"query": "cross-sectional information coefficient signal"})
    assert [item["name"] for item in relevant][0] == "stats.cross_sectional_ic"
    assert "signal.evaluate" in {item["name"] for item in relevant}
    assert "p1.risk.max_drawdown" not in {item["name"] for item in relevant}

    all_capabilities = capabilities_module.create_research_capability_tool(
        registry, query="*"
    ).invoke({"query": "*"})
    assert {item["name"] for item in all_capabilities} == set(registry.names())


def test_search_adds_a_typed_producer_when_a_relevant_capability_needs_one(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    registry = OperationRegistry()
    registry.register(_definition(
        "stats.cross_sectional_ic",
        description="Daily cross-sectional Pearson information coefficient.",
        required=frozenset({"signal"}),
        input_types={"signal": "series"},
        output_keys=frozenset({"mean_ic"}),
    ))
    registry.register(_definition(
        "signal.evaluate",
        description="Evaluate a validated signal expression.",
        required=frozenset({"expression"}),
        input_types={"expression": "mapping"},
        output_keys=frozenset({"signal"}),
        output_types={"signal": "series"},
    ))
    for name in (
        "p1.alpha.cross_sectional_ic", "p1.decay.forward_returns",
        "p1.decay.ic_observations", "p1.signals.reversal", "p1.features.returns",
    ):
        registry.register(_definition(
            name,
            description="Cross-sectional signal return operation for panel observations.",
            required=frozenset({"panel"}),
            input_types={"panel": "dataframe"},
            output_keys=frozenset({"data"}),
            output_types={"data": "dataframe"},
        ))

    results = capabilities_module.create_research_capability_tool(
        registry, query="cross-sectional signal information coefficient"
    ).invoke({"query": "relevant operations"})
    names = [item["name"] for item in results]

    assert "stats.cross_sectional_ic" in names[:4]
    assert "signal.evaluate" in names
    assert len(names) <= 5


def test_builtin_series_consumers_discover_a_composable_signal_producer(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    from quant_agent.research.operation_registry import build_builtin_registry

    builtin_registry = build_builtin_registry()
    for operation, query in (
        ("stats.permutation_test", "Test momentum and forward return using a permutation test."),
        ("stats.subgroup_ic", "Compare momentum and forward return with subgroup IC by entity."),
    ):
        results = capabilities_module.create_research_capability_tool(
            builtin_registry, query=query
        ).invoke({"query": query})
        by_name = {item["name"]: item for item in results}
        assert operation in by_name
        assert by_name[operation]["input_types"]["signal"] == "series"
        assert "signal.evaluate" in by_name
        assert by_name["signal.evaluate"]["output_types"]["signal"] == "series"
        assert {tuple(item.values()) for item in by_name[operation]["compatible_producers"]["signal"]} >= {
            ("signal.evaluate", "signal")
        }


def test_full_registry_compatibility_excludes_metrics_tables_as_research_panels(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    from quant_agent.adapters.project1_operations import build_composable_registry

    registry = build_composable_registry(include_builtin=True)
    capabilities = capabilities_module.create_research_capability_tool(
        registry, query="*"
    ).invoke({"query": "*"})
    by_name = {item["name"]: item for item in capabilities}

    permutation = by_name["stats.permutation_test"]
    assert by_name["signal.evaluate"]["input_types"]["expression"] == "mapping"
    assert by_name["signal.evaluate"]["input_roles"]["expression"] == "signal_expression"
    assert "not a JSON-encoded string" in by_name["signal.evaluate"]["description"]
    assert {
        (producer["operation"], producer["output_key"])
        for producer in permutation["compatible_producers"]["signal"]
    } >= {("signal.evaluate", "signal")}
    assert by_name["p1.signals.reversal"]["input_roles"]["panel"] == "panel"
    assert ("stats.cross_sectional_ic", "daily_metrics") in {
        (producer["operation"], producer["output_key"])
        for producer in by_name["p1.signals.reversal"][
            "type_only_matches_not_semantically_verified"
        ]["panel"]
    }
    assert ("stats.cross_sectional_ic", "daily_metrics") not in {
        (producer["operation"], producer["output_key"])
        for producer in by_name["p1.signals.reversal"]["compatible_producers"]["panel"]
    }


def test_context_bound_split_adapter_remains_discoverable_and_p1_panel_split_is_distinct(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    from quant_agent.adapters.project1_operations import build_composable_registry

    registry = build_composable_registry(include_builtin=True)
    assert len(registry.names()) == 68
    assert "validation.temporal_split" in registry.names()
    results = capabilities_module.create_research_capability_tool(
        registry, query="*"
    ).invoke({"query": "*"})
    assert len(results) == 68
    assert "validation.temporal_split" in {item["name"] for item in results}
    assert "p1.validation.oos_split" in {item["name"] for item in results}


@pytest.mark.parametrize("query", [4, None])
def test_discovery_query_arguments_are_bounded(
    fake_structured_tool: type[_FakeStructuredTool],
    query: Any,
) -> None:
    with pytest.raises(TypeError, match="query must be a string"):
        capabilities_module.create_research_capability_tool(OperationRegistry(), query=query)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"required": frozenset({"value"}), "input_types": {"other": "series"}},
         "input_types may describe only declared operation inputs"),
        ({"output_keys": frozenset({"result"}), "output_types": {"other": "scalar"}},
         "output_types may describe only declared operation outputs"),
        ({"required": frozenset({"value"}), "input_types": {"value": "integer"}},
         "unsupported value type"),
    ],
)
def test_registry_rejects_malformed_contract_metadata_before_discovery(
    kwargs: dict[str, Any], message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _definition("stats.invalid", **kwargs)


def test_non_registry_input_is_rejected() -> None:
    with pytest.raises(TypeError, match="registry must be an OperationRegistry"):
        capabilities_module.create_research_capability_tool(object())  # type: ignore[arg-type]


def test_tool_construction_uses_langchain_factory_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class Factory:
        @classmethod
        def from_function(cls, **kwargs: Any) -> object:
            calls.append(kwargs)
            return object()

    monkeypatch.setattr(capabilities_module, "_get_structured_tool_factory", lambda: Factory)
    registry = OperationRegistry()

    result = capabilities_module.create_research_capability_tool(registry)

    assert type(result) is object
    assert len(calls) == 1
    assert calls[0]["name"] == "discover_research_capabilities"
    assert "only describes capabilities" in calls[0]["description"]
    assert callable(calls[0]["func"])


def test_real_structured_tool_constructs_invokes_and_reads_live_registry() -> None:
    langchain_core = pytest.importorskip("langchain_core")
    from langchain_core.tools import StructuredTool

    assert langchain_core is not None
    registry = OperationRegistry()
    registry.register(
        _definition(
            "stats.first",
            description="First discovery-only capability.",
            required=frozenset({"series"}),
            output_keys=frozenset({"estimate"}),
        )
    )
    tool = capabilities_module.create_research_capability_tool(registry)

    assert isinstance(tool, StructuredTool)
    assert tool.name == "discover_research_capabilities"
    assert "only describes capabilities" in tool.description
    assert set(tool.args) == {"query"}
    assert tool.invoke({"query": "*"}) == [
        {
            "name": "stats.first",
            "description": "First discovery-only capability.",
            "required_inputs": ["series"],
            "optional_inputs": [],
            "input_types": {},
            "output_keys": ["estimate"],
            "output_types": {},
            "input_roles": {},
            "output_roles": {},
            "allow_dynamic_output_keys": False,
            "compatible_producers": {},
            "type_only_matches_not_semantically_verified": {},
        }
    ]

    registry.register(_definition("stats.second", description="Added later."))
    assert [entry["name"] for entry in tool.invoke({"query": "*"})] == ["stats.first", "stats.second"]
    assert [entry["name"] for entry in capabilities_module.create_research_capability_tool(
        registry, query="stats.second"
    ).invoke({"query": "stats.second"})] == ["stats.second"]
