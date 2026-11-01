from __future__ import annotations

import json
from typing import Any

import pytest

import quant_agent.research.langchain_capabilities as capabilities_module
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry


class _FakeStructuredTool:
    def __init__(self, func: Any, name: str, description: str) -> None:
        self.func = func
        self.name = name
        self.description = description

    @classmethod
    def from_function(cls, *, func: Any, name: str, description: str) -> _FakeStructuredTool:
        return cls(func=func, name=name, description=description)

    def invoke(self, _input: dict[str, Any] | None = None) -> Any:
        return self.func()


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
    discovered = tool.invoke({})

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
            "allow_dynamic_output_keys": False,
        },
        {
            "name": "transform.panel",
            "description": "",
            "required_inputs": ["panel"],
            "optional_inputs": [],
            "input_types": {"panel": "dataframe"},
            "output_keys": ["columns", "data"],
            "output_types": {"data": "dataframe"},
            "allow_dynamic_output_keys": True,
        },
    ]
    assert tool.func.__name__ == "discover_research_capabilities"
    assert isinstance(discovered, list)
    json.dumps(discovered)


def test_discovery_reads_registry_updates_on_each_invocation(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    registry = OperationRegistry()
    registry.register(_definition("stats.first"))
    tool = capabilities_module.create_research_capability_tool(registry)

    assert [item["name"] for item in tool.invoke({})] == ["stats.first"]
    registry.register(_definition("stats.added_later", description="Added after construction."))
    assert [item["name"] for item in tool.invoke({})] == [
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

    assert tool.invoke({}) == [
        {
            "name": "stats.partial",
            "description": "",
            "required_inputs": ["left", "right"],
            "optional_inputs": [],
            "input_types": {"left": "series"},
            "output_keys": ["count", "result"],
            "output_types": {},
            "allow_dynamic_output_keys": False,
        }
    ]


def test_discovery_only_exposes_members_of_the_injected_registry(
    fake_structured_tool: type[_FakeStructuredTool],
) -> None:
    registry = OperationRegistry()
    registry.register(_definition("stats.allowed"))
    tool = capabilities_module.create_research_capability_tool(registry)

    names = {item["name"] for item in tool.invoke({})}
    assert names == {"stats.allowed"}
    with pytest.raises(ValueError, match="not allowlisted"):
        registry.get("stats.not_registered")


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
    assert tool.args == {}
    assert tool.invoke({}) == [
        {
            "name": "stats.first",
            "description": "First discovery-only capability.",
            "required_inputs": ["series"],
            "optional_inputs": [],
            "input_types": {},
            "output_keys": ["estimate"],
            "output_types": {},
            "allow_dynamic_output_keys": False,
        }
    ]

    registry.register(_definition("stats.second", description="Added later."))
    assert [entry["name"] for entry in tool.invoke({})] == ["stats.first", "stats.second"]