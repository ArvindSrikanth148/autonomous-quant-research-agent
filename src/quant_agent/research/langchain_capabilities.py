"""Read-only LangChain discovery for the live trusted operation registry."""
from __future__ import annotations

from typing import Any

from quant_agent.research.operation_registry import OperationRegistry


_TOOL_NAME = "discover_research_capabilities"
_TOOL_DESCRIPTION = (
    "List the research operations currently registered in the trusted operation registry, "
    "including their declared input and output contracts. This tool only describes capabilities; "
    "it does not execute operations or validate or run experiment plans."
)


def _get_structured_tool_factory() -> Any:
    """Import LangChain Core only when constructing the actual tool."""
    from langchain_core.tools import StructuredTool

    return StructuredTool


def _capabilities_from_registry(registry: OperationRegistry) -> list[dict[str, Any]]:
    """Return a deterministic, JSON-serializable projection of registered metadata."""
    capabilities: list[dict[str, Any]] = []
    for name in sorted(registry.names()):
        definition = registry.get(name)
        capabilities.append(
            {
                "name": definition.name,
                "description": definition.description,
                "required_inputs": sorted(definition.required_inputs),
                "optional_inputs": sorted(definition.optional_inputs),
                "input_types": {
                    key: definition.input_types[key] for key in sorted(definition.input_types)
                },
                "output_keys": sorted(definition.output_keys),
                "output_types": {
                    key: definition.output_types[key] for key in sorted(definition.output_types)
                },
                "allow_dynamic_output_keys": definition.allow_dynamic_output_keys,
            }
        )
    return capabilities


def create_research_capability_tool(registry: OperationRegistry) -> Any:
    """Create a discovery-only LangChain tool backed by the supplied live registry.

    The registry must be the application's trusted registry. Each tool invocation reads its
    current names and definitions; operation handlers and execution components are never called.
    """
    if not isinstance(registry, OperationRegistry):
        raise TypeError("registry must be an OperationRegistry")

    def discover_research_capabilities() -> list[dict[str, Any]]:
        return _capabilities_from_registry(registry)

    tool_factory = _get_structured_tool_factory()
    return tool_factory.from_function(
        func=discover_research_capabilities,
        name=_TOOL_NAME,
        description=_TOOL_DESCRIPTION,
    )


__all__ = ["create_research_capability_tool"]