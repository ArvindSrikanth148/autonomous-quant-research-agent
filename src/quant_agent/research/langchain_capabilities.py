"""Read-only LangChain discovery for the live trusted operation registry."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from quant_agent.research.operation_registry import OperationRegistry

_TOOL_NAME = "discover_research_capabilities"
_TOOL_DESCRIPTION = (
    "This tool only describes capabilities in the trusted operation registry. Search with a short "
    "research-relevant query; use '*' to list all operations. Results include declared inputs "
    "and outputs. It is read-only and never executes operations."
)

_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset(
    "a an and are as at be by for from has have in into is it of on or that the their this to "
    "use using with do not only test investigate determine whether what does can should positive "
    "negative relationship association predict predicts predicted prediction measure measuring "
    "calculate calculate evaluate based given data dataset synthetic research question".split()
)
_DEFAULT_RESULT_LIMIT = 4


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


def _search_terms(value: str) -> set[str]:
    """Normalize ordinary words and simple plurals without question-specific mappings."""
    terms: set[str] = set()
    for word in _WORD_PATTERN.findall(value.lower()):
        if len(word) > 5 and word.endswith("ies"):
            word = f"{word[:-3]}y"
        elif len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if len(word) > 4 and word.endswith("ing"):
            word = word[:-3]
        if len(word) > 4 and word.endswith("ed"):
            word = word[:-2]
        if word not in _STOP_WORDS and len(word) > 1:
            terms.add(word)
    return terms


def _search_capabilities(
    capabilities: list[dict[str, Any]], query: str
) -> list[dict[str, Any]]:
    if query.strip() == "*":
        return capabilities
    exact_matches = [
        capability
        for capability in capabilities
        if capability["name"].casefold() == query.strip().casefold()
    ]
    if exact_matches:
        return exact_matches
    named_matches = [
        capability
        for capability in capabilities
        if re.search(
            rf"(?<![A-Za-z0-9_.:-]){re.escape(capability['name'])}(?![A-Za-z0-9_.:-])",
            query,
            flags=re.IGNORECASE,
        )
    ]
    if named_matches:
        return named_matches
    query_terms = _search_terms(query)
    if not query_terms:
        return []

    name_terms_by_name = {
        capability["name"]: _search_terms(capability["name"].replace("_", " "))
        for capability in capabilities
    }
    name_term_frequencies = Counter(
        term for terms in name_terms_by_name.values() for term in terms
    )
    ranked: list[tuple[float, int, str, dict[str, Any]]] = []
    for capability in capabilities:
        name_terms = name_terms_by_name[capability["name"]]
        description_terms = _search_terms(capability["description"])
        contract_text = " ".join(
            [
                *capability["required_inputs"],
                *capability["optional_inputs"],
                *capability["output_keys"],
                *capability["input_types"].values(),
                *capability["output_types"].values(),
            ]
        )
        contract_terms = _search_terms(contract_text.replace("_", " "))
        score = (
            5 * len(query_terms & name_terms)
            + 2 * len(query_terms & description_terms)
            + len(query_terms & contract_terms)
        )
        if score:
            name_score = sum(
                1 / name_term_frequencies[term] for term in query_terms & name_terms
            )
            ranked.append((name_score, score, capability["name"], capability))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    name_matches = [item for item in ranked if item[0] > 0]
    selected_ranked = (
        name_matches[:_DEFAULT_RESULT_LIMIT]
        if name_matches
        else ranked[:_DEFAULT_RESULT_LIMIT]
    )
    selected = [item[3] for item in selected_ranked]
    supplied_types = {
        value
        for capability in selected
        if not any(
            capability["input_types"].get(name) in {"dataframe", "series"}
            for name in capability["required_inputs"]
        )
        for value in capability["output_types"].values()
    }
    input_names_by_type: dict[str, set[str]] = {}
    for capability in selected:
        for input_name, input_type in capability["input_types"].items():
            input_names_by_type.setdefault(input_type, set()).add(input_name)
    needed_types = set(input_names_by_type) - supplied_types
    # Include the strongest registered producer for each missing typed input. This keeps
    # discovery composable without returning the entire registry or mapping questions to workflows.
    selected_ids = {item[2] for item in selected_ranked}
    ranked_ids = {item[2] for item in ranked}
    remaining = [item for item in ranked if item[2] not in selected_ids]
    remaining.extend(
        (0, 0, candidate["name"], candidate)
        for candidate in capabilities
        if candidate["name"] not in selected_ids and candidate["name"] not in ranked_ids
    )
    named_candidates = [
        candidate for _name_score, _score, _name, candidate in remaining
        if any(
            input_name in candidate["output_keys"]
            and candidate["output_types"].get(input_name) == output_type
            for output_type, input_names in input_names_by_type.items()
            for input_name in input_names
        )
    ]
    for candidate in named_candidates:
        candidate_types = set(candidate["output_types"].values())
        matched_types = candidate_types & needed_types
        if matched_types:
            selected.append(candidate)
            needed_types -= matched_types
        if not needed_types:
            break

    # Keep only operations that can be composed from literal/configuration inputs and typed
    # outputs of another selected operation. This removes e.g. panel-only handlers when a plan
    # has no registered DataFrame producer, while retaining context-backed source operations.
    reachable: list[dict[str, Any]] = []
    available_types: set[str] = set()
    pending = list(selected)
    while pending:
        remaining: list[dict[str, Any]] = []
        progress = False
        for capability in pending:
            required_types = [
                capability["input_types"][name]
                for name in capability["required_inputs"]
                if capability["input_types"].get(name) in {"dataframe", "series"}
            ]
            if all(value_type in available_types for value_type in required_types):
                reachable.append(capability)
                available_types.update(capability["output_types"].values())
                progress = True
            else:
                remaining.append(capability)
        if not progress:
            break
        pending = remaining
    return reachable


def create_research_capability_tool(registry: OperationRegistry, *, query: str = "*") -> Any:
    """Create a discovery-only LangChain tool backed by the supplied live registry.

    The registry must be the application's trusted registry. Each tool invocation reads its
    current names and definitions; operation handlers and execution components are never called.
    """
    if not isinstance(registry, OperationRegistry):
        raise TypeError("registry must be an OperationRegistry")
    if not isinstance(query, str):
        raise TypeError("query must be a string")

    base_query = query

    def discover_research_capabilities(query: str) -> list[dict[str, Any]]:
        """Search registered capabilities with a short research-relevant query."""
        if not query.strip():
            raise ValueError("query must be a non-empty string")
        capabilities = _capabilities_from_registry(registry)
        if query.strip() == "*":
            return capabilities
        search_query = query if base_query == "*" else base_query
        results = _search_capabilities(capabilities, search_query)
        if results:
            return results
        return capabilities if base_query == "*" else []

    tool_factory = _get_structured_tool_factory()
    return tool_factory.from_function(
        func=discover_research_capabilities,
        name=_TOOL_NAME,
        description=_TOOL_DESCRIPTION,
    )


__all__ = ["create_research_capability_tool"]
