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
    "use using with do not only investigate determine whether what does can should positive "
    "negative relationship association predict predicts predicted prediction measure measuring "
    "calculate calculate evaluate based given data dataset synthetic research question".split()
)
_DEFAULT_RESULT_LIMIT = 4
_DESCRIPTION_RESULT_LIMIT = 4
_MIN_DESCRIPTION_SCORE = 4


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
            **({
                "input_schemas": {
                    key: definition.input_models[key].model_json_schema()
                    for key in sorted(definition.input_models)
                }
            } if definition.input_models else {}),
                "output_keys": sorted(definition.output_keys),
                "output_types": {
                    key: definition.output_types[key] for key in sorted(definition.output_types)
                },
                "input_roles": {
                    key: definition.input_roles[key] for key in sorted(definition.input_roles)
                },
                "output_roles": {
                    key: definition.output_roles[key] for key in sorted(definition.output_roles)
                },
                "allow_dynamic_output_keys": definition.allow_dynamic_output_keys,
            }
        )
    return capabilities


def _add_typed_compatibility(
    discovered: list[dict[str, Any]], registry: OperationRegistry
) -> list[dict[str, Any]]:
    """Describe compatible discovered producers using only declared registry types."""
    reachable: set[str] = set()
    available: set[tuple[str, str | None]] = set()
    pending = list(discovered)
    while pending:
        remaining: list[dict[str, Any]] = []
        progressed = False
        for capability in pending:
            required = [
                (capability["input_types"][name], capability["input_roles"].get(name))
                for name in capability["required_inputs"]
                if capability["input_types"].get(name) in {"dataframe", "series"}
            ]
            if not all(
                any(
                    produced_type == expected_type
                    and (expected_role is None or produced_role == expected_role)
                    for produced_type, produced_role in available
                )
                for expected_type, expected_role in required
            ):
                remaining.append(capability)
                continue
            reachable.add(capability["name"])
            available.update(
                (value_type, capability["output_roles"].get(output_name))
                for output_name, value_type in capability["output_types"].items()
                if value_type in {"dataframe", "series"}
            )
            progressed = True
        if not progressed:
            break
        pending = remaining

    producers_by_type: dict[str, list[dict[str, str]]] = {}
    for producer in _capabilities_from_registry(registry):
        for output_key, output_type in producer["output_types"].items():
            if output_type in {"dataframe", "series", "mapping"}:
                producers_by_type.setdefault(output_type, []).append(
                    {"operation": producer["name"], "output_key": output_key}
                )

    discovered_names = {item["name"] for item in discovered}
    enriched: list[dict[str, Any]] = []
    for capability in discovered:
        compatible: dict[str, list[dict[str, str]]] = {}
        type_only_matches: dict[str, list[dict[str, str]]] = {}
        for input_name, input_type in capability["input_types"].items():
            if input_type not in {"dataframe", "series", "mapping"}:
                continue
            candidates = [
                producer
                for producer in producers_by_type.get(input_type, [])
                if producer["operation"] in discovered_names
                and producer["operation"] in reachable
            ]
            required_role = capability.get("input_roles", {}).get(input_name)
            confirmed = [
                producer for producer in candidates
                if not required_role
                or registry.get(producer["operation"]).output_roles.get(producer["output_key"])
                == required_role
            ]
            compatible[input_name] = confirmed
            if required_role:
                type_only_matches[input_name] = [
                    producer for producer in candidates if producer not in confirmed
                ]
        enriched.append({
            **capability,
            "compatible_producers": compatible,
            "type_only_matches_not_semantically_verified": type_only_matches,
        })
    return enriched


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
    # Preserve a bounded number of strong description matches even when other
    # lexical name matches would crowd them out. Intent terms can then surface
    # capabilities without a hard-coded question-to-operation mapping.
    description_ranked: list[tuple[int, str, dict[str, Any]]] = []
    for capability in capabilities:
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
        description_score = (
            2 * len(query_terms & description_terms)
            + len(query_terms & contract_terms)
        )
        if description_score >= _MIN_DESCRIPTION_SCORE:
            description_ranked.append(
                (description_score, capability["name"], capability)
            )
    description_ranked.sort(key=lambda item: (-item[0], item[1]))
    description_matches = description_ranked[:_DESCRIPTION_RESULT_LIMIT]
    selected_ids = {item["name"] for item in selected}
    selected.extend(
        capability for _score, name, capability in description_matches
        if name not in selected_ids
    )
    structured_types = {"dataframe", "series", "mapping"}
    # Keep relevant source operations that can read explicit execution context, even when
    # higher lexical matches are panel-only wrappers with no plan-level DataFrame producer.
    structured_types = {"dataframe", "series"}
    selected_ids = {item[2] for item in selected_ranked}
    context_sources = [
        item for item in ranked
        if item[2] not in selected_ids
        and all(
            capability_type not in structured_types
            for input_name in item[3]["required_inputs"]
            for capability_type in [item[3]["input_types"].get(input_name)]
        )
    ]
    selected.extend(item[3] for item in context_sources[:4])
    def required_pairs(items: list[dict[str, Any]]) -> set[tuple[str, str | None]]:
        return {
            (capability["input_types"][name], capability["input_roles"].get(name))
            for capability in items
            for name in capability["required_inputs"]
            if capability["input_types"].get(name) in structured_types
        }

    def output_pairs(capability: dict[str, Any]) -> set[tuple[str, str | None]]:
        return {
            (value_type, capability["output_roles"].get(output_name))
            for output_name, value_type in capability["output_types"].items()
            if value_type in structured_types
        }

    supplied_pairs = {
        pair for capability in selected
        if not required_pairs([capability])
        for pair in output_pairs(capability)
    }
    needed_pairs = required_pairs(selected) - supplied_pairs
    # Include the strongest registered producer for each missing typed input. This keeps
    # discovery composable without returning the entire registry or mapping questions to workflows.
    selected_ids = {item["name"] for item in selected}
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
            candidate["output_types"].get(output_name) == expected_type
            and (expected_role is None
                 or candidate["output_roles"].get(output_name) == expected_role)
            for output_name in candidate["output_keys"]
            for expected_type, expected_role in needed_pairs
        )
    ]
    for candidate in named_candidates:
        candidate_pairs = output_pairs(candidate)
        matched_pairs = {
            needed for needed in needed_pairs
            if any(
                produced_type == needed[0]
                and (needed[1] is None or produced_role == needed[1])
                for produced_type, produced_role in candidate_pairs
            )
        }
        if matched_pairs:
            selected.append(candidate)
            needed_pairs -= matched_pairs
        if not needed_pairs:
            break

    # Keep only operations that can be composed from literal/configuration inputs and typed
    # outputs of another selected operation. This removes e.g. panel-only handlers when a plan
    # has no registered DataFrame producer, while retaining context-backed source operations.
    reachable: list[dict[str, Any]] = []
    available_pairs: set[tuple[str, str | None]] = set()
    pending = list(selected)
    while pending:
        remaining: list[dict[str, Any]] = []
        progress = False
        for capability in pending:
            required_types = [
                (capability["input_types"][name], capability["input_roles"].get(name))
                for name in capability["required_inputs"]
                if capability["input_types"].get(name) in structured_types
            ]
            if all(
                any(
                    produced_type == expected_type
                    and (expected_role is None or produced_role == expected_role)
                    for produced_type, produced_role in available_pairs
                )
                for expected_type, expected_role in required_types
            ):
                reachable.append(capability)
                available_pairs.update(output_pairs(capability))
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
            return _add_typed_compatibility(capabilities, registry)
        search_query = query if base_query == "*" else base_query
        results = _search_capabilities(capabilities, search_query)
        if results:
            return _add_typed_compatibility(results, registry)
        return _add_typed_compatibility(capabilities, registry) if base_query == "*" else []

    tool_factory = _get_structured_tool_factory()
    return tool_factory.from_function(
        func=discover_research_capabilities,
        name=_TOOL_NAME,
        description=_TOOL_DESCRIPTION,
    )


__all__ = ["create_research_capability_tool"]
