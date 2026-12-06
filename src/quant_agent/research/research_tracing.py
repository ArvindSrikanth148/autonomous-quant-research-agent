"""Safe trace configuration and Runnable invocation helpers for adaptive research."""
from __future__ import annotations

import hashlib
import inspect
from collections.abc import Mapping
from typing import Any


def build_research_trace_config(
    *,
    session_id: str,
    objective: str,
    dataset_id: str,
    hypothesis_ids: list[str],
    iteration: int = 0,
    status: str = "started",
    remaining_budget: int | None = None,
    termination_reason: str | None = None,
) -> dict[str, Any]:
    """Return safe root metadata; objective contents and datasets are not duplicated."""
    objective_digest = hashlib.sha256(objective.encode("utf-8")).hexdigest()
    return {
        "run_name": "adaptive_research_session",
        "tags": ["quant_research", "adaptive_research"],
        "metadata": {
            "research_session_id": session_id,
            "objective_sha256": objective_digest,
            "dataset_id": dataset_id,
            "active_hypothesis_ids": list(hypothesis_ids),
            "iteration": iteration,
            "research_status": status,
            "remaining_budget": remaining_budget,
            "termination_reason": termination_reason,
        },
    }


def child_trace_config(
    parent: Mapping[str, Any] | None,
    *,
    run_name: str,
    metadata: Mapping[str, Any] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any] | None:
    """Copy parent callbacks/config while assigning a named child run and metadata."""
    if parent is None:
        return None
    child = dict(parent)
    merged_metadata = dict(parent.get("metadata", {}))
    merged_metadata.update(metadata or {})
    child["metadata"] = merged_metadata
    child["run_name"] = run_name
    child["tags"] = list(dict.fromkeys([*parent.get("tags", []), *(tags or [])]))
    return child


def invoke_runnable(
    runnable: Any,
    inputs: Any,
    *,
    config: Mapping[str, Any] | None = None,
) -> Any:
    """Invoke a LangChain Runnable with inherited callbacks when its API supports config.

    Tiny injected test doubles predate RunnableConfig and expose ``invoke(input)`` only. Their
    supported call contract is retained without catching invocation errors or retrying calls.
    """
    invoke = runnable.invoke
    if config is None or not _accepts_config(invoke):
        return invoke(inputs)
    return invoke(inputs, config=dict(config))


def _accepts_config(invoke: Any) -> bool:
    try:
        parameters = inspect.signature(invoke).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        parameter.name == "config"
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


__all__ = ["build_research_trace_config", "child_trace_config", "invoke_runnable"]
