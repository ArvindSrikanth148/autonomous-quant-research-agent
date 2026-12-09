from __future__ import annotations

from quant_agent.research.research_tracing import (
    build_research_trace_config,
    child_trace_config,
    invoke_runnable,
)


def test_root_trace_config_contains_safe_correlation_metadata_only() -> None:
    config = build_research_trace_config(
        session_id="session-1",
        objective="Private objective contents",
        dataset_id="dataset-1",
        hypothesis_ids=["hypothesis-1"],
        remaining_budget=3,
    )

    assert config["run_name"] == "adaptive_research_session"
    assert config["metadata"]["research_session_id"] == "session-1"
    assert config["metadata"]["dataset_id"] == "dataset-1"
    assert "Private objective contents" not in repr(config)
    assert len(config["metadata"]["objective_sha256"]) == 64


def test_child_trace_config_preserves_callbacks_and_merges_metadata() -> None:
    callbacks = [object()]
    parent = {"callbacks": callbacks, "tags": ["root"], "metadata": {"session": "s"}}
    child = child_trace_config(
        parent,
        run_name="interpretation",
        tags=["model"],
        metadata={"iteration": 2},
    )

    assert child is not parent
    assert child["callbacks"] is callbacks
    assert child["run_name"] == "interpretation"
    assert child["tags"] == ["root", "model"]
    assert child["metadata"] == {"session": "s", "iteration": 2}
    assert parent["metadata"] == {"session": "s"}


def test_runnable_receives_trace_config_without_retry_or_swallowed_error() -> None:
    class FakeRunnable:
        def __init__(self) -> None:
            self.calls = []

        def invoke(self, value, config=None):
            self.calls.append((value, config))
            return "ok"

    runnable = FakeRunnable()
    config = {"run_name": "child"}
    assert invoke_runnable(runnable, {"input": 1}, config=config) == "ok"
    assert runnable.calls == [({"input": 1}, config)]


def test_runnable_without_config_parameter_keeps_legacy_fake_contract() -> None:
    class LegacyFake:
        def __init__(self) -> None:
            self.calls = []

        def invoke(self, value):
            self.calls.append(value)
            return value

    runnable = LegacyFake()
    assert invoke_runnable(runnable, "input", config={"run_name": "ignored"}) == "input"
    assert runnable.calls == ["input"]
