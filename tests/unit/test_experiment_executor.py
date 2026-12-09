
import pandas as pd
import pytest

from quant_agent.research.experiment_executor import (
    ExperimentExecutionError,
    ExperimentExecutor,
    make_project1_ic_handler,
)


class FakeProject1Adapter:
    """Test double that records calls without starting Project 1."""

    def __init__(self):
        self.calls = []

    def evaluate_normalized_dataset_ic(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "ok": True,
            "mean_ic": 0.04,
            "mean_rank_ic": 0.06,
            "rows_evaluated": len(kwargs["normalized_df"]),
        }


def test_register_and_execute_handler():
    executor = ExperimentExecutor()
    executor.register("demo", lambda request: {"value": request["value"]})

    result = executor.execute("demo", {"value": 42})

    assert result["value"] == 42
    assert result["experiment_type"] == "demo"
    assert result["ok"] is True


def test_unknown_experiment_type_is_rejected():
    executor = ExperimentExecutor()

    with pytest.raises(ValueError, match="No handler registered"):
        executor.execute("unknown", {})


def test_duplicate_registration_is_rejected():
    executor = ExperimentExecutor()
    handler = lambda request: {"ok": True}
    executor.register("demo", handler)

    with pytest.raises(ValueError, match="already registered"):
        executor.register("demo", handler)


def test_invalid_handler_is_rejected():
    executor = ExperimentExecutor()

    with pytest.raises(TypeError, match="handler must be callable"):
        executor.register("demo", None)


def test_handler_exception_is_wrapped():
    executor = ExperimentExecutor()

    def fail(request):
        raise RuntimeError("simulated failure")

    executor.register("demo", fail)

    with pytest.raises(ExperimentExecutionError, match="simulated failure"):
        executor.execute("demo", {})


def test_handler_must_return_mapping():
    executor = ExperimentExecutor()
    executor.register("demo", lambda request: "not a mapping")

    with pytest.raises(ExperimentExecutionError, match="must return a mapping"):
        executor.execute("demo", {})


def test_unsuccessful_handler_result_is_rejected():
    executor = ExperimentExecutor()
    executor.register("demo", lambda request: {"ok": False})

    with pytest.raises(ExperimentExecutionError, match="unsuccessful result"):
        executor.execute("demo", {})


def test_project1_ic_handler_forwards_request_and_experiment_id():
    adapter = FakeProject1Adapter()
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "entity": ["A", "A"],
            "return_5d": [0.01, -0.02],
            "research_target": [0.03, 0.01],
        }
    )
    expression = {"kind": "feature", "feature": "return_5d"}

    handler = make_project1_ic_handler(
        adapter,
        normalized_df=df,
        dataset_id="toy_dataset",
        expression=expression,
        signal_name="test_signal",
        target_column="research_target",
        feature_columns=["return_5d"],
    )

    executor = ExperimentExecutor()
    executor.register("ic_evaluation", handler)

    result = executor.execute(
        "ic_evaluation",
        {"experiment_id": "exp-001"},
    )

    assert result["experiment_id"] == "exp-001"
    assert result["experiment_type"] == "ic_evaluation"
    assert result["mean_ic"] == 0.04
    assert result["mean_rank_ic"] == 0.06

    assert len(adapter.calls) == 1
    assert adapter.calls[0]["normalized_df"] is df
    assert adapter.calls[0]["expression"] == expression
    assert adapter.calls[0]["target_column"] == "research_target"


def test_project1_handler_rejects_invalid_signal_inputs():
    adapter = FakeProject1Adapter()
    df = pd.DataFrame({"x": [1]})

    with pytest.raises(ValueError, match="signal_name"):
        make_project1_ic_handler(
            adapter,
            normalized_df=df,
            dataset_id="toy_dataset",
            expression={"kind": "feature", "feature": "x"},
            signal_name=" ",
            target_column="target",
            feature_columns=["x"],
        )
