"""Tests for the Project 1 process adapter."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import project1_bridge
import pytest

from quant_agent.adapters.project1_adapter import (
    LEGACY_DATASET_ID,
    LEGACY_OPERATION,
    NORMALIZED_OPERATION,
    Project1Adapter,
    Project1AdapterError,
)

PROJECT2_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT1_ROOT = PROJECT2_ROOT / "vendor" / "project1_engine"


def _legacy_object_strings(frame: pd.DataFrame) -> pd.DataFrame:
    """Match the adapter's stable pandas 2-compatible string dtype contract."""
    normalized = frame.copy()
    for column in normalized.columns:
        if isinstance(normalized[column].dtype, pd.StringDtype):
            normalized[column] = normalized[column].astype(object)
    if isinstance(normalized.columns.dtype, pd.StringDtype):
        normalized.columns = pd.Index(normalized.columns.tolist(), dtype=object)
    return normalized


def _legacy_object_string_index(index: pd.Index) -> pd.Index:
    """Normalize inferred pandas 3 string indexes while retaining other dtypes."""
    if isinstance(index, pd.MultiIndex):
        levels = [
            pd.Index(level.astype(object), dtype=object, name=level.name)
            if isinstance(level.dtype, pd.StringDtype)
            else level
            for level in index.levels
        ]
        return index.set_levels(levels)
    if isinstance(index.dtype, pd.StringDtype):
        return pd.Index(index.to_numpy(dtype=object), dtype=object, name=index.name)
    return index


def get_project1_root() -> Path:
    """Resolve Project 1's repository root."""
    configured_root = os.environ.get("QUANT_PROJECT1_ROOT")
    return Path(configured_root).resolve() if configured_root else DEFAULT_PROJECT1_ROOT


def valid_response(
    *,
    operation: str = NORMALIZED_OPERATION,
    dataset_id: str = "test_panel",
    signal: str = "test_signal",
    target: str = "research_target",
) -> dict[str, Any]:
    """Build a valid minimal bridge response."""
    return {
        "ok": True,
        "operation": operation,
        "dataset_id": dataset_id,
        "signal": signal,
        "target": target,
        "rows_loaded": 12,
        "rows_evaluated": 10,
        "symbols": 2,
        "date_start": "2025-01-01",
        "date_end": "2025-01-12",
        "ic_observations": 8,
        "rank_ic_observations": 8,
        "mean_ic": 0.12,
        "mean_rank_ic": 0.15,
    }


def make_adapter(tmp_path: Path) -> Project1Adapter:
    """Create an adapter without requiring a real Project 1 installation."""
    adapter = Project1Adapter.__new__(Project1Adapter)
    adapter.project1_root = tmp_path.resolve()
    adapter.timeout_seconds = 30
    adapter.python_executable = tmp_path / "python"
    adapter.bridge_path = tmp_path / "project1_bridge.py"
    return adapter


def make_real_adapter(tmp_path: Path) -> Project1Adapter:
    """Use the vendored engine in this environment or the configured external env."""
    project1_root = get_project1_root()
    python_candidates = (
        project1_root / ".venv" / "Scripts" / "python.exe",
        project1_root / ".venv" / "bin" / "python",
    )
    if not project1_root.is_dir():
        pytest.skip(f"Configured Project 1 environment is unavailable: {project1_root}")
    if project1_root != DEFAULT_PROJECT1_ROOT.resolve() and not any(
        path.is_file() for path in python_candidates
    ):
        pytest.skip(f"Configured Project 1 environment is unavailable: {project1_root}")
    return Project1Adapter(project1_root, output_dir=tmp_path / "bridge_outputs")


def make_normalized_frame() -> pd.DataFrame:
    """Return a small normalized panel."""
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-02",
                ]
            ),
            "entity": ["A", "B", "A", "B"],
            "signal": [0.1, 0.4, 0.2, 0.5],
            "research_target": [0.01, 0.02, 0.03, 0.04],
        }
    )


def install_mock_success(
    monkeypatch: pytest.MonkeyPatch,
    response: dict[str, Any],
    *,
    inspect_request=None,
) -> None:
    """Mock subprocess.run with a successful JSON response."""

    def fake_run(command, **kwargs):
        request = json.loads(kwargs["input"])
        if inspect_request is not None:
            inspect_request(request)
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=json.dumps(response),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)


def test_normalized_evaluation_transfers_parquet_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The adapter passes a temporary Parquet artifact and column contract."""
    adapter = make_adapter(tmp_path)
    frame = make_normalized_frame()
    response = valid_response()

    def inspect_request(request: dict[str, Any]) -> None:
        assert request["operation"] == NORMALIZED_OPERATION
        assert request["dataset_id"] == "test_panel"
        assert request["timestamp_column"] == "timestamp"
        assert request["entity_column"] == "entity"
        assert request["target_column"] == "research_target"
        assert request["feature_columns"] == ["signal"]
        assert request["signal_name"] == "test_signal"
        assert request["expression"] == {
            "kind": "feature",
            "feature": "signal",
        }

        artifact_path = Path(request["artifact_path"])
        assert artifact_path.is_file()
        loaded = pd.read_parquet(artifact_path)
        pd.testing.assert_frame_equal(loaded, frame)

    install_mock_success(
        monkeypatch,
        response,
        inspect_request=inspect_request,
    )

    result = adapter.evaluate_normalized_dataset_ic(
        frame,
        dataset_id="test_panel",
        expression={"kind": "feature", "feature": "signal"},
        signal_name="test_signal",
        target_column="research_target",
        feature_columns=["signal"],
    )

    assert result == response


def test_temporary_artifact_is_removed_after_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The temporary Parquet file is removed when evaluation completes."""
    adapter = make_adapter(tmp_path)
    frame = make_normalized_frame()
    seen_paths: list[Path] = []

    def inspect_request(request: dict[str, Any]) -> None:
        seen_paths.append(Path(request["artifact_path"]))
        assert seen_paths[-1].is_file()

    install_mock_success(
        monkeypatch,
        valid_response(),
        inspect_request=inspect_request,
    )

    adapter.evaluate_normalized_dataset_ic(
        frame,
        dataset_id="test_panel",
        expression={"kind": "feature", "feature": "signal"},
        signal_name="test_signal",
        target_column="research_target",
        feature_columns=["signal"],
    )

    assert len(seen_paths) == 1
    assert not seen_paths[0].exists()


@pytest.mark.parametrize(
    ("kwargs", "error_type", "message"),
    [
        (
            {"dataset_id": ""},
            ValueError,
            "dataset_id",
        ),
        (
            {"signal_name": ""},
            ValueError,
            "signal_name",
        ),
        (
            {"target_column": "missing_target"},
            ValueError,
            "missing columns",
        ),
        (
            {"feature_columns": []},
            ValueError,
            "must not be empty",
        ),
        (
            {"feature_columns": ["signal", "signal"]},
            ValueError,
            "duplicates",
        ),
        (
            {"feature_columns": ["research_target"]},
            ValueError,
            "cannot include timestamp",
        ),
    ],
)
def test_normalized_evaluation_rejects_invalid_arguments(
    tmp_path: Path,
    kwargs: dict[str, Any],
    error_type: type[Exception],
    message: str,
) -> None:
    """Invalid contracts are rejected before starting the subprocess."""
    adapter = make_adapter(tmp_path)
    arguments: dict[str, Any] = {
        "dataset_id": "test_panel",
        "expression": {"kind": "feature", "feature": "signal"},
        "signal_name": "test_signal",
        "target_column": "research_target",
        "feature_columns": ["signal"],
    }
    arguments.update(kwargs)

    with pytest.raises(error_type, match=message):
        adapter.evaluate_normalized_dataset_ic(
            make_normalized_frame(),
            **arguments,
        )


def test_legacy_reversal_operation_remains_supported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The legacy request still uses its original operation and dataset."""
    adapter = make_adapter(tmp_path)
    response = valid_response(
        operation=LEGACY_OPERATION,
        dataset_id=LEGACY_DATASET_ID,
        signal="reversal_5d",
        target="forward_return_1d",
    )

    def inspect_request(request: dict[str, Any]) -> None:
        assert request == {
            "operation": LEGACY_OPERATION,
            "dataset_id": LEGACY_DATASET_ID,
        }

    install_mock_success(
        monkeypatch,
        response,
        inspect_request=inspect_request,
    )

    assert adapter.evaluate_reversal_ic() == response


def test_legacy_operation_rejects_other_dataset(
    tmp_path: Path,
) -> None:
    """The legacy method does not silently pretend to support other datasets."""
    adapter = make_adapter(tmp_path)

    with pytest.raises(ValueError, match="Unsupported dataset"):
        adapter.evaluate_reversal_ic("another_dataset")


def test_invalid_json_response_raises_adapter_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-JSON bridge output is reported as an adapter error."""
    adapter = make_adapter(tmp_path)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="not-json",
            stderr="bridge traceback",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(Project1AdapterError, match="invalid JSON"):
        adapter._run_request({"operation": LEGACY_OPERATION})


def test_bridge_error_response_raises_adapter_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A structured error from the bridge is propagated."""
    adapter = make_adapter(tmp_path)

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout=json.dumps(
                {
                    "ok": False,
                    "error_type": "ValueError",
                    "error": "Unsupported operation",
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(Project1AdapterError, match="Unsupported operation"):
        adapter._run_request({"operation": "bad_operation"})


def test_invalid_response_metrics_are_rejected() -> None:
    """The adapter rejects NaN statistics in a bridge response."""
    response = valid_response()
    response["mean_ic"] = float("nan")

    with pytest.raises(Project1AdapterError, match="finite numeric"):
        Project1Adapter._validate_response(
            response,
            expected_operation=NORMALIZED_OPERATION,
            expected_dataset_id="test_panel",
            expected_signal="test_signal",
            expected_target="research_target",
        )


@pytest.mark.integration
def test_real_project1_legacy_reversal_evaluation() -> None:
    """Run the legacy path against the actual Project 1 environment."""
    project1_root = get_project1_root()
    python_exe = project1_root / ".venv" / "Scripts" / "python.exe"
    dataset_path = project1_root / "data" / "processed" / "nifty100_research_panel.parquet"

    if not python_exe.is_file() or not dataset_path.is_file():
        pytest.skip("Project 1 environment or NIFTY 100 panel is unavailable")

    adapter = Project1Adapter(project1_root)
    response = adapter.evaluate_reversal_ic()

    assert response["ok"] is True
    assert response["operation"] == LEGACY_OPERATION
    assert response["dataset_id"] == LEGACY_DATASET_ID
    assert response["signal"] == "reversal_5d"
    assert response["target"] == "forward_return_1d"
    assert response["rows_loaded"] > 0
    assert response["rows_evaluated"] > 0


def test_generic_signal_metrics_method_delegates_to_verified_ic_operation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The execution layer uses a general name without changing bridge semantics."""
    adapter = make_adapter(tmp_path)
    expected = {"ok": True, "mean_ic": 0.1, "mean_rank_ic": 0.2}
    calls = []

    def fake_evaluate(*args, **kwargs):
        calls.append((args, kwargs))
        return expected

    monkeypatch.setattr(adapter, "evaluate_normalized_dataset_ic", fake_evaluate)
    frame = make_normalized_frame()
    result = adapter.evaluate_signal_metrics(
        frame,
        dataset_id="toy",
        expression={"kind": "feature", "feature": "signal"},
        signal_name="candidate",
        target_column="research_target",
        feature_columns=["signal"],
    )
    assert result is expected
    assert calls[0][0][0] is frame
    assert calls[0][1]["dataset_id"] == "toy"


def test_execute_operation_recursively_loads_nested_dataframe_and_series_artifacts(
    tmp_path: Path,
) -> None:
    """Mixed nested Parquet descriptors load without changing ordinary results."""
    frame = _legacy_object_strings(pd.DataFrame({"entity": ["AAA", "BBB"], "value": [1.0, 2.0]}))
    dataframe_path = tmp_path / "frame.parquet"
    frame.to_parquet(dataframe_path, index=False)

    series_index = pd.MultiIndex.from_tuples(
        [("AAA", "2025-01-01"), ("BBB", "2025-01-02")],
        names=["entity", "timestamp"],
    )
    series_index = _legacy_object_string_index(series_index)
    expected_series = pd.Series(
        [0.12, -0.03],
        index=series_index,
        name="signal",
    )
    series_frame = series_index.to_frame(index=False)
    series_frame.columns = ["__qa_series_index_0__", "__qa_series_index_1__"]
    series_frame["__qa_series_value__"] = expected_series.to_numpy()
    series_path = tmp_path / "series.parquet"
    series_frame.to_parquet(series_path, index=False)

    ordinary_values = {
        "message": "leave unchanged",
        "items": [1, {"format": "ordinary", "artifact_path": "ignore-me"}],
    }

    response = {
        "outer": [
            {
                "frame": {
                    "format": "parquet",
                    "artifact_path": str(dataframe_path),
                },
                "deeper": {
                    "series": [
                        {
                            "format": "series-parquet",
                            "artifact_path": str(series_path),
                            "index_columns": [
                                "__qa_series_index_0__",
                                "__qa_series_index_1__",
                            ],
                            "index_names": ["entity", "timestamp"],
                            "series_name": "signal",
                        }
                    ],
                    "ordinary": ordinary_values,
                },
            }
        ],
    }

    loaded = Project1Adapter._load_artifact_descriptors(response)

    loaded_entry = loaded["outer"][0]
    assert isinstance(loaded_entry["frame"], pd.DataFrame)
    pd.testing.assert_frame_equal(loaded_entry["frame"], frame)
    actual_series = loaded_entry["deeper"]["series"][0]
    assert isinstance(actual_series, pd.Series)
    pd.testing.assert_series_equal(actual_series, expected_series)
    assert loaded_entry["deeper"]["ordinary"] == ordinary_values


@pytest.mark.parametrize(
    "descriptor",
    [
        {"format": "parquet", "artifact_path": "missing-output.parquet"},
        {"format": "series-parquet", "artifact_path": "missing-output.parquet"},
    ],
    ids=["dataframe-output-missing", "series-output-missing"],
)
def test_execute_operation_rejects_missing_output_artifact(
    descriptor: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(tmp_path)
    adapter.output_dir = tmp_path / "outputs"
    monkeypatch.setattr(
        adapter,
        "_run_request",
        lambda request: {
            "ok": True,
            "operation": "alpha.cross_sectional_ic",
            "result": descriptor,
        },
    )

    with pytest.raises(Project1AdapterError, match="output artifact does not exist"):
        adapter.execute_operation(
            "alpha.cross_sectional_ic",
            load_artifacts=True,
        )


def test_execute_operation_wraps_corrupt_output_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(tmp_path)
    adapter.output_dir = tmp_path / "outputs"
    corrupt_path = tmp_path / "corrupt-output.parquet"
    corrupt_path.write_bytes(b"not a parquet file")
    monkeypatch.setattr(
        adapter,
        "_run_request",
        lambda request: {
            "ok": True,
            "operation": "alpha.cross_sectional_ic",
            "result": {"format": "parquet", "artifact_path": str(corrupt_path)},
        },
    )

    with pytest.raises(Project1AdapterError, match="Could not read Project 1 Parquet output"):
        adapter.execute_operation(
            "alpha.cross_sectional_ic",
            load_artifacts=True,
        )


@pytest.mark.parametrize(
    "descriptor",
    [
        {"format": "parquet"},
        {"format": "parquet", "artifact_path": 17},
        {"format": "series-parquet"},
        {"format": "series-parquet", "artifact_path": 17},
    ],
    ids=[
        "dataframe-missing-path",
        "dataframe-nonstring-path",
        "series-missing-path",
        "series-nonstring-path",
    ],
)
def test_execute_operation_rejects_malformed_recognized_output_descriptor(
    descriptor: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(tmp_path)
    adapter.output_dir = tmp_path / "outputs"
    monkeypatch.setattr(
        adapter,
        "_run_request",
        lambda request: {
            "ok": True,
            "operation": "alpha.cross_sectional_ic",
            "result": descriptor,
        },
    )

    with pytest.raises(Project1AdapterError, match="Invalid Project 1 output artifact descriptor"):
        adapter.execute_operation(
            "alpha.cross_sectional_ic",
            load_artifacts=True,
        )


def test_execute_operation_preserves_ordinary_result_dictionaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(tmp_path)
    adapter.output_dir = tmp_path / "outputs"
    ordinary_result = {
        "format": "application-summary",
        "artifact_path": "not-an-artifact-path",
        "metric": 0.25,
    }
    monkeypatch.setattr(
        adapter,
        "_run_request",
        lambda request: {
            "ok": True,
            "operation": "alpha.cross_sectional_ic",
            "result": ordinary_result,
        },
    )

    response = adapter.execute_operation(
        "alpha.cross_sectional_ic",
        load_artifacts=True,
    )

    assert response["result"] == ordinary_result


def test_subprocess_timeout_raises_adapter_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled bridge is reported as a clear adapter error."""
    adapter = make_adapter(tmp_path)

    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=args[0],
            timeout=adapter.timeout_seconds,
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(Project1AdapterError, match="exceeded the"):
        adapter._run_request({"operation": LEGACY_OPERATION})


def test_series_artifact_descriptor_preserves_multiindex(
    tmp_path: Path,
) -> None:
    """A Series artifact restores its values, name, and MultiIndex."""
    index = pd.MultiIndex.from_tuples(
        [("AAA", "2025-01-01"), ("BBB", "2025-01-02")],
        names=["entity", "timestamp"],
    )
    index = _legacy_object_string_index(index)
    expected = pd.Series(
        [0.12, -0.03],
        index=index,
        name="signal",
    )

    artifact_path = tmp_path / "series.parquet"
    frame = index.to_frame(index=False)
    frame.columns = ["__qa_series_index_0__", "__qa_series_index_1__"]
    frame["__qa_series_value__"] = expected.to_numpy()
    frame.to_parquet(artifact_path, index=False)

    descriptor = {
        "format": "series-parquet",
        "artifact_path": str(artifact_path),
        "index_columns": [
            "__qa_series_index_0__",
            "__qa_series_index_1__",
        ],
        "index_names": ["entity", "timestamp"],
        "series_name": "signal",
    }

    actual = Project1Adapter._load_artifact_descriptors(descriptor)

    assert isinstance(actual, pd.Series)
    pd.testing.assert_series_equal(actual, expected)


@pytest.mark.parametrize(
    ("malformation", "expected_error"),
    [
        ("missing-index-columns", "Invalid Series artifact descriptor"),
        ("non-list-index-columns", "Invalid Series artifact descriptor"),
        ("unknown-index-column", "Invalid Series artifact descriptor"),
        ("missing-value-column", "Invalid Series artifact descriptor"),
        ("missing-index-names", "Invalid Series artifact descriptor"),
        ("non-list-index-names", "Invalid Series artifact descriptor"),
        ("invalid-index-name-value", "Invalid Series artifact descriptor"),
        ("mismatched-index-names", "Invalid Series artifact descriptor"),
    ],
)
def test_series_artifact_descriptor_rejects_malformed_metadata(
    malformation: str,
    expected_error: str,
    tmp_path: Path,
) -> None:
    """Reject Series descriptors that violate the bridge's emitted field contract."""
    index_columns = ["__qa_series_index_0__", "__qa_series_index_1__"]
    artifact_frame = pd.DataFrame(
        {
            index_columns[0]: ["AAA", "BBB"],
            index_columns[1]: ["2025-01-01", "2025-01-02"],
            "__qa_series_value__": [0.12, -0.03],
        }
    )
    descriptor: dict[str, Any] = {
        "format": "series-parquet",
        "artifact_path": str(tmp_path / f"{malformation}.parquet"),
        "index_columns": index_columns,
        "index_names": ["entity", "timestamp"],
        "series_name": "signal",
    }

    if malformation == "missing-index-columns":
        descriptor.pop("index_columns")
    elif malformation == "non-list-index-columns":
        descriptor["index_columns"] = index_columns[0]
    elif malformation == "unknown-index-column":
        descriptor["index_columns"] = ["not-an-index-column"]
    elif malformation == "missing-value-column":
        artifact_frame = artifact_frame.drop(columns="__qa_series_value__")
    elif malformation == "missing-index-names":
        descriptor.pop("index_names")
    elif malformation == "non-list-index-names":
        descriptor["index_names"] = "entity,timestamp"
    elif malformation == "invalid-index-name-value":
        descriptor["index_names"] = ["entity", {"name": "timestamp"}]
    elif malformation == "mismatched-index-names":
        descriptor["index_names"] = ["entity"]

    artifact_frame.to_parquet(descriptor["artifact_path"], index=False)

    with pytest.raises(Project1AdapterError, match=expected_error):
        Project1Adapter._load_artifact_descriptors(descriptor)


def test_execute_operation_dataframe_input_round_trips_through_bridge_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The serialized multi-column frame is readable by the real bridge loader."""
    adapter = make_adapter(tmp_path)
    expected = pd.DataFrame(
        {
            "entity": pd.Series(["AAA", "BBB", "AAA"], dtype="object"),
            "timestamp": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
            "signal": pd.Series([0.25, -0.5, 1.25], dtype="float64"),
            "count": pd.Series([2, 4, 6], dtype="int64"),
        }
    )
    expected.columns = pd.Index(expected.columns.tolist(), dtype=object)
    observed: dict[str, Any] = {}

    def fake_request(request: dict[str, Any]) -> dict[str, Any]:
        artifact_path = Path(request["inputs"]["df"])
        assert artifact_path.is_file()
        actual = project1_bridge._load_artifact(str(artifact_path), tmp_path)
        pd.testing.assert_frame_equal(actual, expected)
        observed["path"] = artifact_path
        return {"ok": True, "operation": "alpha.cross_sectional_ic", "result": {}}

    monkeypatch.setattr(adapter, "_run_request", fake_request)

    adapter.execute_operation(
        "alpha.cross_sectional_ic",
        inputs={"df": expected},
        output_dir=tmp_path / "outputs",
    )

    assert observed["path"].suffix == ".parquet"


def test_execute_operation_series_input_round_trips_values_and_multiindex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Series input reconstruction must preserve values and its named MultiIndex."""
    adapter = make_adapter(tmp_path)
    index = pd.MultiIndex.from_tuples(
        [("AAA", pd.Timestamp("2025-01-01")), ("BBB", pd.Timestamp("2025-01-02"))],
        names=["entity", "timestamp"],
    )
    index = _legacy_object_string_index(index)
    expected = pd.Series([0.125, -0.25], index=index, name="original_signal")

    def fake_request(request: dict[str, Any]) -> dict[str, Any]:
        path = request["inputs"]["ic_series"]
        actual = project1_bridge._load_series_artifact(path, "ic_series")
        expected_named_for_bridge = expected.rename("ic_series")
        pd.testing.assert_series_equal(actual, expected_named_for_bridge)
        return {"ok": True, "operation": "alpha.summarize_ic", "result": {}}

    monkeypatch.setattr(adapter, "_run_request", fake_request)

    adapter.execute_operation(
        "alpha.summarize_ic",
        inputs={"ic_series": expected},
        output_dir=tmp_path / "outputs",
    )


@pytest.mark.parametrize("extension", [".parquet", ".csv", ".json"])
def test_execute_operation_existing_tabular_paths_are_loaded_by_bridge(
    extension: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accepted existing paths remain paths and use the bridge's matching reader."""
    adapter = make_adapter(tmp_path)
    expected = pd.DataFrame({"entity": ["AAA", "BBB"], "value": [1.25, -0.5]})
    path = tmp_path / f"input{extension}"
    if extension == ".parquet":
        expected = _legacy_object_strings(expected)
        expected.to_parquet(path, index=False)
    elif extension == ".csv":
        expected.to_csv(path, index=False)
    else:
        expected.to_json(path)

    def fake_request(request: dict[str, Any]) -> dict[str, Any]:
        assert request["inputs"]["df"] == str(path.resolve())
        actual = project1_bridge._load_artifact(request["inputs"]["df"], tmp_path)
        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_dtype=(extension == ".parquet"),
        )
        return {"ok": True, "operation": "alpha.cross_sectional_ic", "result": {}}

    monkeypatch.setattr(adapter, "_run_request", fake_request)

    adapter.execute_operation(
        "alpha.cross_sectional_ic",
        inputs={"df": path},
        output_dir=tmp_path / "outputs",
    )


def test_execute_operation_rejects_invalid_existing_file_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(tmp_path)
    called = False

    def unexpected_request(request: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called = True
        raise AssertionError("bridge must not be invoked for invalid local paths")

    monkeypatch.setattr(adapter, "_run_request", unexpected_request)

    with pytest.raises(FileNotFoundError, match="DataFrame input artifact not found"):
        adapter.execute_operation(
            "alpha.cross_sectional_ic",
            inputs={"df": tmp_path / "missing.parquet"},
            output_dir=tmp_path / "outputs",
        )

    unsupported = tmp_path / "input.xlsx"
    unsupported.write_text("not a tabular bridge format", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported tabular input format.*Parquet, CSV, or JSON"):
        adapter.execute_operation(
            "alpha.cross_sectional_ic",
            inputs={"df": unsupported},
            output_dir=tmp_path / "outputs",
        )
    assert called is False


@pytest.mark.parametrize(
    ("value", "error_type", "message"),
    [
        (pd.DataFrame(), ValueError, "must not be empty"),
        (pd.Series(dtype="float64"), ValueError, "must not be empty"),
        (
            pd.DataFrame([[1, 2]], columns=["duplicate", "duplicate"]),
            Project1AdapterError,
            "Could not serialize DataFrame input to Parquet",
        ),
    ],
    ids=["empty-dataframe", "empty-series", "serialization-error"],
)
def test_execute_operation_rejects_empty_or_unserializable_inputs(
    value: pd.DataFrame | pd.Series,
    error_type: type[Exception],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid local tabular values fail before bridge execution with documented errors."""
    adapter = make_adapter(tmp_path)

    def unexpected_request(request: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("bridge must not be invoked for invalid tabular values")

    monkeypatch.setattr(adapter, "_run_request", unexpected_request)
    with pytest.raises(error_type, match=message):
        adapter.execute_operation(
            "alpha.cross_sectional_ic",
            inputs={"df": value},
            output_dir=tmp_path / "outputs",
        )


@pytest.mark.parametrize("fail_request", [False, True], ids=["success", "bridge-failure"])
def test_execute_operation_removes_temporary_inputs_after_success_or_failure(
    fail_request: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temporary serialized inputs disappear, while caller-owned files remain."""
    adapter = make_adapter(tmp_path)
    source = tmp_path / "caller-owned.csv"
    source.write_text("entity,value\nAAA,1.5\n", encoding="utf-8")
    source_contents = source.read_bytes()
    observed: dict[str, Path] = {}

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        request = json.loads(kwargs["input"])
        artifact = Path(request["inputs"]["df"])
        temporary_dir = artifact.parent
        assert temporary_dir.name.startswith("quant_agent_project1_inputs_")
        assert temporary_dir.is_dir()
        assert artifact.is_file()
        assert request["inputs"]["reference_file"] == str(source.resolve())
        assert source.is_file()
        assert source.read_bytes() == source_contents
        observed["directory"] = temporary_dir
        observed["artifact"] = artifact
        if fail_request:
            response = {
                "ok": False,
                "error_type": "ValueError",
                "error": "synthetic bridge execution failure",
            }
            return subprocess.CompletedProcess(
                args=command,
                returncode=1,
                stdout=json.dumps(response),
                stderr="synthetic bridge traceback",
            )
        response = {
            "ok": True,
            "operation": "alpha.cross_sectional_ic",
            "result": {},
        }
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=json.dumps(response),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    if fail_request:
        with pytest.raises(Project1AdapterError, match="synthetic bridge execution failure"):
            adapter.execute_operation(
                "alpha.cross_sectional_ic",
                inputs={
                    "df": pd.DataFrame({"entity": ["BBB"], "value": [2.5]}),
                    "reference_file": source,
                },
                output_dir=tmp_path / "outputs",
            )
    else:
        adapter.execute_operation(
            "alpha.cross_sectional_ic",
            inputs={
                "df": pd.DataFrame({"entity": ["BBB"], "value": [2.5]}),
                "reference_file": source,
            },
            output_dir=tmp_path / "outputs",
        )

    assert observed["directory"].exists() is False
    assert observed["artifact"].exists() is False
    assert source.is_file()
    assert source.read_bytes() == source_contents


@pytest.mark.parametrize("input_kind", ["dataframe", ".parquet", ".csv", ".json"])
def test_real_bridge_consumes_dataframe_and_supported_existing_files(
    input_kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real bridge execution preserves panel values and applies per-symbol forward returns."""
    adapter = make_real_adapter(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    frame = pd.DataFrame(
        {
            "Date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02"],
            "Symbol": ["AAA", "BBB", "AAA", "BBB"],
            "Close": [100, 200, 110, 180],
        }
    )
    if input_kind == "dataframe":
        source: pd.DataFrame | Path = frame
    else:
        source = tmp_path / f"existing{input_kind}"
        if input_kind == ".parquet":
            frame.to_parquet(source, index=False)
        elif input_kind == ".csv":
            frame.to_csv(source, index=False)
        else:
            frame.to_json(source)

    response = adapter.execute_operation(
        "alpha.future_returns",
        inputs={"df": source},
        params={
            "price_column": "Close",
            "horizon": 1,
            "date_column": "Date",
            "group_column": "Symbol",
        },
        output_dir=tmp_path / "bridge_outputs",
        load_artifacts=True,
    )

    actual = response["result"]
    assert isinstance(actual, pd.DataFrame)
    assert list(actual.columns) == ["Date", "Symbol", "Close", "future_return_1d"]
    assert len(actual) == 4
    assert actual["Symbol"].tolist() == ["AAA", "AAA", "BBB", "BBB"]
    assert actual["Close"].tolist() == [100, 110, 200, 180]
    assert actual["future_return_1d"].iloc[0] == pytest.approx(0.1)
    assert actual["future_return_1d"].iloc[2] == pytest.approx(-0.1)
    assert pd.isna(actual["future_return_1d"].iloc[1])
    assert pd.isna(actual["future_return_1d"].iloc[3])
    if isinstance(source, Path):
        assert source.is_file()


@pytest.mark.parametrize("load_artifacts", [False, True], ids=["descriptor", "loaded"])
def test_real_bridge_output_artifact_persists_after_temporary_input_cleanup(
    load_artifacts: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bridge output survives cleanup of the adapter's temporary DataFrame input."""
    adapter = make_real_adapter(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    original_run = subprocess.run
    observed: dict[str, Path] = {}

    def inspect_and_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        request = json.loads(kwargs["input"])
        observed["input"] = Path(request["inputs"]["df"])
        observed["output_dir"] = Path(request["output_dir"])
        return original_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", inspect_and_run)
    panel = pd.DataFrame(
        {
            "Date": ["2025-01-01", "2025-01-02"],
            "Symbol": ["AAA", "AAA"],
            "Close": [100.0, 110.0],
        }
    )
    expected = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "Symbol": pd.Series(["AAA", "AAA"], dtype="object"),
            "Close": pd.Series([100.0, 110.0], dtype="float64"),
            "future_return_1d": pd.Series([110.0 / 100.0 - 1.0, float("nan")], dtype="float64"),
        }
    )
    expected.columns = pd.Index(expected.columns.tolist(), dtype=object)

    response = adapter.execute_operation(
        "alpha.future_returns",
        inputs={"df": panel},
        params={
            "price_column": "Close",
            "horizon": 1,
            "date_column": "Date",
            "group_column": "Symbol",
        },
        output_dir=tmp_path / "persistent_outputs",
        load_artifacts=load_artifacts,
    )

    assert observed["input"].is_file() is False
    output_dir = observed["output_dir"]
    assert output_dir.is_dir()
    artifacts = list(output_dir.glob("*.parquet"))
    assert len(artifacts) == 1
    assert artifacts[0].is_file()
    if load_artifacts:
        actual = response["result"]
        assert isinstance(actual, pd.DataFrame)
    else:
        descriptor = response["result"]
        assert descriptor["format"] == "parquet"
        assert descriptor["rows"] == len(expected)
        assert descriptor["columns"] == list(expected.columns)
        assert Path(descriptor["artifact_path"]) == artifacts[0]
        # Verify the persisted Parquet representation using the same legacy
        # object-string inference that the adapter guarantees to callers.
        with pd.option_context("future.infer_string", False):
            actual = pd.read_parquet(artifacts[0])
    # Parquet may use microsecond rather than nanosecond datetime resolution;
    # both are valid datetime dtypes for the Date contract.
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    assert pd.api.types.is_datetime64_any_dtype(actual["Date"])
    for column in ("Symbol", "Close", "future_return_1d"):
        assert actual[column].dtype == expected[column].dtype


def test_real_bridge_reconstructs_series_values_and_named_multiindex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The subprocess bridge receives both Series values on their named MultiIndex."""
    adapter = make_real_adapter(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    index = pd.MultiIndex.from_tuples(
        [("AAA", pd.Timestamp("2025-01-01")), ("BBB", pd.Timestamp("2025-01-02"))],
        names=["entity", "timestamp"],
    )
    index = _legacy_object_string_index(index)
    gross = pd.Series([0.01, 0.02], index=index, name="gross")
    turnover = pd.Series([0.5, 0.25], index=index, name="turnover")

    response = adapter.execute_operation(
        "costs.net_returns",
        inputs={"gross_returns": gross, "turnover": turnover},
        params={"cost_rate": 0.01},
        output_dir=tmp_path / "bridge_outputs",
        load_artifacts=True,
    )

    expected = pd.Series([0.005, 0.0175], index=index)
    pd.testing.assert_series_equal(response["result"], expected)
    artifacts = list((tmp_path / "bridge_outputs").glob("*.parquet"))
    assert len(artifacts) == 1
    assert artifacts[0].is_file()


@pytest.mark.parametrize("fail_request", [False, True], ids=["success", "bridge-failure"])
def test_real_subprocess_cleanup_removes_temp_inputs_not_caller_files(
    fail_request: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The actual bridge process can consume its temp input; cleanup preserves caller files."""
    adapter = make_real_adapter(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    source = tmp_path / "caller-owned.csv"
    source.write_text("entity,value\nAAA,1.5\n", encoding="utf-8")
    source_contents = source.read_bytes()
    original_run = subprocess.run
    observed: dict[str, Path] = {}

    def inspect_and_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        request = json.loads(kwargs["input"])
        artifact = Path(request["inputs"]["df"])
        temp_dir = artifact.parent
        assert temp_dir.name.startswith("quant_agent_project1_inputs_")
        assert artifact.is_file()
        assert source.is_file()
        assert source.read_bytes() == source_contents
        observed["directory"] = temp_dir
        observed["artifact"] = artifact
        return original_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", inspect_and_run)
    operation = "unknown.operation" if fail_request else "alpha.future_returns"
    arguments = {
        "inputs": {
            "df": pd.DataFrame(
                {
                    "Date": ["2025-01-01", "2025-01-02"],
                    "Symbol": ["AAA", "AAA"],
                    "Close": [100, 110],
                }
            )
        },
        "output_dir": tmp_path / "bridge_outputs",
    }
    if not fail_request:
        arguments["params"] = {
            "price_column": "Close",
            "horizon": 1,
            "date_column": "Date",
            "group_column": "Symbol",
        }

    if fail_request:
        with pytest.raises(Project1AdapterError, match="Unsupported operation"):
            adapter.execute_operation(operation, **arguments)
    else:
        result = adapter.execute_operation(operation, **arguments)
        assert result["operation"] == operation

    assert observed["directory"].exists() is False
    assert observed["artifact"].exists() is False
    assert source.is_file()
    assert source.read_bytes() == source_contents
