"""Isolated adapter for executing approved Project 1 research operations.

Project 1 remains the source of truth for research calculations. This adapter
only transports requests through Project 1's restricted JSON bridge, validates
responses, and optionally materializes returned Parquet artifacts.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

LEGACY_OPERATION = "evaluate_reversal_ic"
NORMALIZED_OPERATION = "evaluate_normalized_dataset_ic"
CATALOGUE_OPERATION = "catalogue"
LEGACY_DATASET_ID = "nifty100_research_panel"
CANONICAL_TIMESTAMP = "timestamp"
CANONICAL_ENTITY = "entity"


class Project1AdapterError(RuntimeError):
    """Raised when Project 1 cannot execute or return a valid result."""


class Project1Adapter:
    """Execute allowlisted Project 1 operations in Project 1's own Python env.

    ``project1_root`` must point to the Project 1 repository root, e.g.
    ``vendor/project1_engine``. The executable bridge is resolved inside that
    repository (``src/project1_bridge.py``), not to Project 2's Python adapter.
    """

    def __init__(
        self,
        project1_root: str | Path | None = None,
        timeout_seconds: int = 180,
        output_dir: str | Path | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        project2_root = Path(__file__).resolve().parents[3]
        vendored_engine_root = (project2_root / "vendor" / "project1_engine").resolve()
        selected_root = project1_root if project1_root is not None else vendored_engine_root
        self.project1_root = Path(selected_root).expanduser().resolve()
        self.timeout_seconds = timeout_seconds
        if not self.project1_root.is_dir():
            raise Project1AdapterError(f"Project 1 repository does not exist: {self.project1_root}")
        windows_python = self.project1_root / ".venv" / "Scripts" / "python.exe"
        unix_python = self.project1_root / ".venv" / "bin" / "python"
        if windows_python.is_file():
            self.python_executable = windows_python
        elif unix_python.is_file():
            self.python_executable = unix_python
        elif self.project1_root == vendored_engine_root:
            self.python_executable = Path(sys.executable).resolve()
        else:
            raise Project1AdapterError(
                "Could not find Project 1's virtual-environment Python at "
                f"{windows_python} or {unix_python}"
            )

        # Prefer a bridge that belongs to the configured Project 1 repository.
        # In this setup, the standalone Project 1 repository may not contain the
        # bridge yet, while Project 2 carries the approved bridge under vendor/.
        bridge_candidates = (
            self.project1_root / "src" / "project1_bridge.py",
            self.project1_root / "project1_bridge.py",
            project2_root / "vendor" / "project1_engine" / "src" / "project1_bridge.py",
        )
        self.bridge_path = next(
            (candidate.resolve() for candidate in bridge_candidates if candidate.is_file()),
            None,
        )
        if self.bridge_path is None:
            expected = "\n".join(str(p) for p in bridge_candidates)
            raise Project1AdapterError(
                f"Project 1 bridge script not found. Checked these locations:\n{expected}"
            )

        # Output artifacts must survive the request's temporary input directory.
        self.output_dir = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else (Path(tempfile.gettempdir()) / "quant_agent_project1_outputs").resolve()
        )

    # ------------------------------------------------------------------
    # Backward-compatible operations
    # ------------------------------------------------------------------
    def evaluate_reversal_ic(
        self,
        dataset_id: str = LEGACY_DATASET_ID,
    ) -> dict[str, Any]:
        """Run the fixed legacy NIFTY 100 reversal IC evaluation."""
        if dataset_id != LEGACY_DATASET_ID:
            raise ValueError(f"Unsupported dataset for {LEGACY_OPERATION}: {dataset_id!r}")
        response = self._run_request({"operation": LEGACY_OPERATION, "dataset_id": dataset_id})
        self._validate_response(
            response,
            expected_operation=LEGACY_OPERATION,
            expected_dataset_id=dataset_id,
            expected_signal="reversal_5d",
            expected_target="forward_return_1d",
        )
        return response

    def evaluate_normalized_dataset_ic(
        self,
        normalized_df: pd.DataFrame,
        *,
        dataset_id: str,
        expression: dict[str, Any],
        signal_name: str,
        target_column: str,
        feature_columns: list[str] | tuple[str, ...],
        timestamp_column: str = CANONICAL_TIMESTAMP,
        entity_column: str | None = CANONICAL_ENTITY,
    ) -> dict[str, Any]:
        """Evaluate a constrained signal expression on a normalized DataFrame."""
        self._validate_normalized_inputs(
            normalized_df,
            dataset_id,
            expression,
            signal_name,
            target_column,
            feature_columns,
            timestamp_column,
            entity_column,
        )
        features = list(feature_columns)
        request_metadata = {
            "dataset_id": dataset_id,
            "timestamp_column": timestamp_column,
            "entity_column": entity_column,
            "target_column": target_column,
            "feature_columns": features,
        }
        with tempfile.TemporaryDirectory(prefix="quant_agent_project1_input_") as temp_dir:
            artifact_path = Path(temp_dir) / "normalized_dataset.parquet"
            try:
                normalized_df.to_parquet(artifact_path, index=False)
            except (ImportError, ValueError) as exc:
                raise Project1AdapterError(
                    "Could not serialize normalized_df to Parquet. Install a Parquet "
                    "engine such as pyarrow in Project 2's environment."
                ) from exc
            request = {
                "operation": NORMALIZED_OPERATION,
                **request_metadata,
                "artifact_path": str(artifact_path.resolve()),
                "expression": expression,
                "signal_name": signal_name.strip(),
            }
            response = self._run_request(request)
        self._validate_response(
            response,
            expected_operation=NORMALIZED_OPERATION,
            expected_dataset_id=dataset_id,
            expected_signal=signal_name.strip(),
            expected_target=target_column,
        )
        return response

    def evaluate_signal_metrics(
        self,
        normalized_df: pd.DataFrame,
        *,
        dataset_id: str,
        expression: dict[str, Any],
        signal_name: str,
        target_column: str,
        feature_columns: list[str] | tuple[str, ...],
        timestamp_column: str = CANONICAL_TIMESTAMP,
        entity_column: str | None = CANONICAL_ENTITY,
    ) -> dict[str, Any]:
        """Backward-compatible execution-layer alias for normalized IC metrics."""
        return self.evaluate_normalized_dataset_ic(
            normalized_df,
            dataset_id=dataset_id,
            expression=expression,
            signal_name=signal_name,
            target_column=target_column,
            feature_columns=feature_columns,
            timestamp_column=timestamp_column,
            entity_column=entity_column,
        )

    # ------------------------------------------------------------------
    # Generic allowlisted bridge interface
    # ------------------------------------------------------------------
    def get_operation_catalogue(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return Project 1's runtime catalogue of approved operation IDs."""
        # ``refresh`` is accepted for callers that may later cache this response;
        # this implementation deliberately queries the running bridge each time.
        del refresh
        response = self._run_request({"operation": CATALOGUE_OPERATION})
        if response.get("operation") != CATALOGUE_OPERATION:
            raise Project1AdapterError("Project 1 returned an invalid catalogue response")
        operations = response.get("operations")
        count = response.get("count")
        if (
            not isinstance(operations, list)
            or not isinstance(count, int)
            or count != len(operations)
        ):
            raise Project1AdapterError(
                "Project 1 catalogue has an invalid operations/count contract"
            )
        ids = [item.get("operation") for item in operations if isinstance(item, dict)]
        if len(ids) != len(operations) or any(
            not isinstance(item, str) or not item for item in ids
        ):
            raise Project1AdapterError("Project 1 catalogue contains an invalid operation entry")
        if len(ids) != len(set(ids)):
            raise Project1AdapterError("Project 1 catalogue contains duplicate operation IDs")
        return response

    def list_operations(self) -> list[dict[str, Any]]:
        """Return the operation metadata entries from Project 1's catalogue."""
        return self.get_operation_catalogue()["operations"]

    def execute_operation(
        self,
        operation: str,
        *,
        inputs: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        output_dir: str | Path | None = None,
        load_artifacts: bool = False,
    ) -> dict[str, Any]:
        """Execute one catalogue-approved operation.

        ``inputs`` contains tabular inputs named by the bridge catalogue. Values
        may be pandas DataFrames, pandas Series, or existing artifact paths. Series
        values are serialized with their index so Project 1 can reconstruct them.
        ``params`` contains ordinary JSON-compatible parameters.
        The bridge itself enforces the trusted operation allowlist and callable
        signature; this method never evaluates generated Python code.

        DataFrame and Series outputs are returned as Parquet artifact descriptors.
        Set ``load_artifacts=True`` to load them into pandas objects.
        """
        if not isinstance(operation, str) or not operation.strip():
            raise ValueError("operation must be a non-empty string")
        if inputs is None:
            inputs = {}
        if params is None:
            params = {}
        if not isinstance(inputs, Mapping) or not isinstance(params, Mapping):
            raise TypeError("inputs and params must be mappings")

        input_mapping = dict(inputs)
        param_mapping = dict(params)
        overlap = set(input_mapping).intersection(param_mapping)
        if overlap:
            raise ValueError(
                f"Input names cannot appear in both inputs and params: {sorted(overlap)}"
            )

        with tempfile.TemporaryDirectory(prefix="quant_agent_project1_inputs_") as temp_dir:
            temp_path = Path(temp_dir)
            artifact_inputs: dict[str, str] = {}
            for name, value in input_mapping.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("DataFrame input names must be non-empty strings")
                if isinstance(value, pd.DataFrame):
                    if value.empty:
                        raise ValueError(f"DataFrame input {name!r} must not be empty")
                    artifact = temp_path / f"{self._safe_filename(name)}.parquet"
                    try:
                        value.to_parquet(artifact, index=False)
                    except (ImportError, ValueError) as exc:
                        raise Project1AdapterError(
                            "Could not serialize DataFrame input to Parquet. Install "
                            "pyarrow or fastparquet in Project 2's environment."
                        ) from exc
                    artifact_inputs[name] = str(artifact.resolve())
                elif isinstance(value, pd.Series):
                    if value.empty:
                        raise ValueError(f"Series input {name!r} must not be empty")
                    artifact = temp_path / f"{self._safe_filename(name)}.parquet"
                    index_frame = value.index.to_frame(index=False)
                    index_frame.columns = [
                        f"__qa_series_index_{i}__" for i in range(index_frame.shape[1])
                    ]
                    index_frame["__qa_series_value__"] = value.reset_index(drop=True).array
                    index_names = [
                        name
                        if name is None or isinstance(name, (str, int, float, bool))
                        else str(name)
                        for name in value.index.names
                    ]
                    index_frame["__qa_series_meta_index_names__"] = json.dumps(
                        index_names,
                        allow_nan=False,
                    )
                    try:
                        index_frame.to_parquet(artifact, index=False)
                    except (ImportError, ValueError) as exc:
                        raise Project1AdapterError(
                            "Could not serialize Series input to Parquet. Install "
                            "pyarrow or fastparquet in Project 2's environment."
                        ) from exc
                    artifact_inputs[name] = str(artifact.resolve())
                elif isinstance(value, (str, Path)):
                    path = Path(value).expanduser().resolve()
                    if not path.is_file():
                        raise FileNotFoundError(f"DataFrame input artifact not found: {path}")
                    if path.suffix.lower() not in {".parquet", ".csv", ".json"}:
                        raise ValueError(
                            f"Unsupported tabular input format {path.suffix!r}; "
                            "use Parquet, CSV, or JSON"
                        )
                    artifact_inputs[name] = str(path)
                else:
                    raise TypeError(
                        f"Input {name!r} must be a pandas DataFrame, pandas Series, "
                        "or artifact path"
                    )

            request: dict[str, Any] = {
                "operation": operation,
                "inputs": artifact_inputs,
                "params": self._json_compatible_mapping(param_mapping),
                "output_dir": str(Path(output_dir).expanduser().resolve())
                if output_dir is not None
                else str(self.output_dir),
            }
            response = self._run_request(request)

        if response.get("operation") != operation:
            raise Project1AdapterError(
                "Project 1 response operation mismatch: "
                f"expected {operation!r}, got {response.get('operation')!r}"
            )
        if "result" not in response:
            raise Project1AdapterError("Project 1 operation response is missing 'result'")
        if load_artifacts:
            response = dict(response)
            response["result"] = self._load_artifact_descriptors(response["result"])
        return response

    # Alias to make call sites read naturally.
    invoke_operation = execute_operation

    # ------------------------------------------------------------------
    # Request, response and input validation helpers
    # ------------------------------------------------------------------
    def _run_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute one bridge request and parse its JSON response."""
        environment = os.environ.copy()
        existing_pythonpath = environment.get("PYTHONPATH", "")
        paths = [str(self.project1_root)]
        if existing_pythonpath:
            paths.append(existing_pythonpath)
        environment["PYTHONPATH"] = os.pathsep.join(paths)
        try:
            completed = subprocess.run(
                [str(self.python_executable), str(self.bridge_path)],
                input=json.dumps(request, allow_nan=False),
                text=True,
                capture_output=True,
                cwd=self.project1_root,
                env=environment,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise Project1AdapterError(
                f"Project 1 operation exceeded the {self.timeout_seconds}-second timeout"
            ) from exc
        except OSError as exc:
            raise Project1AdapterError(f"Could not start Project 1 bridge: {exc}") from exc

        try:
            response = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise Project1AdapterError(
                "Project 1 bridge returned invalid JSON. "
                f"Exit code: {completed.returncode}. stderr: {completed.stderr[-2000:]}"
            ) from exc
        if not isinstance(response, dict):
            raise Project1AdapterError("Project 1 bridge response must be a JSON object")
        if completed.returncode != 0 or response.get("ok") is not True:
            error_type = response.get("error_type", "UnknownError")
            message = response.get("error", "No error details returned")
            raise Project1AdapterError(f"Project 1 operation failed ({error_type}): {message}")
        return response

    @staticmethod
    def _validate_normalized_inputs(
        normalized_df: pd.DataFrame,
        dataset_id: str,
        expression: dict[str, Any],
        signal_name: str,
        target_column: str,
        feature_columns: list[str] | tuple[str, ...],
        timestamp_column: str,
        entity_column: str | None,
    ) -> None:
        if not isinstance(normalized_df, pd.DataFrame):
            raise TypeError("normalized_df must be a pandas DataFrame")
        if normalized_df.empty:
            raise ValueError("normalized_df must not be empty")
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(signal_name, str) or not signal_name.strip():
            raise ValueError("signal_name must be a non-empty string")
        if not isinstance(target_column, str) or not target_column.strip():
            raise ValueError("target_column must be a non-empty string")
        if not isinstance(timestamp_column, str) or not timestamp_column.strip():
            raise ValueError("timestamp_column must be a non-empty string")
        if entity_column is not None and (
            not isinstance(entity_column, str) or not entity_column.strip()
        ):
            raise ValueError("entity_column must be None or a non-empty string")
        if not isinstance(expression, dict):
            raise TypeError("expression must be a dictionary")
        if isinstance(feature_columns, (str, bytes)):
            raise TypeError("feature_columns must be a sequence of column names")
        features = list(feature_columns)
        if not features:
            raise ValueError("feature_columns must not be empty")
        if any(not isinstance(name, str) or not name.strip() for name in features):
            raise ValueError("feature_columns must contain non-empty strings")
        if len(features) != len(set(features)):
            raise ValueError("feature_columns must not contain duplicates")
        if not normalized_df.columns.is_unique:
            raise ValueError("normalized_df must not contain duplicate column names")
        required_columns = {timestamp_column, target_column, *features}
        if entity_column is not None:
            required_columns.add(entity_column)
        missing = required_columns.difference(normalized_df.columns)
        if missing:
            raise ValueError(f"Normalized dataset is missing columns: {sorted(missing)}")
        reserved = {timestamp_column, target_column}
        if entity_column is not None:
            reserved.add(entity_column)
        overlap = set(features).intersection(reserved)
        if overlap:
            raise ValueError(
                f"Features cannot include timestamp, entity, or target columns: {sorted(overlap)}"
            )

    @staticmethod
    def _validate_response(
        response: dict[str, Any],
        *,
        expected_operation: str,
        expected_dataset_id: str,
        expected_signal: str,
        expected_target: str,
    ) -> None:
        """Validate the legacy IC response contract."""
        expected_values = {
            "ok": True,
            "operation": expected_operation,
            "dataset_id": expected_dataset_id,
            "signal": expected_signal,
            "target": expected_target,
        }
        for field, expected in expected_values.items():
            if response.get(field) != expected:
                raise Project1AdapterError(
                    f"Invalid bridge response field {field!r}: expected {expected!r}, "
                    f"got {response.get(field)!r}"
                )
        integer_fields = (
            "rows_loaded",
            "rows_evaluated",
            "symbols",
            "ic_observations",
            "rank_ic_observations",
        )
        for field in integer_fields:
            value = response.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise Project1AdapterError(
                    f"Invalid non-negative integer in response field {field!r}"
                )
        if response["rows_evaluated"] > response["rows_loaded"]:
            raise Project1AdapterError("Evaluated row count cannot exceed row count loaded")
        if response["symbols"] > response["rows_loaded"]:
            raise Project1AdapterError("Entity count cannot exceed row count loaded")
        parsed_dates: dict[str, date] = {}
        for field in ("date_start", "date_end"):
            value = response.get(field)
            if not isinstance(value, str):
                raise Project1AdapterError(f"Missing or invalid date field {field!r}")
            try:
                parsed_dates[field] = date.fromisoformat(value)
            except ValueError as exc:
                raise Project1AdapterError(f"Invalid ISO date in response field {field!r}") from exc
        if parsed_dates["date_start"] > parsed_dates["date_end"]:
            raise Project1AdapterError("Response start date is later than end date")
        for field in ("mean_ic", "mean_rank_ic"):
            value = response.get(field)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise Project1AdapterError(f"Invalid finite numeric response field {field!r}")

    @staticmethod
    def _safe_filename(value: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)
        return cleaned[:100] or "input"

    @staticmethod
    def _json_compatible_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
        try:
            encoded = json.dumps(dict(values), allow_nan=False)
            decoded = json.loads(encoded)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Operation params must contain only finite JSON-compatible values"
            ) from exc
        if not isinstance(decoded, dict):
            raise ValueError("Operation params must serialize to a JSON object")
        return decoded

    @classmethod
    def _load_artifact_descriptors(cls, value: Any) -> Any:
        """Recursively load bridge-created Parquet artifact descriptors."""
        if isinstance(value, dict):
            artifact_format = value.get("format")
            if artifact_format in {"parquet", "series-parquet"}:
                artifact_path_value = value.get("artifact_path")
                if not isinstance(artifact_path_value, str) or not artifact_path_value.strip():
                    raise Project1AdapterError(
                        "Invalid Project 1 output artifact descriptor: "
                        "'artifact_path' must be a non-empty string"
                    )
                artifact_path = Path(artifact_path_value).expanduser().resolve()
                if not artifact_path.is_file():
                    raise Project1AdapterError(
                        f"Project 1 output artifact does not exist: {artifact_path}"
                    )
                try:
                    # Match the adapter's historical object-string behavior under
                    # pandas 3's default future string inference.
                    with pd.option_context("future.infer_string", False):
                        frame = pd.read_parquet(artifact_path)
                    if artifact_format == "parquet":
                        return frame
                    index_columns = value.get("index_columns")
                    index_names = value.get("index_names")
                    value_column = "__qa_series_value__"
                    if (
                        not isinstance(index_columns, list)
                        or not index_columns
                        or any(column not in frame.columns for column in index_columns)
                        or value_column not in frame.columns
                    ):
                        raise Project1AdapterError(
                            f"Invalid Series artifact descriptor: {artifact_path}"
                        )
                    if (
                        not isinstance(index_names, list)
                        or len(index_names) != len(index_columns)
                        or any(
                            name is not None and not isinstance(name, (str, int, float, bool))
                            for name in index_names
                        )
                    ):
                        raise Project1AdapterError(
                            f"Invalid Series artifact descriptor: {artifact_path}"
                        )
                    if len(index_columns) == 1:
                        index = pd.Index(frame[index_columns[0]], name=index_names[0])
                    else:
                        index = pd.MultiIndex.from_frame(frame[index_columns])
                        index = index.set_names(index_names)
                    series = frame[value_column].copy()
                    series.index = index
                    series.name = value.get("series_name")
                    return series
                except Project1AdapterError:
                    raise
                except Exception as exc:
                    raise Project1AdapterError(
                        f"Could not read Project 1 Parquet output: {artifact_path}"
                    ) from exc
            return {key: cls._load_artifact_descriptors(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._load_artifact_descriptors(item) for item in value]
        return value
