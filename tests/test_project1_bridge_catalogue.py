
"""Comprehensive tests for the Project 1 JSON bridge.

Expected bridge:
    vendor/project1_engine/src/project1_bridge.py

Run from the Project 2 repository root:
    python -m pytest -q tests/test_project1_bridge_all_operations.py
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest


def _find_project1_root() -> Path:
    """Find Project 1's root directory."""
    project2_root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []

    configured = os.environ.get("PROJECT1_ROOT")
    if configured:
        candidates.append(Path(configured).expanduser().resolve())

    candidates.extend(
        [
            project2_root / "vendor" / "project1_engine",
            project2_root,
            project2_root.parent / "project1",
            project2_root.parent / "Project1",
            project2_root.parent / "project-1",
            project2_root.parent / "Project 1",
        ]
    )

    seen: set[Path] = set()

    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)

        if (candidate / "project1_bridge.py").is_file():
            return candidate

        if (candidate / "src" / "project1_bridge.py").is_file():
            return candidate

    checked = "\n".join(f"  - {path}" for path in seen)
    raise RuntimeError(
        "Could not locate project1_bridge.py. Set PROJECT1_ROOT to "
        "vendor/project1_engine.\nSearched:\n" + checked
    )


PROJECT1_ROOT = _find_project1_root()

BRIDGE_PATH = (
    PROJECT1_ROOT / "project1_bridge.py"
    if (PROJECT1_ROOT / "project1_bridge.py").is_file()
    else PROJECT1_ROOT / "src" / "project1_bridge.py"
)

if not BRIDGE_PATH.is_file():
    raise RuntimeError(f"Project 1 bridge not found: {BRIDGE_PATH}")

# Project 1 uses imports such as src.alpha_evaluation.ic.
if str(PROJECT1_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT1_ROOT))

# Load the bridge by its exact path, including when it lives under src/.
_spec = importlib.util.spec_from_file_location(
    "project1_bridge",
    BRIDGE_PATH,
)

if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Could not load bridge from {BRIDGE_PATH}")

bridge = importlib.util.module_from_spec(_spec)
sys.modules["project1_bridge"] = bridge
_spec.loader.exec_module(bridge)


EXPECTED_OPERATION_COUNT = 61

EXPECTED_OPERATION_IDS = {
    "alpha.cross_sectional_ic",
    "alpha.rank_ic",
    "alpha.future_returns",
    "alpha.summarize_ic",
    "alpha.ic_statistics",
    "inference.test_ic_significance",
    "inference.confidence_interval",
    "inference.hac_standard_error",
    "inference.effective_sample_size",
    "signals.reversal",
    "signals.add_reversal_features",
    "conditional.apply_state_gate",
    "conditional.scale_binary_state",
    "conditional.scale_continuous_state",
    "conditional.scale_clipped_state",
    "conditional.winsorize_state",
    "conditional.standardize_state",
    "conditional.state_ic",
    "conditional.date_state_ic",
    "conditional.summarize_states",
    "conditional.compare_states",
    "conditional.interaction_coefficients",
    "conditional.infer_state_difference",
    "conditional.infer_interaction",
    "decay.forward_returns",
    "decay.ic",
    "decay.cumulative_forward_returns",
    "decay.infer_ic_decay",
    "decay.infer_non_overlapping_ic_decay",
    "falsification.parameter_robustness",
    "falsification.placebo_permutation",
    "falsification.regime_robustness",
    "falsification.subperiod_stability",
    "falsification.universe_robustness",
    "validation.chronological_split",
    "validation.evaluate_oos",
    "portfolio.construct_long_short",
    "portfolio.returns",
    "portfolio.turnover",
    "portfolio.exposure_statistics",
    "costs.transaction_costs",
    "costs.net_returns",
    "costs.break_even_rate",
    "costs.summarize",
    "risk.factor_regression",
    "risk.factor_hac_inference",
    "risk.factor_neutralization",
    "risk.annualized_volatility",
    "risk.max_drawdown",
    "risk.sortino_ratio",
    "risk.market_beta",
    "risk.jensens_alpha",
    "data.clean_market_data",
    "data.build_research_panel",
    "data.apply_corporate_actions",
    "data.build_adjusted_research_panel",
    "features.returns",
    "features.volatility",
    "features.liquidity",
    "features.volume",
    "data.build_nifty50_panel",
}


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """Create a small CSV for testing DataFrame input loading."""
    path = tmp_path / "sample.csv"

    pd.DataFrame(
        {
            "Date": ["2025-01-01", "2025-01-02"],
            "Symbol": ["AAA", "AAA"],
            "signal": [0.1, -0.2],
            "forward_return": [0.02, -0.01],
            "weight": [0.5, -0.5],
            "value": [1.0, 2.0],
            # Required by the corporate-action record adapter.
            "ex_date": ["2025-01-01", "2025-01-02"],
            "cash_amount": [0.0, 0.0],
        }
    ).to_csv(path, index=False)

    return path


def _fake_module(route: Any, handler: Any) -> ModuleType:
    """Build a mock module with the expected handler name."""
    module = ModuleType("fake_project1_module")

    # These mocked handlers accept arbitrary keyword arguments. Expose the
    # DataFrame inputs in their signature so route/signature tests can inspect
    # them consistently.
    handler.__signature__ = inspect.Signature(
        parameters=[
            inspect.Parameter(
                name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            for name in route.dataframe_inputs
        ]
    )

    setattr(module, route.function, handler)
    return module


def _mock_handler_import(
    monkeypatch: pytest.MonkeyPatch,
    route: Any,
    handler: Any,
) -> None:
    """Mock one handler module without interfering with pandas imports."""
    real_import_module = importlib.import_module
    fake_module = _fake_module(route, handler)

    def controlled_import(
        module_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> ModuleType:
        if module_name == route.module:
            return fake_module

        return real_import_module(module_name, *args, **kwargs)

    monkeypatch.setattr(
        bridge.importlib,
        "import_module",
        controlled_import,
    )


def test_catalogue_has_exactly_61_expected_operations() -> None:
    actual = set(bridge.OPERATION_CATALOGUE)

    assert len(bridge.OPERATION_CATALOGUE) == EXPECTED_OPERATION_COUNT
    assert actual == EXPECTED_OPERATION_IDS


def test_every_route_resolves_to_real_project1_function() -> None:
    failures: list[str] = []

    for operation_id, route in bridge.OPERATION_CATALOGUE.items():
        try:
            module = importlib.import_module(route.module)
            function = getattr(module, route.function)

            if not callable(function):
                failures.append(
                    f"{operation_id}: {route.module}.{route.function} "
                    "is not callable"
                )
                continue

            signature = inspect.signature(function)

            for input_name in route.dataframe_inputs:
                if input_name not in signature.parameters:
                    failures.append(
                        f"{operation_id}: DataFrame input {input_name!r} "
                        f"missing from signature {signature}"
                    )

            for input_name in getattr(route, "series_inputs", ()):
                if input_name not in signature.parameters:
                    failures.append(
                        f"{operation_id}: Series input {input_name!r} "
                        f"missing from signature {signature}"
                    )

        except Exception as exc:
            failures.append(
                f"{operation_id}: {route.module}.{route.function}: "
                f"{type(exc).__name__}: {exc}"
            )

    assert not failures, "Invalid routes:\n- " + "\n- ".join(failures)


def test_catalogue_payload_lists_all_operations() -> None:
    payload = bridge._catalogue_payload()

    assert payload["ok"] is True
    assert payload["operation"] == bridge.CATALOGUE_OPERATION
    assert payload["count"] == EXPECTED_OPERATION_COUNT
    assert len(payload["operations"]) == EXPECTED_OPERATION_COUNT

    assert {
        item["operation"] for item in payload["operations"]
    } == EXPECTED_OPERATION_IDS

    for item in payload["operations"]:
        assert item["implementation"]
        assert item["description"]
        assert isinstance(item["inputs"], list)
        assert isinstance(item["parameters"], list)
        assert isinstance(item["side_effect"], bool)


@pytest.mark.parametrize("operation_id", sorted(EXPECTED_OPERATION_IDS))
def test_each_operation_dispatches(
    operation_id: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sample_csv: Path,
) -> None:
    """Test dispatcher plumbing without executing the research calculation."""
    route = bridge.OPERATION_CATALOGUE[operation_id]
    observed: dict[str, Any] = {}

    def fake_handler(**kwargs: Any) -> dict[str, Any]:
        observed.update(kwargs)
        return {
            "handler_called": True,
            "argument_names": sorted(kwargs),
            "dataframe_rows": {
                name: len(value)
                for name, value in kwargs.items()
                if isinstance(value, pd.DataFrame)
            },
        }

    _mock_handler_import(monkeypatch, route, fake_handler)

    # Provide sample artifacts for every declared DataFrame input.
    inputs = {
        name: str(sample_csv)
        for name in route.dataframe_inputs
    }

    # Provide sample artifacts for every declared Series input.
    inputs.update(
        {
            name: str(sample_csv)
            for name in getattr(route, "series_inputs", ())
        }
    )

    # This test checks dispatch plumbing, not Series serialization. Replace
    # the loader with a small Series so the dispatcher can be tested without
    # requiring actual Series artifact files here.
    if getattr(route, "series_inputs", ()):
        monkeypatch.setattr(
            bridge,
            "_load_series_artifact",
            lambda path, input_name: pd.Series(
                [0.01, 0.02],
                index=pd.RangeIndex(2),
                name=input_name,
            ),
        )

    response = bridge.execute_catalogued_operation(
        PROJECT1_ROOT,
        {
            "operation": operation_id,
            "inputs": inputs,
            "params": {},
            "output_dir": str(tmp_path / "outputs"),
        },
    )

    assert response["ok"] is True
    assert response["operation"] == operation_id
    assert response["implementation"] == (
        f"{route.module}.{route.function}"
    )
    assert response["result"]["handler_called"] is True

    for name in route.dataframe_inputs:
        assert name in observed

        # Corporate-action inputs are intentionally converted by the bridge
        # from a DataFrame into attribute-based records for Project 1's handler.
        if operation_id == "data.apply_corporate_actions" and name == "actions":
            assert isinstance(observed[name], list)
            assert len(observed[name]) == 2
            assert all(hasattr(action, "ex_date") for action in observed[name])
            assert all(hasattr(action, "cash_amount") for action in observed[name])
        else:
            assert isinstance(observed[name], pd.DataFrame)
            assert len(observed[name]) == 2

    for name in getattr(route, "series_inputs", ()):
        assert name in observed
        assert isinstance(observed[name], pd.Series)
        assert len(observed[name]) == 2


def test_rejects_unknown_operation() -> None:
    with pytest.raises(ValueError, match="Unsupported operation"):
        bridge.execute_catalogued_operation(
            PROJECT1_ROOT,
            {
                "operation": "os.run_shell",
                "inputs": {},
                "params": {},
            },
        )


def test_inputs_and_params_must_be_objects() -> None:
    invalid_requests = [
        {"operation": "alpha.cross_sectional_ic", "inputs": [], "params": {}},
        {"operation": "alpha.cross_sectional_ic", "inputs": {}, "params": []},
    ]

    for request in invalid_requests:
        with pytest.raises(
            ValueError,
            match="inputs and params must be JSON objects",
        ):
            bridge.execute_catalogued_operation(PROJECT1_ROOT, request)


def test_rejects_duplicate_names_between_inputs_and_params(
    monkeypatch: pytest.MonkeyPatch,
    sample_csv: Path,
) -> None:
    route = bridge.OPERATION_CATALOGUE["alpha.cross_sectional_ic"]

    _mock_handler_import(
        monkeypatch,
        route,
        lambda **kwargs: {"ok": True},
    )

    with pytest.raises(ValueError, match="both inputs and params"):
        bridge.execute_catalogued_operation(
            PROJECT1_ROOT,
            {
                "operation": "alpha.cross_sectional_ic",
                "inputs": {"df": str(sample_csv)},
                "params": {"df": "duplicate"},
            },
        )


def test_dataframe_artifact_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    route = bridge.OPERATION_CATALOGUE["alpha.cross_sectional_ic"]

    _mock_handler_import(
        monkeypatch,
        route,
        lambda **kwargs: {"ok": True},
    )

    base = {
        "operation": "alpha.cross_sectional_ic",
        "params": {},
    }

    with pytest.raises(
        ValueError,
        match="DataFrame inputs must be supplied",
    ):
        bridge.execute_catalogued_operation(
            PROJECT1_ROOT,
            {**base, "inputs": {"df": ""}},
        )

    with pytest.raises(
        FileNotFoundError,
        match="Input artifact not found",
    ):
        bridge.execute_catalogued_operation(
            PROJECT1_ROOT,
            {
                **base,
                "inputs": {"df": str(tmp_path / "missing.csv")},
            },
        )

    unsupported = tmp_path / "sample.txt"
    unsupported.write_text("unsupported", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Unsupported artifact format",
    ):
        bridge.execute_catalogued_operation(
            PROJECT1_ROOT,
            {
                **base,
                "inputs": {"df": str(unsupported)},
            },
        )


def test_dataframe_result_is_saved_as_parquet(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sample_csv: Path,
) -> None:
    pytest.importorskip("pyarrow")

    expected = pd.DataFrame({"score": [0.2, 0.4]})
    route = bridge.OPERATION_CATALOGUE["alpha.cross_sectional_ic"]

    # Only the Project 1 handler module is mocked. The real importer remains
    # available to pandas and pyarrow for Parquet engine discovery.
    _mock_handler_import(
        monkeypatch,
        route,
        lambda **kwargs: expected.copy(),
    )

    response = bridge.execute_catalogued_operation(
        PROJECT1_ROOT,
        {
            "operation": "alpha.cross_sectional_ic",
            "inputs": {"df": str(sample_csv)},
            "params": {},
            "output_dir": str(tmp_path / "outputs"),
        },
    )

    assert response["ok"] is True

    artifact = response["result"]
    assert artifact["format"] == "parquet"
    assert artifact["rows"] == len(expected)
    assert artifact["columns"] == ["score"]

    artifact_path = Path(artifact["artifact_path"])
    assert artifact_path.is_file()

    pd.testing.assert_frame_equal(
        pd.read_parquet(artifact_path),
        expected,
    )


def test_main_routes_catalogue(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = {
        "ok": True,
        "operation": bridge.CATALOGUE_OPERATION,
        "count": EXPECTED_OPERATION_COUNT,
        "operations": [],
    }

    monkeypatch.setattr(
        bridge.json,
        "load",
        lambda _: {"operation": bridge.CATALOGUE_OPERATION},
    )
    monkeypatch.setattr(
        bridge,
        "_catalogue_payload",
        lambda: expected,
    )

    assert bridge.main() == 0
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.parametrize(
    "operation_id",
    [
        bridge.LEGACY_OPERATION,
        bridge.SIGNAL_OPERATION,
        bridge.NORMALIZED_OPERATION,
    ],
)
def test_legacy_ic_operations_remain_wired(
    operation_id: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sentinel = {
        "ok": True,
        "operation": operation_id,
        "legacy_test": True,
    }
    called: list[str] = []

    def fake_handler(
        project_root: Path,
        request: dict[str, Any],
    ) -> dict[str, Any]:
        called.append(request["operation"])
        return sentinel

    monkeypatch.setattr(
        bridge.json,
        "load",
        lambda _: {"operation": operation_id},
    )

    handler_name = {
        bridge.LEGACY_OPERATION: "evaluate_reversal_ic",
        bridge.SIGNAL_OPERATION: "evaluate_signal_ic",
        bridge.NORMALIZED_OPERATION: "evaluate_normalized_dataset_ic",
    }[operation_id]

    monkeypatch.setattr(bridge, handler_name, fake_handler)

    assert bridge.main() == 0
    assert json.loads(capsys.readouterr().out) == sentinel
    assert called == [operation_id]


def test_main_returns_structured_error_for_unknown_operation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        bridge.json,
        "load",
        lambda _: {"operation": "unknown.operation"},
    )

    assert bridge.main() == 1

    output = json.loads(capsys.readouterr().out)
    assert output["ok"] is False
    assert output["error_type"] == "ValueError"
    assert "Unsupported operation" in output["error"]
