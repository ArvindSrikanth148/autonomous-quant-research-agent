from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from quant_agent.research.demo_frontend import _DEMO_RUN_LOCK, _verified_timing, refresh_demo_job, start_demo_job


ROOT = Path(__file__).resolve().parents[2]


def test_background_job_reports_real_success_and_failure_states() -> None:
    verified_run = {
        "directory": "session-dir",
        "session": {"lifecycle_status": "stopped"},
        "verification": {"all_checks_passed": True},
    }

    def successful_runner(*, progress_callback):
        progress_callback("[SIMULATED LLM1] Experiment proposal 2 completed.")
        progress_callback("[QUESTION] Is the observed association unusual?")
        progress_callback("[COMPILED] 2 operations")
        progress_callback("[FRONTEND] Independent verification started")
        return verified_run

    success = start_demo_job(runner=successful_runner)
    assert success["future"].result(timeout=10) == verified_run
    refresh_demo_job(success)
    assert success["status"] == "SUCCEEDED"
    assert success["experiment_number"] == 2
    assert success["question"] == "Is the observed association unusual?"
    assert success["stage"] == "Research and verification complete"

    def failed_runner(*, progress_callback):
        raise RuntimeError("controlled failure")

    failure = start_demo_job(runner=failed_runner)
    with pytest.raises(RuntimeError, match="controlled failure"):
        failure["future"].result(timeout=10)
    refresh_demo_job(failure)
    assert failure["status"] == "FAILED"
    assert "controlled failure" in failure["error"]

    recovered = start_demo_job(runner=lambda **_: verified_run)
    assert recovered["future"].result(timeout=10) == verified_run
    refresh_demo_job(recovered)
    assert recovered["status"] == "SUCCEEDED"

    first_session = start_demo_job(runner=lambda **_: verified_run)
    second_session = start_demo_job(runner=lambda **_: verified_run)
    assert first_session is not second_session
    assert first_session["events"] is not second_session["events"]
    assert first_session["future"].result(timeout=10) is verified_run
    assert second_session["future"].result(timeout=10) is verified_run
    refresh_demo_job(first_session)
    refresh_demo_job(second_session)
    assert first_session["status"] == second_session["status"] == "SUCCEEDED"


def test_missing_or_invalid_persisted_timing_is_unavailable() -> None:
    assert _verified_timing({}, "end_to_end") is None
    assert _verified_timing({"frontend_timing_seconds": {"end_to_end": "0"}}, "end_to_end") is None
    assert _verified_timing({"frontend_timing_seconds": {"end_to_end": float("nan")}}, "end_to_end") is None
    assert _verified_timing({"frontend_timing_seconds": {"end_to_end": 1.25}}, "end_to_end") == 1.25


def test_light_theme_and_frontend_strings_are_utf8_clean() -> None:
    settings = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert settings["theme"]["base"] == "light"
    source = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert not any(marker in source for marker in ("Ã", "Â", "â€", "\ufffd"))


def test_streamlit_navigation_and_actual_background_execution() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=420)
    app.run()
    assert not app.exception
    assert any("Adaptive Quantitative Research Agent" in item.value for item in app.title)
    assert any("Start Research Demonstration" in button.label for button in app.button)
    pages = [
        "Research Overview",
        "Research Journey",
        "Agent Architecture",
        "Scientific Results",
        "Technical Inspector",
    ]
    assert app.sidebar.radio[0].options == pages

    start = next(button for button in app.button if button.label == "Start Research Demonstration")
    start.click().run()
    assert not app.exception
    job = app.session_state["demo_job"]
    future = job["future"]
    assert not future.done()

    # A page rerun must leave the session-owned worker running and must not submit another job.
    app.sidebar.radio[0].set_value("Agent Architecture").run()
    assert app.sidebar.radio[0].value == "Agent Architecture"
    assert app.session_state["demo_job"]["future"] is future
    clear_button = next(button for button in app.sidebar.button if button.label == "Clear completed session")
    assert clear_button.disabled
    app.sidebar.radio[0].set_value("Technical Inspector").run()
    assert app.session_state["demo_job"]["future"] is future
    assert not app.exception

    future.result(timeout=420)
    app.sidebar.radio[0].set_value("Research Overview").run()
    assert not app.exception
    run_path = Path(app.session_state["active_run"])
    session = json.loads((run_path / "session.json").read_text(encoding="utf-8"))
    boundary = json.loads((run_path / "demo_model_boundary.json").read_text(encoding="utf-8"))
    verification = json.loads((run_path / "independent_verification.json").read_text(encoding="utf-8"))
    assert len(session["experiments"]) == 4
    assert all(experiment["execution_status"] == "succeeded" for experiment in session["experiments"])
    assert len(boundary) == 13
    assert sum(len(item.get("operational_correction_events", [])) for item in session["experiments"]) == 0
    trace = json.loads((run_path / "trace.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_path / "manifest.json").read_text(encoding="utf-8"))
    assert sum(len(item.get("operational_correction_events", [])) for item in trace["planning_traces"]) == 1
    assert len(session["evidence"]) == 4
    assert len(session["scientific_interpretations"]) == 4
    assert sum(item.get("origin") == "interpretation" for item in session["decisions"]) == 4
    assert len(session["decisions"]) == 5
    assert session["remaining_execution_budget"] == 1
    assert session["stopping_reason"] == "interpreter selected stop"
    assert verification["all_checks_passed"] is True
    assert len(verification["checks"]) == 20
    assert set(manifest["frontend_timing_seconds"]) == {
        "research_execution",
        "independent_verification",
        "end_to_end",
    }
    assert manifest["frontend_timing_seconds"]["end_to_end"] > 0
    assert job["status"] == "SUCCEEDED"
    assert job["stage"] == "Research and verification complete"
    assert not _DEMO_RUN_LOCK.locked()
    assert any("Research job: succeeded" in item.value for item in app.sidebar.caption)
    clear_button = next(button for button in app.sidebar.button if button.label == "Clear completed session")
    assert not clear_button.disabled
    assert app.session_state["demo_job"]["run"]["runtime_seconds"] > 0
    assert app.session_state["demo_job"]["run"]["research_runtime_seconds"] > 0
    assert app.session_state["demo_job"]["run"]["verification_runtime_seconds"] > 0

    for destination in pages[1:]:
        app.sidebar.radio[0].set_value(destination).run()
        assert not app.exception, destination
        assert any("Research job: succeeded" in item.value for item in app.sidebar.caption)
        if destination == "Research Journey":
            assert any("Initial momentum association" in item.value for item in app.markdown)
            assert any("Current experiment hypothesis" in item.value for item in app.markdown)
            assert any("mean daily momentum IC differs from the short-term reversal IC" in item.value for item in app.markdown)
    app.sidebar.radio[0].set_value("Scientific Results").run()
    assert any("Scientific Results" in item.value for item in app.title)
    assert any(metric.label == "Mean Pearson IC" and metric.value == "0.1134" for metric in app.metric)
    assert any("Download sanitized report bundle" in button.label for button in app.get("download_button"))
    app.sidebar.radio[0].set_value("Technical Inspector").run()
    app.selectbox[0].set_value("Research memory").run()
    assert any("Initial lifecycle decisions" in item.label for item in app.metric)
    assert any("Interpretation strategy decisions" in item.label for item in app.metric)
    app.selectbox[0].set_value("Logs and exports").run()
    assert any("Download sanitized report bundle" in button.label for button in app.get("download_button"))
    app.selectbox[0].set_value("Model interactions").run()
    assert any("LLM1B operational correction" in item.label for item in app.expander)
