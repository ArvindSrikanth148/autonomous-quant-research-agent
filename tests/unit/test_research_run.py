from __future__ import annotations

import json
from datetime import UTC, datetime

from quant_agent.research import run
from quant_agent.schemas.research_records import DatasetReference, ResearchSessionRecord


def test_cli_replay_uses_saved_decisions_and_never_creates_a_model(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "demo_panel.csv"
    dataset.write_bytes((run.Path.cwd() / "data/demo_panel.csv").read_bytes())
    metadata = run.Path.cwd().joinpath("data/demo_panel.metadata.json").read_text(encoding="utf-8")
    dataset.with_name("demo_panel.metadata.json").write_text(metadata, encoding="utf-8")
    _, details, _ = run._load_dataset(dataset)
    now = datetime.now(UTC)
    session = ResearchSessionRecord(
        research_session_id="replay-preflight-session",
        objective="Review the saved synthetic research session.",
        dataset_references=[
            DatasetReference(
                dataset_id=details["dataset_id"],
                quality_assessment_status="not_assessed",
                quality_findings=[],
                provenance_status="verified",
            )
        ],
        assumptions=[],
        uncertainties=[],
        limitations=["Synthetic data does not establish real-market behavior."],
        unresolved_questions=[],
        remaining_execution_budget=1,
        stopping_conditions=["Stop after one experiment."],
        created_at=now,
        updated_at=now,
    )
    saved_session = tmp_path / "session.json"
    saved_session.write_text(json.dumps(session.model_dump(mode="json")), encoding="utf-8")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("offline replay must not instantiate a provider")

    monkeypatch.setattr(run, "create_chat_model", fail_if_called)
    status = run.main(
        [
            "--mode",
            "replay",
            "--dataset",
            str(dataset),
            "--session-file",
            str(saved_session),
            "--output-dir",
            str(tmp_path / "replayed"),
        ]
    )

    captured = capsys.readouterr()
    assert status == 0
    assert "[REPLAY MODE]" in captured.out
    assert "No live LLM inference" in captured.out
    report = (tmp_path / "replayed/report.md").read_text(encoding="utf-8")
    assert "offline replay" in report
    assert json.loads((tmp_path / "replayed/manifest.json").read_text())["inference_attempts"] == 0


def test_graph_builder_does_not_compile_an_already_compiled_graph(monkeypatch):
    from quant_agent.research import adaptive_research_graph

    class CompiledGraph:
        def compile(self, **kwargs):
            raise AssertionError("build_adaptive_research_graph already compiles the graph")

    compiled = CompiledGraph()
    monkeypatch.setattr(
        adaptive_research_graph,
        "build_adaptive_research_graph",
        lambda *args, **kwargs: compiled,
    )

    assert run._build_graph(object(), object(), object()) is compiled


def test_live_mode_disables_hosted_tracing(monkeypatch):
    for name in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING"):
        monkeypatch.setenv(name, "true")
    run._disable_hosted_tracing()
    assert all(
        __import__("os").environ[name] == "false"
        for name in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING")
    )
