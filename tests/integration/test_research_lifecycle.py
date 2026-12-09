from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from quant_agent.research.experiment_executor import (
    ExecutionContext,
    ExperimentExecutor,
    build_default_executor,
)
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry
from quant_agent.research.research_lifecycle import (
    ResearchExecutionError,
    ResearchLifecycle,
    ResearchLifecycleError,
    ResearchSessionStore,
    transition_experiment_status,
)
from quant_agent.research.research_request_service import (
    PreparedResearchPlan,
    ResearchRequestService,
    _with_idempotency_identity,
    fingerprint_execution_context,
    fingerprint_registry,
)
from quant_agent.schemas.execution import ExperimentPlan, OperationStep
from quant_agent.schemas.research_records import (
    AnalyticalConclusion,
    ArtifactReference,
    DatasetReference,
    EvidenceRecord,
    ExperimentRecord,
    HypothesisRecord,
    ReproducibilityRecord,
    ResearchSessionRecord,
    StoppingRule,
    UncertainExecutionResolution,
)
from quant_agent.schemas.research_knowledge import (
    BlockedExperimentProposal, ResearchKnowledgeUpdate,
)
from quant_agent.schemas.signal import SignalExpression

NOW = datetime.now(UTC)


def _session(*, budget: int = 2, rules: list[StoppingRule] | None = None) -> ResearchSessionRecord:
    return ResearchSessionRecord(
        research_session_id="session-lifecycle",
        objective="Test a fixed signal using a controlled session.",
        dataset_references=[
            DatasetReference(
                dataset_id="demo-panel",
                quality_assessment_status="not_assessed",
                quality_findings=[],
                provenance_status="unknown",
            )
        ],
        hypotheses=[
            HypothesisRecord(
                hypothesis_id="hyp-fixed",
                statement="The feature is associated with the target outcome.",
                status="testing",
            )
        ],
        assumptions=[],
        uncertainties=[],
        limitations=[],
        unresolved_questions=[],
        remaining_execution_budget=budget,
        stopping_conditions=["Stop when budget is exhausted."],
        stopping_rules=rules or [],
        created_at=NOW,
        updated_at=NOW,
    )


def _context() -> ExecutionContext:
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=4),
            "entity": ["A", "A", "B", "B"],
            "feature": [1.0, 2.0, 3.0, 4.0],
            "target": [0.1, 0.2, 0.3, 0.4],
        }
    )
    return ExecutionContext(
        dataset=frame,
        dataset_id="demo-panel",
        feature_columns=["feature"],
        target_column="target",
    )


def _plan(operation: str = "signal.evaluate") -> ExperimentPlan:
    inputs = {}
    if operation == "signal.evaluate":
        inputs["expression"] = SignalExpression(kind="feature", feature="feature").model_dump(
            mode="json"
        )
    return ExperimentPlan(
        name="fixed feature run",
        research_question="Does the fixed feature associate with the target?",
        dataset_id="demo-panel",
        steps=[OperationStep(step_id="run", operation=operation, inputs=inputs)],
    )


def test_session_history_is_versioned_and_uses_compare_and_swap(tmp_path) -> None:
    store = ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts")
    initial = _session()
    store.create(initial)
    updated = initial.model_copy(update={"state_version": 1, "updated_at": NOW})
    store.commit(updated, expected_version=0, event="test_update")
    assert [row["version"] for row in store.history(initial.research_session_id)] == [0, 1]
    with pytest.raises(ResearchLifecycleError, match="version conflict"):
        store.commit(
            initial.model_copy(update={"state_version": 1}), expected_version=0, event="stale"
        )
    assert store.get(initial.research_session_id).state_version == 1


def test_research_knowledge_is_initialized_persisted_and_rejects_unknown_evidence(tmp_path) -> None:
    store = ResearchSessionStore(tmp_path / "knowledge.sqlite", tmp_path / "artifacts")
    lifecycle = ResearchLifecycle(store, build_default_executor())
    created = lifecycle.initialize(_session())
    assert created.research_knowledge.hypotheses[0].hypothesis_id == "hyp-fixed"
    assert created.research_knowledge.hypotheses[0].assessment == "untested"
    blocked = BlockedExperimentProposal(
        proposal_id="blocked-costs", research_question="Can costs be estimated from this dataset?",
        reason="No weights or transaction-cost inputs are present.",
        missing_prerequisites=["portfolio weights"], retry_conditions=["Supply portfolio weights."],
    )
    updated = lifecycle.update_research_knowledge(
        "session-lifecycle", ResearchKnowledgeUpdate(blocked_proposals=[blocked])
    )
    reopened = lifecycle.validate_session("session-lifecycle")
    assert reopened.state_version == updated.state_version
    assert reopened.research_knowledge.blocked_proposals[0].proposal_id == "blocked-costs"
    with pytest.raises(ResearchLifecycleError, match="absent from this session"):
        lifecycle.update_research_knowledge(
            "session-lifecycle", {"findings": [{
                "finding_id": "fabricated", "claim": "A result was measured.",
                "evidence_ids": ["fake-evidence"], "nature": "qualified_interpretation",
            }]},
        )


def test_status_transitions_and_retained_artifact_validation(tmp_path) -> None:
    assert transition_experiment_status("planned", "running") == "running"
    with pytest.raises(ResearchLifecycleError, match="invalid experiment status transition"):
        transition_experiment_status("succeeded", "running")
    store = ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts")
    ref = store.persist_frame(_context().dataset, label="test")
    assert ref.retained is True and ref.content_digest
    (tmp_path / "artifacts" / ref.uri).write_bytes(b"tampered")
    session = _session()
    # A retained artifact in an experiment is validated against its bytes on every commit.
    plan = _plan()
    experiment_data = {
        "experiment_id": "experiment-1",
        "research_session_id": session.research_session_id,
        "objective": "Retained input validation fixture.",
        "hypothesis_ids": ["hyp-fixed"],
        "plan": plan,
        "trusted_operation_ids": ["signal.evaluate"],
        "input_dataset_ids": ["demo-panel"],
        "input_artifacts": [ref],
        "execution_status": "planned",
        "reproducibility": {"status": "partial"},
    }
    from quant_agent.schemas.research_records import ExperimentRecord

    session = session.model_copy(update={"experiments": [ExperimentRecord(**experiment_data)]})
    with pytest.raises(ResearchLifecycleError, match="digest-mismatched"):
        store.create(session)


def test_artifact_audit_is_history_aware_dry_run_and_path_safe(tmp_path) -> None:
    store = ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts")
    session = _session()
    store.create(session)
    retained = store.persist_frame(_context().dataset, label="retained")
    orphan = store.persist_frame(_context().dataset, label="orphan")
    pending = store.artifact_root / ".pending-abandoned.parquet"
    pending.write_bytes(b"incomplete")
    for path in (store.artifact_root / retained.uri, store.artifact_root / orphan.uri, pending):
        os.utime(path, (NOW.timestamp() - 10_000, NOW.timestamp() - 10_000))

    experiment = ExperimentRecord(
        experiment_id="artifact-history-experiment",
        research_session_id=session.research_session_id,
        objective="Retain an input artifact across historical snapshots.",
        hypothesis_ids=["hyp-fixed"],
        plan=_plan(),
        trusted_operation_ids=["signal.evaluate"],
        input_dataset_ids=["demo-panel"],
        input_artifacts=[retained],
        execution_status="planned",
        reproducibility=ReproducibilityRecord(status="partial"),
    )
    with_reference = session.model_copy(
        update={"experiments": [experiment], "state_version": 1, "updated_at": NOW}
    )
    store.commit(with_reference, expected_version=0, event="artifact_retained")
    without_current_reference = with_reference.model_copy(
        update={"experiments": [], "state_version": 2, "updated_at": NOW}
    )
    store.commit(without_current_reference, expected_version=1, event="current_reference_removed")

    with pytest.raises(ResearchLifecycleError, match="escapes the artifact root"):
        store._safe_path("../outside.parquet")

    outside = tmp_path / "outside.parquet"
    outside.write_bytes(b"caller-owned")
    link = store.artifact_root / "outside-link.parquet"
    try:
        link.symlink_to(outside)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"symlink creation is unavailable in this environment: {exc}")
    with pytest.raises(ResearchLifecycleError, match="escapes the artifact root"):
        store._safe_path(link.name)

    dry_run = store.audit_artifacts(delete=False, minimum_age_seconds=1, now=NOW)
    assert dry_run["dry_run"] is True
    assert [item["path"] for item in dry_run["referenced"]] == [retained.uri]
    assert [item["path"] for item in dry_run["unreferenced_artifacts"]] == [orphan.uri]
    assert dry_run["deleted"] == []
    assert (store.artifact_root / orphan.uri).exists()
    assert pending.exists()

    deleted = store.audit_artifacts(delete=True, minimum_age_seconds=1, now=NOW)
    assert set(deleted["deleted"]) == {orphan.uri, pending.name}
    assert (store.artifact_root / retained.uri).exists()
    assert not (store.artifact_root / orphan.uri).exists()
    assert not pending.exists()


def test_artifact_audit_reports_digest_mismatch_and_missing_history_reference(tmp_path) -> None:
    store = ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts")
    session = _session()
    store.create(session)
    mismatched = store.persist_frame(_context().dataset, label="mismatched")
    missing = store.persist_frame(_context().dataset, label="missing")
    experiment = ExperimentRecord(
        experiment_id="artifact-audit-experiment",
        research_session_id=session.research_session_id,
        objective="Audit missing and modified historical artifacts.",
        hypothesis_ids=["hyp-fixed"],
        plan=_plan(),
        trusted_operation_ids=["signal.evaluate"],
        input_dataset_ids=["demo-panel"],
        input_artifacts=[mismatched, missing],
        execution_status="planned",
        reproducibility=ReproducibilityRecord(status="partial"),
    )
    updated = session.model_copy(
        update={"experiments": [experiment], "state_version": 1, "updated_at": NOW}
    )
    store.commit(updated, expected_version=0, event="artifact_refs_recorded")
    (store.artifact_root / mismatched.uri).write_bytes(b"tampered")
    (store.artifact_root / missing.uri).unlink()

    audit = store.audit_artifacts(delete=False, now=NOW)
    assert audit["digest_mismatches"] == [mismatched.uri]
    assert audit["missing_references"] == [missing.uri]


def test_artifact_audit_detects_payload_decode_failure_without_modifying_history(tmp_path) -> None:
    import hashlib

    store = ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts")
    session = _session()
    path = store.artifact_root / "artifact-decode-audit.parquet"
    path.write_bytes(b"not a parquet file")
    reference = ArtifactReference(
        artifact_id="artifact-decode-audit", uri=path.name,
        media_type="application/vnd.apache.parquet",
        content_digest=hashlib.sha256(path.read_bytes()).hexdigest(), retained=True,
    )
    experiment = ExperimentRecord(
        experiment_id="artifact-decode-experiment",
        research_session_id=session.research_session_id,
        objective="Check a digest-valid but undecodable retained payload.",
        hypothesis_ids=["hyp-fixed"], plan=_plan(),
        trusted_operation_ids=["signal.evaluate"], input_dataset_ids=["demo-panel"],
        input_artifacts=[reference], execution_status="planned",
        reproducibility=ReproducibilityRecord(status="partial"),
    )
    initial = session.model_copy(update={"experiments": [experiment]})
    store.create(initial)

    before = store.get(session.research_session_id).model_dump_json()
    audit = store.audit_artifacts(delete=False, now=NOW)
    after = store.get(session.research_session_id).model_dump_json()
    assert any(item["path"] == reference.uri for item in audit["undecodable_payloads"])
    assert audit["missing_references"] == []
    assert audit["digest_mismatches"] == []
    assert before == after


def test_failed_artifact_write_removes_temporary_file(tmp_path, monkeypatch) -> None:
    store = ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts")

    def fail_parquet(_frame, *_args, **_kwargs):
        raise OSError("controlled parquet write failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_parquet)
    with pytest.raises(OSError, match="controlled parquet write failure"):
        store.persist_frame(_context().dataset, label="forced-write-failure")
    assert list(store.artifact_root.iterdir()) == []


def test_artifact_audit_waits_for_an_active_temporary_write(tmp_path, monkeypatch) -> None:
    store = ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts")
    write_started = threading.Event()
    release_write = threading.Event()
    audit_started = threading.Event()
    audit_finished = threading.Event()
    audit_result: dict[str, Any] = {}
    writer_errors: list[Exception] = []

    def blocked_parquet(_frame, path, **_kwargs):
        write_started.set()
        assert release_write.wait(timeout=5)
        Path(path).write_bytes(b"completed parquet payload")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", blocked_parquet)

    def persist() -> None:
        try:
            store.persist_frame(_context().dataset, label="active")
        except Exception as exc:
            writer_errors.append(exc)

    writer = threading.Thread(target=persist)

    def audit() -> None:
        audit_started.set()
        audit_result.update(store.audit_artifacts(delete=True, minimum_age_seconds=0, now=NOW))
        audit_finished.set()

    writer.start()
    assert write_started.wait(timeout=5)
    pending_files = list(store.artifact_root.glob(".pending-*.parquet"))
    assert len(pending_files) == 1
    auditor = threading.Thread(target=audit)
    auditor.start()
    assert audit_started.wait(timeout=5)
    assert not audit_finished.wait(timeout=0.1)
    assert pending_files[0].exists()
    release_write.set()
    writer.join(timeout=5)
    auditor.join(timeout=5)
    assert not writer.is_alive()
    assert not auditor.is_alive()
    assert writer_errors == []
    assert audit_finished.is_set()
    assert audit_result["unreferenced_artifacts"]


def test_artifact_cleanup_lock_prevents_concurrent_reference_commit_race(tmp_path) -> None:
    store = ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts")
    session = _session()
    store.create(session)
    reference = store.persist_frame(_context().dataset, label="concurrent-reference")
    artifact_path = store.artifact_root / reference.uri
    os.utime(artifact_path, (NOW.timestamp() - 10, NOW.timestamp() - 10))
    scan_entered = threading.Event()
    release_scan = threading.Event()
    writer_started = threading.Event()
    writer_finished = threading.Event()
    writer_errors: list[BaseException] = []
    original_safe_path = store._safe_path

    def pause_during_scan(uri: str) -> Path:
        if uri == reference.uri and not scan_entered.is_set():
            scan_entered.set()
            if not release_scan.wait(timeout=5):
                raise TimeoutError("test did not release artifact scan")
        return original_safe_path(uri)

    store._safe_path = pause_during_scan  # type: ignore[method-assign]
    audit_result: dict[str, Any] = {}

    def audit() -> None:
        audit_result.update(store.audit_artifacts(delete=True, minimum_age_seconds=0, now=NOW))

    audit_thread = threading.Thread(target=audit)
    audit_thread.start()
    assert scan_entered.wait(timeout=5)

    experiment = ExperimentRecord(
        experiment_id="concurrent-artifact-reference",
        research_session_id=session.research_session_id,
        objective="Commit a reference while artifact cleanup is scanning history.",
        hypothesis_ids=["hyp-fixed"],
        plan=_plan(),
        trusted_operation_ids=["signal.evaluate"],
        input_dataset_ids=["demo-panel"],
        input_artifacts=[reference],
        execution_status="planned",
        reproducibility=ReproducibilityRecord(status="partial"),
    )
    updated = session.model_copy(
        update={"experiments": [experiment], "state_version": 1, "updated_at": NOW}
    )

    def commit_reference() -> None:
        writer_started.set()
        try:
            store.commit(updated, expected_version=0, event="concurrent_reference")
        except BaseException as exc:
            writer_errors.append(exc)
        finally:
            writer_finished.set()

    writer_thread = threading.Thread(target=commit_reference)
    writer_thread.start()
    assert writer_started.wait(timeout=5)
    try:
        assert not writer_finished.wait(timeout=0.1)
    finally:
        release_scan.set()
    audit_thread.join(timeout=5)
    writer_thread.join(timeout=5)

    assert not audit_thread.is_alive()
    assert not writer_thread.is_alive()
    assert audit_result["deleted"] == [reference.uri]
    assert not artifact_path.exists()
    assert len(writer_errors) == 1
    assert isinstance(writer_errors[0], ResearchLifecycleError)
    assert "missing or digest-mismatched" in str(writer_errors[0])
    assert store.get(session.research_session_id).experiments == []


def test_trusted_execution_persists_artifacts_evidence_and_budget(tmp_path) -> None:
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    lifecycle.initialize(_session(budget=1))
    updated = lifecycle.execute(
        "session-lifecycle",
        _plan(),
        _context(),
        hypothesis_ids=["hyp-fixed"],
        objective="Evaluate the supplied feature expression.",
    )
    experiment = updated.experiments[0]
    evidence = updated.evidence[0]
    assert experiment.execution_status == "succeeded"
    assert experiment.runtime_lineage["run"]["signal"]["trusted"] is True
    assert experiment.runtime_lineage["run"]["signal"]["dataset_fingerprint"]
    assert isinstance(experiment.runtime_compatibility, dict)
    assert experiment.trusted_operation_ids == ["signal.evaluate"]
    assert experiment.input_artifacts[0].retained is True
    assert experiment.output_artifacts[0].retained is True
    assert experiment.reproducibility.status == "partial"
    assert evidence.originating_experiment_id == experiment.experiment_id
    assert evidence.stance == "inconclusive"
    assert updated.hypotheses[0].status == "testing"
    assert updated.remaining_execution_budget == 0
    assert updated.lifecycle_status == "stopped"
    assert updated.stopping_reason == "execution budget exhausted"
    assert [item["version"] for item in lifecycle.history("session-lifecycle")] == [0, 1, 2]
    with pytest.raises(ResearchLifecycleError, match="stopped"):
        lifecycle.execute(
            "session-lifecycle",
            _plan(),
            _context(),
            hypothesis_ids=["hyp-fixed"],
            objective="Second attempt.",
        )


def test_failure_is_recorded_consumes_budget_and_can_be_recovered(tmp_path) -> None:
    registry = OperationRegistry()
    registry.register(
        OperationDefinition(
            "test.fail",
            lambda _context, _inputs: (_ for _ in ()).throw(RuntimeError("controlled failure")),
            output_keys=frozenset({"result"}),
            description="Deterministic test failure.",
        )
    )
    executor = ExperimentExecutor(registry=registry)
    registry.install_on(executor)
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"), executor
    )
    lifecycle.initialize(_session(budget=2, rules=[StoppingRule(kind="max_failures", threshold=1)]))
    with pytest.raises(ResearchExecutionError, match="was recorded") as error:
        lifecycle.execute(
            "session-lifecycle",
            _plan("test.fail"),
            _context(),
            hypothesis_ids=["hyp-fixed"],
            objective="Exercise a controlled executor failure.",
        )
    session = lifecycle.get("session-lifecycle")
    assert session.experiments[0].experiment_id == error.value.experiment_id
    assert session.experiments[0].execution_status == "failed"
    assert session.experiments[0].failure_details
    assert session.evidence[0].stance == "inconclusive"
    assert session.remaining_execution_budget == 1
    assert session.lifecycle_status == "stopped"
    assert "max_failures" in session.stopping_reason


def test_explicit_max_experiments_rule_stops_before_next_execution(tmp_path) -> None:
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    lifecycle.initialize(
        _session(budget=5, rules=[StoppingRule(kind="max_experiments", threshold=1)])
    )
    session = lifecycle.execute(
        "session-lifecycle",
        _plan(),
        _context(),
        hypothesis_ids=["hyp-fixed"],
        objective="Run one experiment.",
    )
    assert session.lifecycle_status == "stopped"
    assert session.stopping_reason == "stopping rule reached: max_experiments=1"
    assert session.remaining_execution_budget == 4
    with pytest.raises(ResearchLifecycleError, match="stopped"):
        lifecycle.execute(
            "session-lifecycle",
            _plan(),
            _context(),
            hypothesis_ids=["hyp-fixed"],
            objective="Forbidden second run.",
        )


@pytest.mark.parametrize(
    ("rule", "prior_status"),
    [
        (StoppingRule(kind="max_experiments", threshold=1), "succeeded"),
        (StoppingRule(kind="max_failures", threshold=1), "failed"),
    ],
)
def test_reached_stopping_rule_is_persisted_before_artifact_or_budget_reservation(
    tmp_path, rule, prior_status
) -> None:
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    session = _session(budget=3, rules=[rule])
    lifecycle.initialize(session)
    prior = ExperimentRecord(
        experiment_id=f"prior-{rule.kind}",
        research_session_id="session-lifecycle",
        objective="A prior experiment reached the configured stopping threshold.",
        hypothesis_ids=["hyp-fixed"],
        plan=_plan(),
        trusted_operation_ids=["signal.evaluate"],
        input_dataset_ids=["demo-panel"],
        execution_status=prior_status,
        started_at=NOW,
        completed_at=NOW,
        failure_details="prior controlled failure" if prior_status == "failed" else None,
        reproducibility=ReproducibilityRecord(status="partial"),
    )
    initial = lifecycle.get("session-lifecycle")
    seeded = initial.model_copy(
        update={"experiments": [prior], "state_version": 1, "updated_at": NOW}
    )
    lifecycle.store.commit(seeded, expected_version=0, event="seed_reached_stopping_rule")

    with pytest.raises(ResearchLifecycleError, match=rule.kind):
        lifecycle.execute(
            "session-lifecycle",
            _plan(),
            _context(),
            hypothesis_ids=["hyp-fixed"],
            objective="This execution must be rejected before side effects.",
        )

    current = lifecycle.get("session-lifecycle")
    assert current.lifecycle_status == "stopped"
    assert rule.kind in current.stopping_reason
    assert len(current.experiments) == 1
    assert current.remaining_execution_budget == 3
    assert list(lifecycle.store.artifact_root.iterdir()) == []


def test_conditionally_skipped_workflow_is_recorded_as_partial(tmp_path) -> None:
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    lifecycle.initialize(_session())
    expression = SignalExpression(kind="feature", feature="feature").model_dump(mode="json")
    plan = ExperimentPlan(
        name="partial workflow",
        research_question="Does the conditional workflow produce its selected output?",
        dataset_id="demo-panel",
        output_steps=["optional"],
        steps=[
            OperationStep(
                step_id="base", operation="signal.evaluate", inputs={"expression": expression}
            ),
            OperationStep(
                step_id="optional",
                operation="signal.evaluate",
                inputs={"expression": expression},
                depends_on=["base"],
                condition={"ref": "base.expression", "operator": "eq", "value": {}},
            ),
        ],
    )
    result = lifecycle.execute(
        "session-lifecycle",
        plan,
        _context(),
        hypothesis_ids=["hyp-fixed"],
        objective="Exercise a plan with a controlled skipped branch.",
    )
    assert result.experiments[0].execution_status == "partial"
    assert result.experiments[0].metrics["step_results"]["optional"]["skipped"] is True


def test_contradictory_evidence_and_conclusions_are_append_only(tmp_path) -> None:
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    lifecycle.initialize(_session())
    session = lifecycle.execute(
        "session-lifecycle",
        _plan(),
        _context(),
        hypothesis_ids=["hyp-fixed"],
        objective="Record observations.",
    )
    experiment_id = session.experiments[0].experiment_id
    contrary = EvidenceRecord(
        evidence_id="evidence-contrary",
        originating_experiment_id=experiment_id,
        hypothesis_ids=["hyp-fixed"],
        evidence_type="observation",
        result={"direction": "negative"},
        stance="contradicts",
        uncertainty=["Synthetic sample only."],
    )
    session = lifecycle.record_evidence("session-lifecycle", contrary)
    conclusion = AnalyticalConclusion(
        conclusion_id="conclusion-first",
        statement="Available observations remain inconclusive.",
        evidence_ids=[session.evidence[0].evidence_id],
        confidence="uncertain",
    )
    session = lifecycle.add_conclusion("session-lifecycle", conclusion)
    assert [item.evidence_id for item in session.evidence] == [
        session.evidence[0].evidence_id,
        "evidence-contrary",
    ]
    assert session.hypotheses[0].contradicting_evidence_ids == ["evidence-contrary"]
    assert session.conclusions == [conclusion]


def test_recover_incomplete_marks_running_attempt_uncertain(tmp_path) -> None:
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    lifecycle.initialize(_session())
    context = _context()
    input_artifact = lifecycle.store.persist_frame(context.dataset, label="input")
    from quant_agent.schemas.research_records import ExperimentRecord, ReproducibilityRecord

    experiment = ExperimentRecord(
        experiment_id="interrupted-exp",
        research_session_id="session-lifecycle",
        objective="Interrupted execution fixture.",
        hypothesis_ids=["hyp-fixed"],
        plan=_plan(),
        trusted_operation_ids=["signal.evaluate"],
        input_dataset_ids=["demo-panel"],
        input_artifacts=[input_artifact],
        execution_status="running",
        started_at=NOW,
        reproducibility=ReproducibilityRecord(status="partial"),
    )
    initial = lifecycle.get("session-lifecycle")
    updated = initial.model_copy(
        update={"experiments": [experiment], "state_version": 1, "updated_at": NOW}
    )
    lifecycle.store.commit(updated, expected_version=0, event="simulate_crash")
    recovered = lifecycle.recover_incomplete("session-lifecycle")
    assert recovered.experiments[0].execution_status == "uncertain"
    assert "process interruption" in recovered.experiments[0].failure_details
    assert "redispatch is prohibited" in recovered.experiments[0].failure_details
    assert recovered.evidence[0].stance == "inconclusive"
    assert recovered.lifecycle_status == "stopped"
    assert recovered.remaining_execution_budget == 2


def test_targeted_recovery_leaves_unrelated_running_experiment_unchanged(tmp_path) -> None:
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    lifecycle.initialize(_session())
    records = [
        ExperimentRecord(
            experiment_id=experiment_id,
            research_session_id="session-lifecycle",
            objective="A concurrent run has an independently tracked experiment identity.",
            hypothesis_ids=["hyp-fixed"],
            plan=_plan(),
            trusted_operation_ids=["signal.evaluate"],
            input_dataset_ids=["demo-panel"],
            execution_status="running",
            started_at=NOW,
            reproducibility=ReproducibilityRecord(status="partial"),
        )
        for experiment_id in ("interrupted-one", "still-running-two")
    ]
    initial = lifecycle.get("session-lifecycle")
    seeded = initial.model_copy(
        update={"experiments": records, "state_version": 1, "updated_at": NOW}
    )
    lifecycle.store.commit(seeded, expected_version=0, event="seed_two_running_experiments")

    recovered = lifecycle.recover_incomplete("session-lifecycle", "interrupted-one")

    statuses = {item.experiment_id: item.execution_status for item in recovered.experiments}
    assert statuses == {"interrupted-one": "uncertain", "still-running-two": "running"}
    assert [item.originating_experiment_id for item in recovered.evidence] == ["interrupted-one"]


def test_operator_resolution_is_append_only_and_does_not_rewrite_uncertain_experiment(
    tmp_path,
) -> None:
    lifecycle = ResearchLifecycle(
        ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
        build_default_executor(),
    )
    lifecycle.initialize(_session())
    input_artifact = lifecycle.store.persist_frame(_context().dataset, label="input")
    experiment = ExperimentRecord(
        experiment_id="uncertain-for-resolution",
        research_session_id="session-lifecycle",
        objective="Retain uncertainty while recording an operator disposition.",
        hypothesis_ids=["hyp-fixed"],
        plan=_plan(),
        trusted_operation_ids=["signal.evaluate"],
        input_dataset_ids=["demo-panel"],
        input_artifacts=[input_artifact],
        execution_status="running",
        started_at=NOW,
        reproducibility=ReproducibilityRecord(status="partial"),
    )
    initial = lifecycle.get("session-lifecycle")
    lifecycle.store.commit(
        initial.model_copy(
            update={
                "experiments": [experiment],
                "remaining_execution_budget": 1,
                "state_version": 1,
                "updated_at": NOW,
            }
        ),
        expected_version=0,
        event="simulate_interrupted_handler",
    )
    uncertain = lifecycle.recover_incomplete(
        "session-lifecycle", experiment_id=experiment.experiment_id
    )
    evidence_id = uncertain.experiments[0].evidence_ids[0]
    resolution = UncertainExecutionResolution(
        resolution_id="resolution-explicit-not-dispatched",
        experiment_id=experiment.experiment_id,
        outcome="confirmed_not_dispatched",
        rationale="Operator verified the isolated handler did not reach its side effect.",
        evidence_ids=[evidence_id],
        resolved_at=NOW,
    )

    resolved = lifecycle.resolve_uncertain_execution("session-lifecycle", resolution)

    assert resolved.experiments[0].execution_status == "uncertain"
    assert resolved.experiments[0].outputs == {}
    assert resolved.execution_resolutions == [resolution]
    assert resolved.lifecycle_status == "active"
    assert resolved.remaining_execution_budget == 1
    with pytest.raises(ResearchLifecycleError, match="already has an explicit resolution"):
        lifecycle.resolve_uncertain_execution("session-lifecycle", resolution)


def test_process_kill_after_handler_side_effect_recovers_uncertain_without_redispatch(
    tmp_path,
) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    module_path = tmp_path / "crash_operation.py"
    marker = tmp_path / "dispatch-marker.txt"
    module_path.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def handler(_context, _inputs):\n"
        "    with Path(os.environ['CRASH_MARKER']).open('a', encoding='utf-8') as stream:\n"
        "        stream.write('dispatched\\n')\n"
        "        stream.flush()\n"
        "        os.fsync(stream.fileno())\n"
        "    return {'result': 'completed-handler-result'}\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        sys.modules.pop("crash_operation", None)
        crash_operation = importlib.import_module("crash_operation")
        definition = OperationDefinition(
            name="test.crash_side_effect",
            handler=crash_operation.handler,
            output_keys=frozenset({"result"}),
            description="Terminates the child process after a durable fake side effect.",
        )
        registry = OperationRegistry()
        registry.register(definition)
        base_executor = ExperimentExecutor(registry=registry)
        registry.install_on(base_executor)
        store = ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts")
        lifecycle = ResearchLifecycle(store, base_executor)
        lifecycle.initialize(_session(budget=2))
        context = _context()
        base_plan = ExperimentPlan(
            experiment_id="75c67ec8-63cb-4d50-a4e3-11b621c175c0",
            name="Crash-boundary handler execution",
            research_question="Does recovery avoid repeating a dispatched side effect?",
            dataset_id="demo-panel",
            steps=[
                OperationStep(
                    step_id="side-effect",
                    operation="test.crash_side_effect",
                    inputs={},
                )
            ],
            output_steps=["side-effect"],
        )
        idempotency_key = "hard-process-kill"
        submitted_plan = _with_idempotency_identity(base_plan, "session-lifecycle", idempotency_key)
        child = f"""
import os
import pandas as pd
from crash_operation import handler
from quant_agent.research.experiment_executor import ExecutionContext, ExperimentExecutor
from quant_agent.research.operation_registry import OperationDefinition, OperationRegistry
from quant_agent.research.research_lifecycle import ResearchLifecycle, ResearchSessionStore
from quant_agent.schemas.execution import ExperimentPlan
class CrashAfterHandlerExecutor(ExperimentExecutor):
    def execute_plan(self, *args, **kwargs):
        result = super().execute_plan(*args, **kwargs)
        assert result.status == 'succeeded'
        os._exit(91)
registry = OperationRegistry()
registry.register(OperationDefinition(
    name='test.crash_side_effect', handler=handler,
    output_keys=frozenset({{'result'}}), description='child crash handler'))
executor = CrashAfterHandlerExecutor(registry=registry)
registry.install_on(executor)
lifecycle = ResearchLifecycle(
    ResearchSessionStore({str(tmp_path / "state.sqlite")!r}, {str(tmp_path / "artifacts")!r}),
    executor)
plan = ExperimentPlan.model_validate_json({json.dumps(submitted_plan.model_dump_json())})
context = ExecutionContext(
    dataset=pd.DataFrame({{'timestamp': pd.date_range('2025-01-01', periods=4),
                          'entity': ['A', 'A', 'B', 'B'], 'feature': [1.0, 2.0, 3.0, 4.0],
                          'target': [0.1, 0.2, 0.3, 0.4]}}),
    dataset_id='demo-panel', feature_columns=['feature'], target_column='target')
lifecycle.execute('session-lifecycle', plan, context,
                  hypothesis_ids=['hyp-fixed'], objective='Crash after handler side effect.')
"""
        child_environment = os.environ.copy()
        module_search = os.pathsep.join(
            [
                str(tmp_path),
                str(repository_root / "src"),
                str(repository_root / "vendor" / "project1_engine"),
            ]
        )
        old_pythonpath = child_environment.get("PYTHONPATH")
        child_environment["PYTHONPATH"] = module_search + (
            os.pathsep + old_pythonpath if old_pythonpath else ""
        )
        child_environment["CRASH_MARKER"] = str(marker)
        terminated = subprocess.run(
            [sys.executable, "-c", child],
            cwd=repository_root,
            env=child_environment,
            capture_output=True,
            text=True,
            check=False,
        )
        assert terminated.returncode == 91, terminated.stderr
        assert marker.read_text(encoding="utf-8") == "dispatched\n"

        # Recreate all application objects after the hard process termination.
        registry_after_restart = OperationRegistry()
        registry_after_restart.register(definition)
        executor_after_restart = ExperimentExecutor(registry=registry_after_restart)
        registry_after_restart.install_on(executor_after_restart)
        restarted_lifecycle = ResearchLifecycle(
            ResearchSessionStore(tmp_path / "state.sqlite", tmp_path / "artifacts"),
            executor_after_restart,
        )
        service = ResearchRequestService(restarted_lifecycle, model=None)
        prepared = PreparedResearchPlan(
            plan=submitted_plan,
            dataset_fingerprint=fingerprint_execution_context(context),
            registry_fingerprint=fingerprint_registry(registry_after_restart),
        )

        recovered = service.execute_prepared_plan(
            "session-lifecycle",
            prepared,
            context,
            hypothesis_ids=["hyp-fixed"],
            objective="Crash after handler side effect.",
            idempotency_key=idempotency_key,
        )
        repeated = service.execute_prepared_plan(
            "session-lifecycle",
            prepared,
            context,
            hypothesis_ids=["hyp-fixed"],
            objective="Crash after handler side effect.",
            idempotency_key=idempotency_key,
        )

        assert recovered.experiments[0].execution_status == "uncertain"
        assert recovered.actions == []
        assert recovered.remaining_execution_budget == 1
        assert recovered.lifecycle_status == "stopped"
        assert repeated.state_version == recovered.state_version
        assert len(repeated.experiments) == 1
        assert marker.read_text(encoding="utf-8") == "dispatched\n"
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("crash_operation", None)
