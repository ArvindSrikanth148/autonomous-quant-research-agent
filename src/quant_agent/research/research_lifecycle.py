"""Durable, budgeted lifecycle for validated research sessions.

The service orchestrates only registered executor operations. It stores immutable
JSON snapshots in SQLite and tabular artifacts under a caller-owned local root.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Mapping
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from quant_agent.research.experiment_executor import (
    ExecutionContext,
    ExperimentExecutor,
)
from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.research.plan_validator import validate_plan
from quant_agent.schemas.research_records import (
    AnalyticalConclusion,
    ArtifactReference,
    EvidenceRecord,
    ExperimentRecord,
    ReproducibilityRecord,
    ResearchActionRecord,
    ResearchDecisionRecord,
    ResearchSessionRecord,
    UncertainExecutionResolution,
)


class ResearchLifecycleError(RuntimeError):
    """A lifecycle transition, persistence operation, or execution was rejected."""


class ResearchExecutionError(ResearchLifecycleError):
    """A trusted plan failed after its experiment and budget were durably reserved."""

    def __init__(self, experiment_id: str, message: str) -> None:
        super().__init__(message)
        self.experiment_id = experiment_id


_TERMINAL_EXPERIMENT_STATES = {
    "succeeded",
    "partial",
    "failed",
    "uncertain",
    "skipped",
    "cancelled",
}
_ALLOWED_EXPERIMENT_TRANSITIONS = {
    "planned": {"running", "failed", "skipped", "cancelled"},
    "running": {"succeeded", "partial", "failed", "uncertain"},
    "succeeded": set(),
    "partial": set(),
    "failed": set(),
    "uncertain": set(),
    "skipped": set(),
    "cancelled": set(),
}
_ALLOWED_ACTION_TRANSITIONS = {
    "proposed": {"accepted", "rejected"},
    "accepted": {"submitted", "rejected", "completed", "partial", "failed", "uncertain"},
    "submitted": {"completed", "partial", "failed", "interrupted", "uncertain"},
    "uncertain": {"interrupted", "failed", "completed", "partial"},
    "rejected": set(),
    "completed": set(),
    "partial": set(),
    "failed": set(),
    "interrupted": set(),
}
_ALLOWED_DECISION_TRANSITIONS = {
    "proposed": {"accepted", "rejected"},
    "accepted": set(),
    "rejected": set(),
}


def transition_experiment_status(current: str, new: str) -> str:
    """Validate and return a legal experiment status transition."""
    if new not in _ALLOWED_EXPERIMENT_TRANSITIONS.get(current, set()):
        raise ResearchLifecycleError(f"invalid experiment status transition: {current} -> {new}")
    return new


def transition_action_status(current: str, new: str) -> str:
    """Validate and return a legal graph action transition."""
    if new not in _ALLOWED_ACTION_TRANSITIONS.get(current, set()):
        raise ResearchLifecycleError(f"invalid action status transition: {current} -> {new}")
    return new


def transition_decision_status(current: str, new: str) -> str:
    """Validate and return a legal research decision transition."""
    if new not in _ALLOWED_DECISION_TRANSITIONS.get(current, set()):
        raise ResearchLifecycleError(f"invalid decision status transition: {current} -> {new}")
    return new


class ResearchSessionStore:
    """SQLite snapshot history plus content-checked local artifact files."""

    def __init__(self, database_path: str | Path, artifact_root: str | Path) -> None:
        self.database_path = Path(database_path)
        self.artifact_root = Path(artifact_root).resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS sessions ("
                "session_id TEXT PRIMARY KEY, version INTEGER NOT NULL, snapshot TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS history ("
                "session_id TEXT NOT NULL, version INTEGER NOT NULL, event TEXT NOT NULL, "
                "snapshot TEXT NOT NULL, created_at TEXT NOT NULL, "
                "PRIMARY KEY(session_id, version), "
                "FOREIGN KEY(session_id) REFERENCES sessions(session_id))"
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30, isolation_level=None)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @staticmethod
    def _dump(session: ResearchSessionRecord) -> str:
        return session.model_dump_json()

    def create(self, session: ResearchSessionRecord) -> ResearchSessionRecord:
        if session.state_version != 0:
            raise ResearchLifecycleError("new sessions must start at state_version 0")
        if session.lifecycle_status != "active":
            raise ResearchLifecycleError("new sessions must start active")
        snapshot = self._dump(session)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._validate_artifacts(session)
            connection.execute(
                "INSERT INTO sessions(session_id, version, snapshot) VALUES (?, 0, ?)",
                (session.research_session_id, snapshot),
            )
            connection.execute(
                "INSERT INTO history(session_id, version, event, snapshot, created_at) "
                "VALUES (?, 0, 'initialized', ?, ?)",
                (session.research_session_id, snapshot, _now().isoformat()),
            )
            connection.commit()
        except sqlite3.IntegrityError as exc:
            connection.rollback()
            raise ResearchLifecycleError("research session already exists") from exc
        finally:
            connection.close()
        return session

    def get(self, session_id: str) -> ResearchSessionRecord:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT snapshot FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if row is None:
            raise ResearchLifecycleError(f"unknown research session: {session_id}")
        return ResearchSessionRecord.model_validate_json(row[0])

    def history(self, session_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT version, event, snapshot, created_at FROM history "
                "WHERE session_id = ? ORDER BY version",
                (session_id,),
            ).fetchall()
        if not rows:
            raise ResearchLifecycleError(f"unknown research session: {session_id}")
        return [
            {
                "version": version,
                "event": event,
                "session": ResearchSessionRecord.model_validate_json(snapshot),
                "created_at": created_at,
            }
            for version, event, snapshot, created_at in rows
        ]

    def commit(
        self, session: ResearchSessionRecord, *, expected_version: int, event: str
    ) -> ResearchSessionRecord:
        if not event.strip():
            raise ValueError("history event must be non-empty")
        if session.state_version != expected_version + 1:
            raise ResearchLifecycleError("new state_version must increment exactly once")
        snapshot = self._dump(session)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            # Acquire the write lock before checking files. Artifact cleanup uses
            # the same lock while scanning references and deleting proven orphans.
            self._validate_artifacts(session)
            cursor = connection.execute(
                "UPDATE sessions SET version = ?, snapshot = ? "
                "WHERE session_id = ? AND version = ?",
                (session.state_version, snapshot, session.research_session_id, expected_version),
            )
            if cursor.rowcount != 1:
                raise ResearchLifecycleError("session version conflict; reload before updating")
            connection.execute(
                "INSERT INTO history(session_id, version, event, snapshot, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    session.research_session_id,
                    session.state_version,
                    event,
                    snapshot,
                    _now().isoformat(),
                ),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return session

    def persist_frame(self, frame: pd.DataFrame | pd.Series, *, label: str) -> ArtifactReference:
        artifact_id = f"artifact-{uuid4().hex}"
        relative = Path(f"{artifact_id}.parquet")
        target = self._safe_path(str(relative))
        connection = self._connect()
        try:
            # Cleanup uses this same lock so a slow, active temporary write cannot
            # be mistaken for an abandoned file even with a zero age threshold.
            connection.execute("BEGIN IMMEDIATE")
            fd, temp_name = tempfile.mkstemp(
                prefix=".pending-", suffix=".parquet", dir=self.artifact_root
            )
            os.close(fd)
            temp_path = Path(temp_name)
            try:
                if isinstance(frame, pd.Series):
                    frame.to_frame(name=frame.name or "value").to_parquet(temp_path, index=True)
                    media_type = "application/vnd.apache.parquet; kind=series"
                else:
                    frame.to_parquet(temp_path, index=True)
                    media_type = "application/vnd.apache.parquet"
                digest = _sha256(temp_path)
                os.replace(temp_path, target)
            except Exception:
                temp_path.unlink(missing_ok=True)
                raise
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return ArtifactReference(
            artifact_id=artifact_id,
            uri=relative.as_posix(),
            media_type=media_type,
            content_digest=digest,
            retained=True,
        )

    def _safe_path(self, uri: str) -> Path:
        candidate = Path(uri)
        if candidate.is_absolute():
            raise ResearchLifecycleError("artifact URI must be relative to the artifact root")
        resolved = (self.artifact_root / candidate).resolve()
        if not resolved.is_relative_to(self.artifact_root):
            raise ResearchLifecycleError("artifact URI escapes the artifact root")
        return resolved

    def _validate_artifacts(self, session: ResearchSessionRecord) -> None:
        for experiment in session.experiments:
            for reference in experiment.input_artifacts + experiment.output_artifacts:
                if reference.retained is True:
                    if not reference.uri or not reference.content_digest:
                        raise ResearchLifecycleError(
                            "retained artifacts require URI and content digest"
                        )
                    path = self._safe_path(reference.uri)
                    if not path.is_file() or _sha256(path) != reference.content_digest:
                        raise ResearchLifecycleError(
                            "retained artifact is missing or digest-mismatched: "
                            f"{reference.artifact_id}"
                        )

    def audit_artifacts(
        self,
        *,
        delete: bool = False,
        minimum_age_seconds: float = 86_400,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Audit root-owned artifacts; deletion is opt-in and limited to proven orphans.

        All historical session snapshots are scanned, so an artifact referenced by an older
        append-only version is retained even if absent from the current snapshot. Unknown or
        malformed persisted references abort the audit rather than permitting deletion.
        """
        if isinstance(minimum_age_seconds, bool) or minimum_age_seconds < 0:
            raise ValueError("minimum_age_seconds must be non-negative")
        now = now or _now()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        referenced_uris: dict[str, str] = {}
        connection = self._connect()
        try:
            # Hold the SQLite write lock from reference scan through deletion. Writers
            # acquire the same lock before validating retained files and committing refs.
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute("SELECT snapshot FROM history").fetchall()
            for (snapshot,) in rows:
                session = ResearchSessionRecord.model_validate_json(snapshot)
                for experiment in session.experiments:
                    for reference in experiment.input_artifacts + experiment.output_artifacts:
                        if reference.retained is True:
                            if not reference.uri or not reference.content_digest:
                                raise ResearchLifecycleError(
                                    "cannot audit cleanup: retained artifact reference "
                                    "is incomplete"
                                )
                            uri = self._safe_path(reference.uri).as_posix()
                            existing_digest = referenced_uris.get(uri)
                            if (
                                existing_digest is not None
                                and existing_digest != reference.content_digest
                            ):
                                raise ResearchLifecycleError(
                                    "historical artifact references disagree on content digest"
                                )
                            referenced_uris[uri] = reference.content_digest

            referenced: list[dict[str, Any]] = []
            missing: list[str] = []
            mismatched: list[str] = []
            for uri in sorted(referenced_uris):
                path = Path(uri)
                if not path.is_file():
                    missing.append(path.name)
                    continue
                if _sha256(path) != referenced_uris[uri]:
                    mismatched.append(path.name)
                else:
                    referenced.append({"path": path.name, "deleted": False})

            stale_temporary: list[dict[str, Any]] = []
            unreferenced: list[dict[str, Any]] = []
            deleted: list[str] = []
            for path in self.artifact_root.iterdir():
                if not path.is_file():
                    continue
                resolved = self._safe_path(path.name).as_posix()
                age_seconds = max(0.0, now.timestamp() - path.stat().st_mtime)
                if path.name.startswith(".pending-"):
                    item = {"path": path.name, "age_seconds": age_seconds, "deleted": False}
                    if age_seconds >= minimum_age_seconds:
                        stale_temporary.append(item)
                        if delete:
                            path.unlink()
                            item["deleted"] = True
                            deleted.append(path.name)
                    continue
                if path.suffix.lower() != ".parquet" or resolved in referenced_uris:
                    continue
                item = {"path": path.name, "age_seconds": age_seconds, "deleted": False}
                unreferenced.append(item)
                if delete and age_seconds >= minimum_age_seconds:
                    path.unlink()
                    item["deleted"] = True
                    deleted.append(path.name)

            result = {
                "dry_run": not delete,
                "minimum_age_seconds": minimum_age_seconds,
                "referenced": referenced,
                "missing_references": missing,
                "digest_mismatches": mismatched,
                "stale_temporary_files": stale_temporary,
                "unreferenced_artifacts": unreferenced,
                "deleted": sorted(deleted),
            }
            connection.commit()
            return result
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()


class ResearchLifecycle:
    """State mutation and trusted execution boundary for research sessions."""

    def __init__(self, store: ResearchSessionStore, executor: ExperimentExecutor) -> None:
        self.store = store
        self.executor = executor

    @property
    def operation_registry(self) -> OperationRegistry | None:
        """Return the executor's trusted registry for compatible plan composition.

        The lifecycle remains the execution authority; callers may use this reference to
        discover and preflight proposals against the same registry, but must submit plans
        through ``execute`` rather than invoking executor operations directly.
        """
        return self.executor._operation_registry

    def initialize(self, session: ResearchSessionRecord) -> ResearchSessionRecord:
        return self.store.create(session)

    def get(self, session_id: str) -> ResearchSessionRecord:
        session = self.store.get(session_id)
        self.store._validate_artifacts(session)
        return session

    def validate_session(self, session_id: str) -> ResearchSessionRecord:
        """Revalidate the persisted record graph and all retained local artifacts."""
        session = self.get(session_id)
        validated = ResearchSessionRecord.model_validate(session.model_dump(mode="python"))
        self.store._validate_artifacts(validated)
        return validated

    def history(self, session_id: str) -> list[dict[str, Any]]:
        entries = self.store.history(session_id)
        for entry in entries:
            validated = ResearchSessionRecord.model_validate(
                entry["session"].model_dump(mode="python")
            )
            self.store._validate_artifacts(validated)
        return entries

    def resolve_uncertain_execution(
        self,
        session_id: str,
        resolution: UncertainExecutionResolution,
    ) -> ResearchSessionRecord:
        """Append an operator adjudication without rewriting the uncertain experiment.

        The experiment remains `uncertain`. This action can reactivate a session
        stopped solely for reconciliation, but its consumed budget is never refunded.
        """
        current = self.get(session_id)
        experiment = next(
            (
                item
                for item in current.experiments
                if item.experiment_id == resolution.experiment_id
            ),
            None,
        )
        if experiment is None or experiment.execution_status != "uncertain":
            raise ResearchLifecycleError("resolution requires a persisted uncertain experiment")
        if not set(resolution.evidence_ids).issubset(set(experiment.evidence_ids)):
            raise ResearchLifecycleError(
                "resolution evidence must belong to the uncertain experiment"
            )
        if any(
            item.experiment_id == resolution.experiment_id for item in current.execution_resolutions
        ):
            raise ResearchLifecycleError("uncertain experiment already has an explicit resolution")
        lifecycle_status = current.lifecycle_status
        stopping_reason = current.stopping_reason
        if stopping_reason == "uncertain execution requires explicit reconciliation":
            lifecycle_status = "active"
            stopping_reason = None
        updated = self._replace(
            current,
            execution_resolutions=[*current.execution_resolutions, resolution],
            lifecycle_status=lifecycle_status,
            stopping_reason=stopping_reason,
            uncertainties=[
                *current.uncertainties,
                f"Execution {experiment.experiment_id} adjudicated as "
                f"{resolution.outcome}: {resolution.rationale}",
            ],
        )
        return self._commit(current, updated, "uncertain_execution_resolved")

    def capabilities(self) -> tuple[Any, ...]:
        from quant_agent.research.primitives import list_research_primitives

        return list_research_primitives()

    def ensure_executable(self, session_id: str, hypothesis_ids: list[str]) -> None:
        """Raise the same lifecycle error as execution if this session cannot run a plan."""
        self._ensure_executable(self.get(session_id), hypothesis_ids)

    def record_evidence(self, session_id: str, evidence: EvidenceRecord) -> ResearchSessionRecord:
        current = self.get(session_id)
        if any(item.evidence_id == evidence.evidence_id for item in current.evidence):
            raise ResearchLifecycleError("evidence IDs are append-only and must be unique")
        hypotheses = list(current.hypotheses)
        for index, hypothesis in enumerate(hypotheses):
            if hypothesis.hypothesis_id not in evidence.hypothesis_ids:
                continue
            if evidence.stance == "supports":
                hypotheses[index] = hypothesis.model_copy(
                    update={
                        "supporting_evidence_ids": [
                            *hypothesis.supporting_evidence_ids,
                            evidence.evidence_id,
                        ]
                    }
                )
            elif evidence.stance == "contradicts":
                hypotheses[index] = hypothesis.model_copy(
                    update={
                        "contradicting_evidence_ids": [
                            *hypothesis.contradicting_evidence_ids,
                            evidence.evidence_id,
                        ]
                    }
                )
        updated = self._replace(
            current, hypotheses=hypotheses, evidence=[*current.evidence, evidence]
        )
        return self._commit(current, updated, "evidence_recorded")

    def record_decision_proposal(
        self, session_id: str, decision: ResearchDecisionRecord
    ) -> ResearchSessionRecord:
        """Persist a validated interpretation proposal idempotently before acceptance."""
        current = self.get(session_id)
        if (
            decision.research_session_id != session_id
            or decision.origin != "interpretation"
            or decision.status != "proposed"
            or decision.chosen_action_id is not None
        ):
            raise ResearchLifecycleError("decision proposal has invalid session, origin, or status")
        if not set(decision.evidence_ids).issubset({item.evidence_id for item in current.evidence}):
            raise ResearchLifecycleError("decision cites evidence not present in the session")
        existing = next(
            (item for item in current.decisions if item.decision_id == decision.decision_id), None
        )
        if existing is not None:
            if _decision_content(existing) != _decision_content(decision):
                raise ResearchLifecycleError(
                    "stable decision identity is already bound to different content"
                )
            if existing.status in {"proposed", "accepted"}:
                return current
            raise ResearchLifecycleError("a rejected decision identity cannot be proposed again")
        updated = self._replace(current, decisions=[*current.decisions, decision])
        return self._commit(current, updated, "decision_proposed")

    def accept_decision_action(
        self,
        session_id: str,
        decision: ResearchDecisionRecord,
        action: ResearchActionRecord,
    ) -> ResearchSessionRecord:
        """Append one accepted decision and its chosen action in a single session commit."""
        current = self.get(session_id)
        if decision.status != "accepted" or decision.chosen_action_id != action.action_id:
            raise ResearchLifecycleError("accepted decision must identify its chosen action")
        if action.status != "accepted" or action.decision_id != decision.decision_id:
            raise ResearchLifecycleError("accepted action must link to its accepted decision")
        if (
            decision.research_session_id != session_id
            or action.research_session_id != session_id
            or decision.graph_thread_id != action.graph_thread_id
            or decision.graph_iteration != action.graph_iteration
        ):
            raise ResearchLifecycleError("decision/action session and graph identity must match")
        expected_action_type = "stop" if decision.decision == "stop" else "execute_plan"
        if action.action_type != expected_action_type:
            raise ResearchLifecycleError("action type does not match the accepted decision")

        prior_decision = next(
            (item for item in current.decisions if item.decision_id == decision.decision_id), None
        )
        prior_action = next(
            (item for item in current.actions if item.action_id == action.action_id), None
        )
        if prior_decision is not None or prior_action is not None:
            if prior_decision is None:
                raise ResearchLifecycleError("decision/action identity is partially persisted")
            if _decision_content(prior_decision) != _decision_content(decision):
                raise ResearchLifecycleError(
                    "stable decision identity is already bound to different content"
                )
            if prior_decision.status == "rejected":
                raise ResearchLifecycleError("a rejected decision cannot be accepted")
            if prior_decision.status == "accepted":
                if prior_action is None or _action_content(prior_action) != _action_content(action):
                    raise ResearchLifecycleError(
                        "stable action identity is already bound to different content"
                    )
                return current
            transition_decision_status(prior_decision.status, "accepted")

        if prior_action is not None:
            raise ResearchLifecycleError("action identity exists without an accepted decision")

        known_evidence = {item.evidence_id for item in current.evidence}
        if not set(decision.evidence_ids).issubset(known_evidence):
            raise ResearchLifecycleError("decision cites evidence not present in the session")
        decisions = list(current.decisions)
        if prior_decision is None:
            decisions.append(decision)
        else:
            index = next(
                i for i, item in enumerate(decisions) if item.decision_id == decision.decision_id
            )
            decisions[index] = decision
        updated = self._replace(
            current,
            decisions=decisions,
            actions=[*current.actions, action],
        )
        return self._commit(current, updated, "decision_and_action_accepted")

    def bind_action_plan(
        self,
        session_id: str,
        action_id: str,
        *,
        plan_fingerprint: str,
        idempotency_key: str,
    ) -> ResearchSessionRecord:
        """Bind an accepted execute action to one prepared plan before submission."""
        if not plan_fingerprint or not idempotency_key:
            raise ValueError("plan_fingerprint and idempotency_key must be non-empty")
        current = self.get(session_id)
        index = next(
            (i for i, item in enumerate(current.actions) if item.action_id == action_id), None
        )
        if index is None:
            raise ResearchLifecycleError(f"unknown research action: {action_id}")
        action = current.actions[index]
        if action.action_type != "execute_plan" or action.status != "accepted":
            raise ResearchLifecycleError("only an accepted execute_plan action can bind a plan")
        if action.idempotency_key != idempotency_key:
            raise ResearchLifecycleError("action idempotency key does not match prepared plan")
        if action.plan_fingerprint is not None:
            if action.plan_fingerprint != plan_fingerprint:
                raise ResearchLifecycleError("action is already bound to a different plan")
            return current
        actions = list(current.actions)
        actions[index] = ResearchActionRecord.model_validate(
            action.model_dump(mode="python")
            | {"plan_fingerprint": plan_fingerprint, "updated_at": _now()}
        )
        return self._commit(
            current,
            self._replace(current, actions=actions),
            "research_action_plan_bound",
        )

    def update_action(
        self,
        session_id: str,
        action_id: str,
        new_status: str,
        *,
        experiment_id: str | None = None,
        error: str | None = None,
        recovery_note: str | None = None,
    ) -> ResearchSessionRecord:
        """Transition one action and update its experiment link in one snapshot commit."""
        current = self.get(session_id)
        index = next(
            (i for i, item in enumerate(current.actions) if item.action_id == action_id), None
        )
        if index is None:
            raise ResearchLifecycleError(f"unknown research action: {action_id}")
        action = current.actions[index]
        transition_action_status(action.status, new_status)
        selected_experiment_id = experiment_id or action.experiment_id
        if selected_experiment_id is not None and not any(
            item.experiment_id == selected_experiment_id for item in current.experiments
        ):
            raise ResearchLifecycleError("action cannot link to an unpersisted experiment")
        updated_action = action.model_copy(
            update={
                "status": new_status,
                "experiment_id": selected_experiment_id,
                "updated_at": _now(),
                "error": error,
                "recovery_note": recovery_note,
            }
        )
        actions = list(current.actions)
        actions[index] = updated_action
        updated = self._replace(current, actions=actions)
        return self._commit(current, updated, f"research_action_{new_status}")

    def add_conclusion(
        self, session_id: str, conclusion: AnalyticalConclusion
    ) -> ResearchSessionRecord:
        current = self.get(session_id)
        if any(item.conclusion_id == conclusion.conclusion_id for item in current.conclusions):
            raise ResearchLifecycleError("conclusions are append-only and must be unique")
        updated = self._replace(current, conclusions=[*current.conclusions, conclusion])
        return self._commit(current, updated, "conclusion_added")

    def stop(self, session_id: str, reason: str) -> ResearchSessionRecord:
        if not reason.strip():
            raise ValueError("stopping reason must be non-empty")
        current = self.get(session_id)
        if current.lifecycle_status != "active":
            raise ResearchLifecycleError("only an active session can be stopped")
        updated = self._replace(current, lifecycle_status="stopped", stopping_reason=reason)
        return self._commit(current, updated, "session_stopped")

    def complete(self, session_id: str, reason: str) -> ResearchSessionRecord:
        if not reason.strip():
            raise ValueError("completion reason must be non-empty")
        current = self.get(session_id)
        if current.lifecycle_status != "active":
            raise ResearchLifecycleError("only an active session can be completed")
        updated = self._replace(current, lifecycle_status="completed", stopping_reason=reason)
        return self._commit(current, updated, "session_completed")

    def update_notes(
        self,
        session_id: str,
        *,
        assumptions: list[str] | None = None,
        uncertainties: list[str] | None = None,
        limitations: list[str] | None = None,
        unresolved_questions: list[str] | None = None,
    ) -> ResearchSessionRecord:
        """Append narrative state; historical notes are never silently replaced."""
        current = self.get(session_id)
        if current.lifecycle_status != "active":
            raise ResearchLifecycleError("only an active session can be updated")
        updated = self._replace(
            current,
            assumptions=[*current.assumptions, *(assumptions or [])],
            uncertainties=[*current.uncertainties, *(uncertainties or [])],
            limitations=[*current.limitations, *(limitations or [])],
            unresolved_questions=[*current.unresolved_questions, *(unresolved_questions or [])],
        )
        return self._commit(current, updated, "session_notes_appended")

    def execute(
        self,
        session_id: str,
        plan: Any,
        context: ExecutionContext,
        *,
        hypothesis_ids: list[str],
        objective: str,
        assumptions: list[str] | None = None,
    ) -> ResearchSessionRecord:
        current = self.get(session_id)
        self._ensure_executable(current, hypothesis_ids)
        if context.dataset_id not in {item.dataset_id for item in current.dataset_references}:
            raise ResearchLifecycleError(
                "execution dataset is not declared by this research session"
            )
        registry = self.executor._operation_registry
        if registry is None:
            raise ResearchLifecycleError("executor has no trusted operation registry")
        missing = set(step.operation for step in plan.steps) - set(registry.names())
        missing |= set(step.operation for step in plan.steps) - set(self.executor._operations)
        if missing:
            raise ResearchLifecycleError(
                f"plan uses operations outside the live trusted registry: {sorted(missing)}"
            )
        # Mirror executor preflight before reserving budget. Execution still goes
        # through execute_plan, which performs its own validation.
        validate_plan(
            plan, registry, dataset=context.dataset, feature_columns=context.feature_columns
        )
        experiment_id = str(plan.experiment_id)
        if any(item.experiment_id == experiment_id for item in current.experiments):
            raise ResearchLifecycleError("experiment IDs are unique within a session")
        input_artifact = self.store.persist_frame(context.dataset, label="input")
        now = _now()
        record = ExperimentRecord(
            experiment_id=experiment_id,
            research_session_id=session_id,
            objective=objective,
            hypothesis_ids=hypothesis_ids,
            plan=plan,
            trusted_operation_ids=sorted({step.operation for step in plan.steps}),
            input_dataset_ids=[context.dataset_id],
            input_artifacts=[input_artifact],
            assumptions=list(assumptions or []),
            execution_status="running",
            started_at=now,
            reproducibility=ReproducibilityRecord(
                status="partial",
                configuration_digest=_configuration_digest(plan, context),
                code_version="package-version:0.1.0",
                inputs_retained=True,
                retained_input_artifact_ids=[input_artifact.artifact_id],
                note=(
                    "Input snapshot and plan configuration are retained; exact source revision, "
                    "dependency lock, and upstream data provenance are not established."
                ),
            ),
        )
        reserved = self._replace(
            current,
            experiments=[*current.experiments, record],
            remaining_execution_budget=current.remaining_execution_budget - 1,
        )
        reserved = self._commit(current, reserved, "experiment_started_budget_reserved")
        try:
            result = self.executor.execute_plan(plan, context)
            outputs, output_artifacts = self._persist_outputs(result.outputs)
            finished = _now()
            final_status = (
                "partial"
                if any(summary.get("skipped") is True for summary in result.step_results.values())
                else "succeeded"
            )
            succeeded = record.model_copy(
                update={
                    "execution_status": transition_experiment_status("running", final_status),
                    "completed_at": finished,
                    "outputs": outputs,
                    "metrics": {"step_results": result.step_results},
                    "output_artifacts": output_artifacts,
                    "reproducibility": record.reproducibility.model_copy(
                        update={
                            "retained_input_artifact_ids": [input_artifact.artifact_id],
                            "inputs_retained": True,
                        }
                    ),
                }
            )
            evidence = self._execution_evidence(succeeded, outputs, output_artifacts)
            succeeded = succeeded.model_copy(update={"evidence_ids": [evidence.evidence_id]})
            updated = self._replace(
                reserved,
                experiments=self._upsert_experiment(reserved, succeeded),
                evidence=[*reserved.evidence, evidence],
            )
            updated = self._apply_stopping_rules(updated)
            self._commit(reserved, updated, "experiment_succeeded")
            return self.get(session_id)
        except Exception as exc:
            failed_at = _now()
            details = f"{type(exc).__name__}: {exc}"[:5000]
            failed = record.model_copy(
                update={
                    "execution_status": transition_experiment_status("running", "failed"),
                    "completed_at": failed_at,
                    "failure_details": details,
                    "metrics": {"execution_failed": True},
                    "reproducibility": record.reproducibility.model_copy(
                        update={
                            "note": (
                                "Execution failed after input snapshot retention; "
                                "no reproducible result is claimed."
                            )
                        }
                    ),
                }
            )
            evidence = self._execution_evidence(failed, {"failure": details}, [])
            failed = failed.model_copy(update={"evidence_ids": [evidence.evidence_id]})
            updated = self._replace(
                reserved,
                experiments=self._upsert_experiment(reserved, failed),
                evidence=[*reserved.evidence, evidence],
            )
            updated = self._apply_stopping_rules(updated)
            try:
                self._commit(reserved, updated, "experiment_failed")
            except Exception as persist_exc:
                raise ResearchExecutionError(
                    experiment_id,
                    f"execution failed and failure state could not be persisted: {persist_exc}",
                ) from exc
            raise ResearchExecutionError(
                experiment_id, f"experiment {experiment_id} failed and was recorded: {details}"
            ) from exc

    def recover_incomplete(
        self, session_id: str, experiment_id: str | None = None
    ) -> ResearchSessionRecord:
        """Mark interrupted running attempts uncertain, optionally targeting one experiment.

        Omitting ``experiment_id`` preserves the historical session-wide recovery behavior.
        Callers reconciling a specific idempotent request should pass its ID so an unrelated
        concurrently running experiment is not changed.
        """
        current = self.get(session_id)
        if experiment_id is not None:
            selected = next(
                (item for item in current.experiments if item.experiment_id == experiment_id),
                None,
            )
            if selected is None:
                raise ResearchLifecycleError(f"unknown experiment to recover: {experiment_id}")
            if selected.execution_status != "running":
                return current
            running = [selected]
        else:
            running = [item for item in current.experiments if item.execution_status == "running"]
        if not running:
            return current
        recovered: list[ExperimentRecord] = []
        new_evidence = []
        for item in running:
            finished = item.model_copy(
                update={
                    "execution_status": transition_experiment_status("running", "uncertain"),
                    "completed_at": _now(),
                    "failure_details": (
                        "Recovered after process interruption; the handler may have completed, "
                        "but its outcome was not persisted. Automatic redispatch is prohibited."
                    ),
                }
            )
            evidence = self._execution_evidence(
                finished,
                {"execution_status": "uncertain", "details": finished.failure_details},
                [],
            )
            evidence = evidence.model_copy(
                update={
                    "uncertainty": [
                        "The handler may have completed before interruption; no result or external "
                        "side effect can be inferred from the missing commit."
                    ]
                }
            )
            finished = finished.model_copy(
                update={"evidence_ids": [*finished.evidence_ids, evidence.evidence_id]}
            )
            recovered.append(finished)
            new_evidence.append(evidence)
        replacements = {item.experiment_id: item for item in recovered}
        updated = self._replace(
            current,
            experiments=[
                replacements.get(item.experiment_id, item) for item in current.experiments
            ],
            evidence=[*current.evidence, *new_evidence],
        )
        stopped = updated.model_copy(
            update={
                "lifecycle_status": "stopped",
                "stopping_reason": "uncertain execution requires explicit reconciliation",
            }
        )
        return self._commit(current, stopped, "incomplete_experiments_recovered_as_uncertain")

    def _ensure_executable(self, session: ResearchSessionRecord, hypothesis_ids: list[str]) -> None:
        if session.lifecycle_status != "active":
            raise ResearchLifecycleError(
                f"session is {session.lifecycle_status} and cannot execute"
            )
        if not hypothesis_ids or not set(hypothesis_ids).issubset(
            {h.hypothesis_id for h in session.hypotheses}
        ):
            raise ResearchLifecycleError("execution must reference known session hypotheses")
        reason = self._check_stopping_rules(session)
        if session.remaining_execution_budget <= 0:
            reason = "execution budget exhausted"
        if reason:
            stopped = self._replace(
                session,
                lifecycle_status="stopped",
                stopping_reason=reason,
            )
            self._commit(session, stopped, "session_stopped_before_execution")
            raise ResearchLifecycleError(reason)

    def _check_stopping_rules(self, session: ResearchSessionRecord) -> str | None:
        for rule in session.stopping_rules:
            if rule.kind == "max_experiments" and len(session.experiments) >= rule.threshold:
                return f"stopping rule reached: max_experiments={rule.threshold}"
            if (
                rule.kind == "max_failures"
                and sum(e.execution_status == "failed" for e in session.experiments)
                >= rule.threshold
            ):
                return f"stopping rule reached: max_failures={rule.threshold}"
        return None

    def _apply_stopping_rules(self, session: ResearchSessionRecord) -> ResearchSessionRecord:
        reason = self._check_stopping_rules(session)
        if session.remaining_execution_budget <= 0:
            reason = "execution budget exhausted"
        if reason:
            # The surrounding state update already owns this transaction/version.
            return session.model_copy(
                update={"lifecycle_status": "stopped", "stopping_reason": reason}
            )
        return session

    def _execution_evidence(
        self, experiment: ExperimentRecord, result: dict[str, Any], refs: list[ArtifactReference]
    ) -> EvidenceRecord:
        return EvidenceRecord(
            evidence_id=f"evidence-{uuid4().hex}",
            originating_experiment_id=experiment.experiment_id,
            hypothesis_ids=experiment.hypothesis_ids,
            evidence_type="observation",
            result=result,
            metrics=experiment.metrics,
            output_references=refs,
            provenance={
                "plan_id": str(experiment.plan.experiment_id),
                "operation_ids": experiment.trusted_operation_ids,
                "dataset_ids": experiment.input_dataset_ids,
            },
            assumptions=experiment.assumptions,
            limitations=[
                "Execution success and metric direction do not establish hypothesis truth "
                "or economic validity."
            ],
            uncertainty=[
                "Statistical and dataset-dependent uncertainty must be evaluated separately."
            ],
            stance="inconclusive",
            interpretation=(
                "Recorded execution outcome only; no automatic hypothesis support or "
                "contradiction is inferred."
            ),
        )

    def _persist_outputs(
        self, outputs: Mapping[str, Any]
    ) -> tuple[dict[str, Any], list[ArtifactReference]]:
        references: list[ArtifactReference] = []

        def convert(value: Any) -> Any:
            if isinstance(value, pd.DataFrame | pd.Series):
                reference = self.store.persist_frame(value, label="output")
                references.append(reference)
                return {
                    "artifact_id": reference.artifact_id,
                    "uri": reference.uri,
                    "media_type": reference.media_type,
                    "content_digest": reference.content_digest,
                    "retained": True,
                    "rows": len(value),
                }
            if isinstance(value, Mapping):
                return {str(key): convert(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [convert(item) for item in value]
            if isinstance(value, (np.integer, np.floating, np.bool_)):
                return value.item()
            if isinstance(value, (datetime, pd.Timestamp)):
                return value.isoformat()
            return value

        safe = convert(outputs)
        json.dumps(safe, allow_nan=False)
        return safe, references

    def _replace(self, session: ResearchSessionRecord, **changes: Any) -> ResearchSessionRecord:
        now = _now()
        changes.update(state_version=session.state_version + 1, updated_at=now)
        return session.model_copy(update=changes)

    @staticmethod
    def _upsert_experiment(
        session: ResearchSessionRecord, experiment: ExperimentRecord
    ) -> list[ExperimentRecord]:
        return [
            experiment if item.experiment_id == experiment.experiment_id else item
            for item in session.experiments
        ]

    def _commit(
        self, current: ResearchSessionRecord, updated: ResearchSessionRecord, event: str
    ) -> ResearchSessionRecord:
        # Re-parse so model_copy cannot bypass Pydantic's cross-record validation.
        validated = ResearchSessionRecord.model_validate(updated.model_dump(mode="python"))
        return self.store.commit(validated, expected_version=current.state_version, event=event)


def _now() -> datetime:
    return datetime.now(UTC)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configuration_digest(plan: Any, context: ExecutionContext) -> str:
    config = {
        "plan": plan.model_dump(mode="json"),
        "dataset_id": context.dataset_id,
        "feature_columns": context.feature_columns,
        "target_column": context.target_column,
        "timestamp_column": context.timestamp_column,
        "entity_column": context.entity_column,
    }
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _decision_content(decision: ResearchDecisionRecord) -> dict[str, Any]:
    """Fields that bind a deterministic decision identity, excluding transition metadata."""
    return {
        "decision_id": decision.decision_id,
        "research_session_id": decision.research_session_id,
        "graph_thread_id": decision.graph_thread_id,
        "graph_iteration": decision.graph_iteration,
        "origin": decision.origin,
        "decision": decision.decision,
        "rationale": decision.rationale,
        "evidence_ids": decision.evidence_ids,
        "unresolved_questions": decision.unresolved_questions,
        "next_research_question": decision.next_research_question,
        "next_context": decision.next_context,
    }


def _action_content(action: ResearchActionRecord) -> dict[str, Any]:
    """Fields that bind an action identity, excluding lifecycle timestamps."""
    values = action.model_dump(mode="python")
    values.pop("created_at", None)
    values.pop("updated_at", None)
    return values


__all__ = [
    "ResearchExecutionError",
    "ResearchLifecycle",
    "ResearchLifecycleError",
    "ResearchSessionStore",
    "transition_action_status",
    "transition_decision_status",
    "transition_experiment_status",
]
