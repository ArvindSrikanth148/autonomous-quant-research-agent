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
from uuid import NAMESPACE_URL, uuid4, uuid5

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
    FinalResearchReport,
    HypothesisRecord,
    ReproducibilityRecord,
    ResearchActionRecord,
    ResearchDecisionRecord,
    ResearchSessionRecord,
    UncertainExecutionResolution,
    metric_value_at_path,
)
from quant_agent.schemas.scientific_artifacts import ScientificArtifactMetadata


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

    def persist_frame(
        self, frame: pd.DataFrame | pd.Series, *, label: str, artifact_id: str | None = None
    ) -> ArtifactReference:
        artifact_id = artifact_id or f"artifact-{uuid4().hex}"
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
                if target.exists():
                    if _sha256(target) != digest:
                        raise ResearchLifecycleError(
                            "deterministic artifact identity already names different payload bytes"
                        )
                    temp_path.unlink()
                else:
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
            output_descriptors: dict[str, dict[str, Any]] = {}
            def collect(value: Any) -> None:
                if isinstance(value, Mapping):
                    if isinstance(value.get("artifact_id"), str):
                        output_descriptors[value["artifact_id"]] = dict(value)
                    else:
                        for child in value.values():
                            collect(child)
                elif isinstance(value, list):
                    for child in value:
                        collect(child)
            collect(experiment.outputs)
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
                    if reference in experiment.output_artifacts and reference.scientific_metadata:
                        descriptor = output_descriptors.get(reference.artifact_id)
                        metadata = reference.scientific_metadata
                        if (descriptor is None or descriptor.get("scientific_metadata")
                                != metadata.model_dump(mode="json")
                                or metadata.producing_experiment_id != experiment.experiment_id
                                or metadata.producing_operation not in experiment.trusted_operation_ids
                                or metadata.dataset_id not in experiment.input_dataset_ids
                                or not set(metadata.evidence_ids).issubset(experiment.evidence_ids)):
                            raise ResearchLifecycleError(
                                f"scientific artifact metadata disagrees with persisted output: {reference.artifact_id}"
                            )

    def load_frame(self, reference: ArtifactReference) -> pd.DataFrame | pd.Series:
        """Load a retained payload by trusted session reference after verifying bytes."""
        if reference.retained is not True or not reference.uri or not reference.content_digest:
            raise ResearchLifecycleError("scientific artifact payload is not retained")
        path = self._safe_path(reference.uri)
        if not path.is_file():
            raise ResearchLifecycleError(f"scientific artifact payload is missing: {reference.artifact_id}")
        if _sha256(path) != reference.content_digest:
            raise ResearchLifecycleError(f"scientific artifact payload digest mismatch: {reference.artifact_id}")
        frame = pd.read_parquet(path)
        if reference.media_type == "application/vnd.apache.parquet; kind=series":
            if len(frame.columns) != 1:
                raise ResearchLifecycleError("persisted Series payload has an invalid schema")
            series = frame.iloc[:, 0]
            series.name = series.name if series.name != "value" else None
            payload: pd.DataFrame | pd.Series = series
        else:
            payload = frame
        metadata = reference.scientific_metadata
        if metadata is not None and metadata.structural_type != (
            "series" if isinstance(payload, pd.Series) else "dataframe"
        ):
            raise ResearchLifecycleError("scientific artifact payload type disagrees with its metadata")
        return payload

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
            rows = connection.execute(
                "SELECT snapshot FROM history ORDER BY session_id, version"
            ).fetchall()
            producers: dict[str, str] = {}
            registrations: dict[str, tuple[str, str, str | None]] = {}
            registration_conflicts: set[str] = set()
            invalid_producers: set[str] = set()
            missing_producer_records: set[str] = set()
            unsuccessful_producers: set[str] = set()
            all_references: list[ArtifactReference] = []
            output_references: list[ArtifactReference] = []
            for (snapshot,) in rows:
                session = ResearchSessionRecord.model_validate_json(snapshot)
                for experiment in session.experiments:
                    producers[experiment.experiment_id] = experiment.execution_status
                    for reference in experiment.input_artifacts + experiment.output_artifacts:
                        all_references.append(reference)
                        if reference in experiment.output_artifacts:
                            output_references.append(reference)
                            registration = (
                                reference.uri or "",
                                reference.content_digest or "",
                                json.dumps(reference.scientific_metadata.model_dump(mode="json"), sort_keys=True)
                                if reference.scientific_metadata else None,
                            )
                            prior_registration = registrations.get(reference.artifact_id)
                            if prior_registration is not None and prior_registration != registration:
                                registration_conflicts.add(reference.artifact_id)
                            registrations[reference.artifact_id] = registration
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

            for reference in output_references:
                metadata = reference.scientific_metadata
                if metadata is not None:
                    producer_id = metadata.producing_experiment_id
                    if producer_id not in producers:
                        missing_producer_records.add(reference.artifact_id)
                        invalid_producers.add(reference.artifact_id)
                    elif producers[producer_id] != "succeeded":
                        unsuccessful_producers.add(reference.artifact_id)
                        invalid_producers.add(reference.artifact_id)

            referenced: list[dict[str, Any]] = []
            missing: list[str] = []
            mismatched: list[str] = []
            undecodable: list[dict[str, str]] = []
            for uri in sorted(referenced_uris):
                path = Path(uri)
                if not path.is_file():
                    missing.append(path.name)
                    continue
                if _sha256(path) != referenced_uris[uri]:
                    mismatched.append(path.name)
                else:
                    try:
                        decoded = pd.read_parquet(path)
                        matching_refs = [reference for reference in all_references
                                         if reference.uri and self._safe_path(reference.uri) == path]
                        if not matching_refs:
                            raise ValueError("no persisted artifact reference describes this payload")
                        for reference in matching_refs:
                            is_series = reference.media_type == "application/vnd.apache.parquet; kind=series"
                            if is_series and len(decoded.columns) != 1:
                                raise ValueError("declared Series payload must contain exactly one column")
                            declared_type = reference.scientific_metadata.structural_type if reference.scientific_metadata else None
                            actual_type = "series" if is_series else "dataframe"
                            if declared_type is not None and declared_type != actual_type:
                                raise ValueError(f"declared {declared_type} but payload decodes as {actual_type}")
                    except Exception as exc:
                        undecodable.append({"path": path.name, "reason": str(exc)[:500]})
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
                "undecodable_payloads": undecodable,
                "conflicting_registrations": sorted(registration_conflicts),
                "invalid_producers": sorted(invalid_producers),
                "missing_producer_records": sorted(missing_producer_records),
                "unsuccessful_producers": sorted(unsuccessful_producers),
                "producer_status_by_experiment": dict(sorted(producers.items())),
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
        from hashlib import sha256

        from quant_agent.schemas.research_knowledge import (
            ResearchAssumption, ResearchHypothesisKnowledge, ResearchKnowledgeState,
            ResearchQuestion,
        )

        if not session.research_knowledge.hypotheses:
            def stable(prefix: str, text: str) -> str:
                return f"{prefix}-{sha256(text.encode('utf-8')).hexdigest()[:24]}"

            prior = session.research_knowledge
            session = ResearchSessionRecord.model_validate(session.model_dump(mode="python") | {
                "research_knowledge": ResearchKnowledgeState(
                    revision=prior.revision,
                    completed_experiment_ids=prior.completed_experiment_ids,
                    hypotheses=[*prior.hypotheses, *[
                        ResearchHypothesisKnowledge(
                            hypothesis_id=item.hypothesis_id, statement=item.statement,
                            assessment="untested",
                        ) for item in session.hypotheses
                        if item.hypothesis_id not in {known.hypothesis_id for known in prior.hypotheses}
                    ]],
                    findings=prior.findings,
                    assumptions=[*prior.assumptions, *[
                        ResearchAssumption(
                            assumption_id=stable("assumption", item), statement=item,
                            status="untested",
                        ) for item in session.assumptions
                        if item not in {known.statement for known in prior.assumptions}
                    ]],
                    unresolved_questions=[*prior.unresolved_questions, *[
                        ResearchQuestion(
                            question_id=stable("question", item), question=item,
                            what_would_address="Requires a research design and data/capability feasibility review.",
                        ) for item in session.unresolved_questions
                        if item not in {known.question for known in prior.unresolved_questions}
                    ]],
                    blocked_proposals=prior.blocked_proposals,
                    candidate_follow_ups=prior.candidate_follow_ups,
                    experiment_dependencies=prior.experiment_dependencies,
                    dataset_limitations=list(dict.fromkeys([*prior.dataset_limitations, *session.limitations])),
                ),
            })
        return self.store.create(session)

    def get(self, session_id: str) -> ResearchSessionRecord:
        """Read authoritative session records even if one reusable payload is unavailable.

        Execution paths validate consumed files before use; ``validate_session`` remains
        the explicit whole-session integrity audit. This lets planning report one missing
        scientific artifact without hiding unrelated persisted evidence.
        """
        return self.store.get(session_id)

    def discover_scientific_artifacts(
        self, session_id: str, *, dataset_id: str,
    ) -> list[dict[str, Any]]:
        """Discover verified reusable outputs retained by experiments in this session."""
        from quant_agent.schemas.scientific_artifacts import ScientificArtifactDescriptor

        session = self.store.get(session_id)
        candidates: list[dict[str, Any]] = []
        for experiment in session.experiments:
            if experiment.execution_status != "succeeded":
                continue
            for reference in experiment.output_artifacts:
                metadata = reference.scientific_metadata
                if metadata is None:
                    continue
                payload = None
                status = "available"
                try:
                    payload = self.store.load_frame(reference)
                except Exception:
                    try:
                        exists = bool(reference.uri and self.store._safe_path(reference.uri).exists())
                    except ResearchLifecycleError:
                        exists = False
                    status = "corrupt" if exists else "missing"
                if metadata.producing_experiment_id != experiment.experiment_id:
                    status, payload = "corrupt", None
                columns = list(payload.columns) if isinstance(payload, pd.DataFrame) else []
                descriptor = ScientificArtifactDescriptor(
                    logical_name=f"{metadata.semantic_role.replace('_', ' ')} output",
                    artifact_id=reference.artifact_id, structural_type=metadata.structural_type,
                    semantic_role=metadata.semantic_role, dataset_id=metadata.dataset_id,
                    columns=columns, timestamp_column=metadata.timestamp_column,
                    entity_column=metadata.entity_column,
                    target_columns=[metadata.target_identity] if metadata.target_identity in columns else [],
                    temporal_availability=metadata.availability_assumption,
                    lineage={"row_domain_identity": metadata.row_domain_identity,
                             "producing_experiment_id": experiment.experiment_id,
                             "partition_provenance": metadata.partition_provenance},
                    evidence_reference=experiment.evidence_ids[0] if experiment.evidence_ids else None,
                    compatibility={"same_dataset": metadata.dataset_id == dataset_id},
                    producing_experiment_id=experiment.experiment_id,
                    producing_operation=metadata.producing_operation,
                    signal_identity=metadata.signal_identity, target_identity=metadata.target_identity,
                    prediction_horizon=metadata.prediction_horizon,
                    partition_provenance=metadata.partition_provenance,
                    availability_status=status,
                )
                candidates.append({"reference": reference, "metadata": metadata,
                                   "descriptor": descriptor, "payload": payload,
                                   "producer": experiment, "status": status})
        return candidates

    def validate_session(self, session_id: str) -> ResearchSessionRecord:
        """Revalidate the persisted record graph and all retained local artifacts."""
        session = self.get(session_id)
        validated = ResearchSessionRecord.model_validate(session.model_dump(mode="python"))
        self.store._validate_artifacts(validated)
        return validated

    def reconcile_artifacts(
        self, *, delete: bool = False, minimum_age_seconds: float = 86_400,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Run the store's locked, auditable artifact reconciliation scan.

        The default is read-only. Deletion is an explicit maintenance option and
        remains limited to age-qualified, unreferenced files under the artifact root.
        """
        return self.store.audit_artifacts(
            delete=delete, minimum_age_seconds=minimum_age_seconds, now=now,
        )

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

    def record_scientific_interpretation(self, session_id: str, interpretation: Any) -> ResearchSessionRecord:
        """Append an accepted interpretation before the strategist is invoked."""
        from quant_agent.schemas.research_records import ScientificInterpretationRecord

        current = self.get(session_id)
        if current.lifecycle_status != "active":
            raise ResearchLifecycleError("scientific interpretation requires an active session")
        try:
            record = (
                interpretation
                if isinstance(interpretation, ScientificInterpretationRecord)
                else ScientificInterpretationRecord.model_validate(interpretation)
            )
        except (ValueError, TypeError) as exc:
            raise ResearchLifecycleError(f"invalid scientific interpretation: {exc}") from exc
        if record.experiment_id not in {item.experiment_id for item in current.experiments}:
            raise ResearchLifecycleError("scientific interpretation references an unknown experiment")
        experiment = next(item for item in current.experiments if item.experiment_id == record.experiment_id)
        if not set(record.evidence_ids).issubset(set(experiment.evidence_ids)):
            raise ResearchLifecycleError("scientific interpretation cites evidence outside its experiment")
        evidence_by_id = {item.evidence_id: item for item in current.evidence}
        for finding in record.findings:
            cited_ids = finding.get("evidence_ids", [])
            cited = [evidence_by_id[item] for item in cited_ids]
            if any(
                not any(metric_value_at_path(source.metrics, metric) == value for source in cited)
                for metric, value in finding.get("metrics", {}).items()
            ):
                raise ResearchLifecycleError("interpretation finding metric is absent from cited evidence")
        existing = next(
            (item for item in current.scientific_interpretations if item.interpretation_id == record.interpretation_id),
            None,
        )
        if existing is not None:
            if existing.model_dump(mode="json") != record.model_dump(mode="json"):
                raise ResearchLifecycleError("interpretation identity is already bound to different content")
            return current
        updated = self._replace(current, scientific_interpretations=[*current.scientific_interpretations, record])
        return self._commit(current, updated, "scientific_interpretation_persisted")

    def accept_decision_action(
        self,
        session_id: str,
        decision: ResearchDecisionRecord,
        action: ResearchActionRecord,
        *,
        hypothesis_revision: HypothesisRecord | None = None,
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
        hypotheses = list(current.hypotheses)
        if hypothesis_revision is not None:
            if decision.decision != "revise":
                raise ResearchLifecycleError("hypothesis revision requires a revise decision")
            parent = next(
                (item for item in hypotheses
                 if item.hypothesis_id == hypothesis_revision.parent_hypothesis_id),
                None,
            )
            if parent is None or hypothesis_revision.revision_number != parent.revision_number + 1:
                raise ResearchLifecycleError("hypothesis revision must extend a known predecessor")
            if not set(hypothesis_revision.revision_evidence_ids).issubset(
                set(decision.evidence_ids)
            ):
                raise ResearchLifecycleError("hypothesis revision must cite the accepted decision evidence")
            if any(item.hypothesis_id == hypothesis_revision.hypothesis_id for item in hypotheses):
                raise ResearchLifecycleError("hypothesis IDs are append-only and must be unique")
            hypotheses.append(hypothesis_revision)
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
            hypotheses=hypotheses,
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
        planning_trace: dict[str, Any] | None = None,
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
                "planning_trace": dict(planning_trace or action.planning_trace),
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

    def finalize(
        self,
        session_id: str,
        report: FinalResearchReport,
        *,
        lifecycle_status: str,
    ) -> ResearchSessionRecord:
        """Persist one grounded final report and terminal status in one SQLite snapshot."""
        if lifecycle_status not in {"completed", "stopped", "failed"}:
            raise ValueError("final lifecycle status must be completed, stopped, or failed")
        current = self.get(session_id)
        if current.final_report is not None:
            if current.final_report.model_dump(mode="json") != report.model_dump(mode="json"):
                raise ResearchLifecycleError("final research report is append-only")
            return current
        if current.lifecycle_status not in {"active", "completed", "stopped", "failed"}:
            raise ResearchLifecycleError("session has an invalid lifecycle status")
        if report.stopping_reason.strip() == "":
            raise ValueError("final report requires an explicit stopping reason")
        final_status = (
            current.lifecycle_status
            if current.lifecycle_status != "active"
            else lifecycle_status
        )
        stopping_reason = current.stopping_reason or report.stopping_reason
        if stopping_reason != report.stopping_reason:
            raise ResearchLifecycleError("final report stopping reason conflicts with session")
        updated = self._replace(
            current,
            final_report=report,
            lifecycle_status=final_status,
            stopping_reason=stopping_reason,
        )
        return self._commit(current, updated, "research_session_finalized")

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

    def fail(self, session_id: str, reason: str) -> ResearchSessionRecord:
        """Close a failed session even when no scientific hypothesis exists yet."""
        if not reason.strip():
            raise ValueError("failure reason must be non-empty")
        current = self.get(session_id)
        if current.lifecycle_status == "failed":
            return current
        if current.lifecycle_status != "active":
            raise ResearchLifecycleError("only an active session can be failed")
        updated = self._replace(current, lifecycle_status="failed", stopping_reason=reason[:2000])
        return self._commit(current, updated, "session_failed")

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

    def update_research_knowledge(self, session_id: str, proposed_update: Any) -> ResearchSessionRecord:
        """Validate and persist a model-proposed knowledge delta in the session snapshot."""
        from quant_agent.research.research_knowledge import (
            ResearchKnowledgeError, apply_research_knowledge_update,
        )
        from quant_agent.schemas.research_knowledge import ResearchKnowledgeUpdate

        current = self.get(session_id)
        if current.lifecycle_status != "active":
            raise ResearchLifecycleError("research knowledge can only be updated in an active session")
        try:
            update = (proposed_update if isinstance(proposed_update, ResearchKnowledgeUpdate)
                      else ResearchKnowledgeUpdate.model_validate(proposed_update))
            knowledge = apply_research_knowledge_update(
                current.research_knowledge, update,
                persisted_evidence=current.evidence,
                persisted_experiments=current.experiments,
                hypothesis_ids={item.hypothesis_id for item in current.hypotheses},
            )
        except (ValueError, TypeError) as exc:
            raise ResearchLifecycleError(f"invalid research knowledge update: {exc}") from exc
        if knowledge.model_dump(mode="json") == current.research_knowledge.model_dump(mode="json"):
            return current
        updated = self._replace(current, research_knowledge=knowledge)
        return self._commit(current, updated, "research_knowledge_updated")

    def register_proposed_hypothesis(self, session_id: str, statement: str) -> tuple[ResearchSessionRecord, str]:
        """Register a model-proposed hypothesis with Python-owned identity.

        Exact normalized statements reuse the existing canonical record. Registration
        never assesses truth and new hypotheses begin in the proposed/untested state.
        """
        import re
        from hashlib import sha256

        from quant_agent.schemas.research_knowledge import (
            ResearchHypothesisKnowledge, ResearchKnowledgeState,
        )
        from quant_agent.schemas.research_records import HypothesisRecord

        if not isinstance(statement, str) or len(statement.strip()) < 10:
            raise ResearchLifecycleError("proposed hypothesis must contain at least 10 characters")
        normalized = " ".join(re.findall(r"[a-z0-9]+", statement.casefold()))
        if not normalized:
            raise ResearchLifecycleError("proposed hypothesis is empty after normalization")
        current = self.get(session_id)
        if current.lifecycle_status != "active":
            raise ResearchLifecycleError("hypotheses can only be registered in an active session")
        for item in current.hypotheses:
            if " ".join(re.findall(r"[a-z0-9]+", item.statement.casefold())) == normalized:
                return current, item.hypothesis_id

        hypothesis_id = f"hyp-{sha256((current.research_session_id + ':' + normalized).encode()).hexdigest()[:24]}"
        hypothesis = HypothesisRecord(
            hypothesis_id=hypothesis_id, statement=statement.strip(), status="proposed",
        )
        knowledge = current.research_knowledge.model_copy(update={
            "revision": current.research_knowledge.revision + 1,
            "hypotheses": [*current.research_knowledge.hypotheses,
                           ResearchHypothesisKnowledge(
                               hypothesis_id=hypothesis_id, statement=statement.strip(), assessment="untested"
                           )],
        })
        updated = self._replace(
            current, hypotheses=[*current.hypotheses, hypothesis], research_knowledge=knowledge,
        )
        return self._commit(current, updated, "model_hypothesis_registered"), hypothesis_id

    def execute(
        self,
        session_id: str,
        plan: Any,
        context: ExecutionContext,
        *,
        hypothesis_ids: list[str],
        objective: str,
        assumptions: list[str] | None = None,
        planning_trace: dict[str, Any] | None = None,
        parent_experiment_ids: list[str] | None = None,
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
            plan,
            registry,
            dataset=context.dataset,
            feature_columns=context.feature_columns,
            timestamp_column=context.timestamp_column,
            context_resource_types=context.context_resource_types(),
        )
        experiment_id = str(plan.experiment_id)
        parents = list(dict.fromkeys(parent_experiment_ids or []))
        if experiment_id in parents or not set(parents).issubset({item.experiment_id for item in current.experiments}):
            raise ResearchLifecycleError("experiment parents must be earlier persisted experiments")
        if any(item.experiment_id == experiment_id for item in current.experiments):
            raise ResearchLifecycleError("experiment IDs are unique within a session")
        input_artifact = self.store.persist_frame(context.dataset, label="input")
        consumed_artifacts = list((planning_trace or {}).get("consumed_scientific_artifacts", []))
        consumed_refs = []
        for dependency in consumed_artifacts:
            artifact_id = dependency.get("artifact_id")
            match = next((reference for experiment in current.experiments
                          for reference in experiment.output_artifacts
                          if reference.artifact_id == artifact_id), None)
            if match is None or match.scientific_metadata is None:
                raise ResearchLifecycleError("consumed scientific artifact is not retained by this session")
            self.store.load_frame(match)
            consumed_refs.append(match)
        now = _now()
        record = ExperimentRecord(
            experiment_id=experiment_id,
            research_session_id=session_id,
            objective=objective,
            hypothesis_ids=hypothesis_ids,
            parent_experiment_ids=parents,
            plan=plan,
            trusted_operation_ids=sorted({step.operation for step in plan.steps}),
            input_dataset_ids=[context.dataset_id],
            input_artifacts=[input_artifact, *consumed_refs],
            consumed_artifact_ids=[item.artifact_id for item in consumed_refs],
            assumptions=list(assumptions or []),
            planning_trace=dict(planning_trace or {}),
            execution_status="running",
            started_at=now,
            reproducibility=ReproducibilityRecord(
                status="partial",
                configuration_digest=_configuration_digest(plan, context),
                code_version="package-version:0.1.0",
                inputs_retained=True,
                retained_input_artifact_ids=[input_artifact.artifact_id, *[item.artifact_id for item in consumed_refs]],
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
            outputs, output_artifacts = self._persist_outputs(
                result.outputs, experiment=record, context=context
            )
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
                    "runtime_lineage": result.runtime_lineage,
                    "runtime_compatibility": result.runtime_compatibility,
                    "output_artifacts": output_artifacts,
                    "reproducibility": record.reproducibility.model_copy(
                        update={
                            "retained_input_artifact_ids": [input_artifact.artifact_id, *[item.artifact_id for item in consumed_refs]],
                            "inputs_retained": True,
                        }
                    ),
                }
            )
            evidence = self._execution_evidence(succeeded, outputs, output_artifacts)
            output_artifacts = [
                reference.model_copy(update={"scientific_metadata": reference.scientific_metadata.model_copy(
                    update={"evidence_ids": [evidence.evidence_id]}
                )}) if reference.scientific_metadata is not None else reference
                for reference in output_artifacts
            ]
            outputs = _attach_scientific_metadata(outputs, output_artifacts)
            evidence = evidence.model_copy(update={"output_references": output_artifacts})
            succeeded = succeeded.model_copy(update={"outputs": outputs, "output_artifacts": output_artifacts})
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
                "consumed_artifact_ids": list(experiment.consumed_artifact_ids),
                "artifact_dependencies": list(
                    experiment.planning_trace.get("consumed_scientific_artifacts", [])
                ),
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
        self, outputs: Mapping[str, Any], *, experiment: ExperimentRecord, context: ExecutionContext
    ) -> tuple[dict[str, Any], list[ArtifactReference]]:
        references: list[ArtifactReference] = []

        steps = {step.step_id: step for step in experiment.plan.steps}
        dataset_fingerprint = _frame_fingerprint(context.dataset)

        def observation_scope(step: Any, seen: set[str] | None = None) -> tuple[str, str | None, str | None]:
            seen = set() if seen is None else seen
            if step.step_id in seen:
                return "any", None, None
            seen.add(step.step_id)
            for value in step.inputs.values():
                if not isinstance(value, Mapping) or not isinstance(value.get("$ref"), str):
                    continue
                producer_id, output = value["$ref"].split(".", 1)
                producer = steps.get(producer_id)
                if producer is None:
                    continue
                if producer.operation == "validation.temporal_split" and output in {"discovery", "validation"}:
                    split = pd.Timestamp(producer.inputs["split_date"])
                    dates = pd.to_datetime(context.dataset[context.timestamp_column], errors="coerce").dropna()
                    selected = dates[dates < split] if output == "discovery" else dates[dates >= split]
                    return (output, selected.min().isoformat(), selected.max().isoformat()) if not selected.empty else (output, None, None)
                result = observation_scope(producer, seen)
                if result[0] != "any":
                    return result
            return "any", None, None

        def signal_identity_for(step: Any) -> str | None:
            signal_ref = step.inputs.get("signal")
            producer = None
            if isinstance(signal_ref, Mapping) and isinstance(signal_ref.get("$ref"), str):
                producer_id = signal_ref["$ref"].split(".", 1)[0]
                producer = steps.get(producer_id)
            if producer is None and step.operation == "signal.evaluate":
                producer = step
            expression = producer.inputs.get("expression") if producer is not None else None
            return hashlib.sha256(json.dumps(
                expression, sort_keys=True, separators=(",", ":"), default=str
            ).encode("utf-8")).hexdigest() if expression is not None else None

        def metadata_for(value: pd.DataFrame | pd.Series, path: tuple[str, ...]) -> ScientificArtifactMetadata | None:
            if len(path) < 2 or path[0] not in steps:
                return None
            step, output_role = steps[path[0]], path[1]
            operation = step.operation
            if operation == "stats.cross_sectional_ic" and output_role == "daily_metrics":
                role = "daily_ic_series"
            elif operation == "p1.alpha.ic_statistics":
                role = "inference_result"
            elif operation == "stats.subgroup_ic" and output_role in {"summary", "daily_metrics"}:
                role = "conditional_result"
            elif operation == "validation.temporal_split" and output_role in {"discovery", "validation"}:
                role = "chronological_train_partition" if output_role == "discovery" else "chronological_validation_partition"
            elif operation == "signal.evaluate" and output_role == "signal":
                role = "predictive_signal"
            elif operation.startswith("p1.features.") and output_role == "data":
                role = "feature_panel"
            else:
                return None
            structural = "series" if isinstance(value, pd.Series) else "dataframe"
            row_domain = _artifact_row_domain(value, context)
            partition, observation_start, observation_end = observation_scope(step)
            if step.operation == "validation.temporal_split":
                partition = "discovery" if output_role == "discovery" else "validation" if output_role == "validation" else "any"
                scope_step = step
                split = pd.Timestamp(scope_step.inputs["split_date"])
                dates = pd.to_datetime(context.dataset[context.timestamp_column], errors="coerce").dropna()
                selected = dates[dates < split] if partition == "discovery" else dates[dates >= split]
                observation_start = selected.min().isoformat() if not selected.empty else None
                observation_end = selected.max().isoformat() if not selected.empty else None
            return ScientificArtifactMetadata(
                structural_type=structural, semantic_role=role,
                producing_experiment_id=experiment.experiment_id,
                producing_operation=operation, output_role=output_role,
                dataset_id=context.dataset_id, dataset_fingerprint=dataset_fingerprint,
                row_domain_identity=row_domain,
                signal_identity=(signal_identity_for(step)
                                 if role in {"predictive_signal", "daily_ic_series"} else None),
                target_identity=context.target_column if role in {"predictive_signal", "daily_ic_series", "inference_result", "conditional_result"} else None,
                prediction_horizon=(str(context.dataset.attrs.get("prediction_horizon"))
                                    if context.dataset.attrs.get("prediction_horizon") is not None else None),
                timestamp_column=context.timestamp_column, entity_column=context.entity_column,
                partition_provenance=partition,
                observation_start=observation_start,
                observation_end=observation_end,
                evaluation_scope=output_role if partition != "any" else "full_panel",
                availability_assumption=("dataset-declared; source point-in-time availability not independently verified"
                    if context.dataset.attrs.get("prediction_timing") or context.dataset.attrs.get("prediction_horizon") else None),
                scientific_parameters=dict(step.inputs),
                producing_templates=list(experiment.planning_trace.get("selected_templates", [])),
                consumed_artifact_ids=list(experiment.consumed_artifact_ids),
                input_roles={item["local_reference"]: item["input_role"]
                             for item in experiment.planning_trace.get("consumed_scientific_artifacts", [])},
            )

        def convert(value: Any, path: tuple[str, ...] = ()) -> Any:
            if isinstance(value, pd.DataFrame | pd.Series):
                stable_id = "artifact-" + uuid5(
                    NAMESPACE_URL, f"{experiment.experiment_id}:{'/'.join(path)}"
                ).hex
                reference = self.store.persist_frame(value, label="output", artifact_id=stable_id)
                metadata = metadata_for(value, path)
                if metadata is not None:
                    reference = reference.model_copy(update={"scientific_metadata": metadata})
                references.append(reference)
                return {
                    "artifact_id": reference.artifact_id,
                    "uri": reference.uri,
                    "media_type": reference.media_type,
                    "content_digest": reference.content_digest,
                    "retained": True,
                    "rows": len(value),
                    **({"scientific_metadata": metadata.model_dump(mode="json")} if metadata else {}),
                }
            if isinstance(value, Mapping):
                return {str(key): convert(item, (*path, str(key))) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [convert(item, (*path, str(index))) for index, item in enumerate(value)]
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
        # Keep verification memory bounded: live local model inference may leave little
        # commit available on small machines, while artifacts are streamed incrementally.
        for chunk in iter(lambda: source.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    try:
        values = pd.util.hash_pandas_object(frame, index=True, categorize=True).to_numpy().tobytes()
    except (TypeError, ValueError):
        return "unknown"
    contract = json.dumps({
        "columns": [str(item) for item in frame.columns],
        "dtypes": [str(item) for item in frame.dtypes],
        "index_dtype": str(frame.index.dtype),
        "prediction_horizon": (frame.attrs or {}).get("prediction_horizon"),
        "prediction_timing": (frame.attrs or {}).get("prediction_timing"),
    }, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.sha256(values)
    digest.update(contract)
    return digest.hexdigest()


def _artifact_row_domain(value: pd.DataFrame | pd.Series, context: ExecutionContext) -> str | None:
    try:
        timestamp = next((column for column in (context.timestamp_column, "date", "Date", "timestamp")
                          if column in value.columns), None) if isinstance(value, pd.DataFrame) else None
        if isinstance(value, pd.DataFrame) and timestamp is not None:
            columns = [timestamp]
            if context.entity_column and context.entity_column in value.columns:
                columns.append(context.entity_column)
            domain = value[columns]
        elif value.index.isin(context.dataset.index).all() and context.timestamp_column in context.dataset.columns:
            columns = [context.timestamp_column]
            if context.entity_column and context.entity_column in context.dataset.columns:
                columns.append(context.entity_column)
            domain = context.dataset.loc[value.index, columns]
        else:
            return None
        payload = pd.util.hash_pandas_object(domain, index=True, categorize=True).to_numpy().tobytes()
    except (KeyError, TypeError, ValueError):
        return None
    return hashlib.sha256(payload).hexdigest()


def _attach_scientific_metadata(
    value: Any, references: list[ArtifactReference]
) -> Any:
    by_id = {item.artifact_id: item for item in references if item.scientific_metadata is not None}
    if isinstance(value, Mapping):
        artifact_id = value.get("artifact_id")
        if artifact_id in by_id:
            reference = by_id[artifact_id]
            return {**value, "scientific_metadata": reference.scientific_metadata.model_dump(mode="json")}
        return {key: _attach_scientific_metadata(item, references) for key, item in value.items()}
    if isinstance(value, list):
        return [_attach_scientific_metadata(item, references) for item in value]
    return value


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
        "evidence_assessments": [item.model_dump(mode="json") for item in decision.evidence_assessments],
        "active_hypothesis_ids": decision.active_hypothesis_ids,
        "context_snapshot": decision.context_snapshot,
        "interpretation_payload": decision.interpretation_payload,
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
