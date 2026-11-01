"""Application boundary joining dynamic planning to the trusted research lifecycle."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import pandas as pd

from quant_agent.research.dynamic_plan_composer import DynamicPlanComposer
from quant_agent.research.experiment_executor import ExecutionContext
from quant_agent.research.operation_registry import OperationRegistry
from quant_agent.research.plan_validator import validate_plan
from quant_agent.research.research_lifecycle import (
    ResearchLifecycle,
    ResearchLifecycleError,
)
from quant_agent.schemas.execution import ExperimentPlan
from quant_agent.schemas.research_records import ResearchSessionRecord


@dataclass(frozen=True)
class PreparedResearchPlan:
    """A plan plus consistency digests captured against the compose-time inputs."""

    plan: ExperimentPlan
    dataset_fingerprint: str
    registry_fingerprint: str


class ResearchRequestService:
    """Compose plans against session inputs and submit only through its lifecycle."""

    def __init__(
        self,
        lifecycle: ResearchLifecycle,
        model: Any,
        *,
        max_tool_calls: int = 3,
        max_repair_attempts: int = 2,
    ) -> None:
        if not isinstance(lifecycle, ResearchLifecycle):
            raise TypeError("lifecycle must be a ResearchLifecycle")
        self._lifecycle = lifecycle
        self._model = model
        self._max_tool_calls = max_tool_calls
        self._max_repair_attempts = max_repair_attempts

    @property
    def lifecycle(self) -> ResearchLifecycle:
        """Expose the execution boundary for graph nodes; never expose executor dispatch."""
        return self._lifecycle

    def prepare_plan(
        self,
        session_id: str,
        *,
        objective: str,
        context: str,
        execution_context: ExecutionContext,
        idempotency_key: str | None = None,
    ) -> PreparedResearchPlan:
        """Compose against a defensive dataset snapshot without executing or persisting."""
        self._validate_request(
            session_id=session_id,
            objective=objective,
            context=context,
            execution_context=execution_context,
            hypothesis_ids=None,
            idempotency_key=idempotency_key,
        )
        session = self._lifecycle.get(session_id)
        self._ensure_session_dataset(session, execution_context)
        registry = self._trusted_registry()
        snapshot = _snapshot_execution_context(execution_context)
        prepared = PreparedResearchPlan(
            plan=DynamicPlanComposer(
                self._model,
                registry,
                max_tool_calls=self._max_tool_calls,
                max_repair_attempts=self._max_repair_attempts,
            ).compose(
                objective=objective,
                context=context,
                dataset=snapshot.dataset,
                feature_columns=snapshot.feature_columns,
                dataset_id=snapshot.dataset_id,
            ),
            dataset_fingerprint=fingerprint_execution_context(snapshot),
            registry_fingerprint=fingerprint_registry(registry),
        )
        return PreparedResearchPlan(
            plan=_with_idempotency_identity(prepared.plan, session_id, idempotency_key),
            dataset_fingerprint=prepared.dataset_fingerprint,
            registry_fingerprint=prepared.registry_fingerprint,
        )

    def validate_prepared_plan(
        self,
        session_id: str,
        prepared: PreparedResearchPlan,
        execution_context: ExecutionContext,
    ) -> None:
        """Recheck compose-time dataset and registry identity before lifecycle submission."""
        if not isinstance(prepared, PreparedResearchPlan):
            raise TypeError("prepared must be a PreparedResearchPlan")
        if not isinstance(execution_context, ExecutionContext):
            raise TypeError("execution_context must be an ExecutionContext")
        session = self._lifecycle.get(session_id)
        self._ensure_session_dataset(session, execution_context)
        registry = self._trusted_registry()
        if fingerprint_execution_context(execution_context) != prepared.dataset_fingerprint:
            raise ResearchLifecycleError(
                "execution dataset or feature contract changed after plan composition"
            )
        if fingerprint_registry(registry) != prepared.registry_fingerprint:
            raise ResearchLifecycleError(
                "trusted operation registry changed after plan composition"
            )
        if prepared.plan.dataset_id != execution_context.dataset_id:
            raise ResearchLifecycleError(
                "prepared plan dataset_id does not match execution dataset"
            )
        validate_plan(
            prepared.plan,
            registry,
            dataset=execution_context.dataset,
            feature_columns=execution_context.feature_columns,
        )

    def execute_prepared_plan(
        self,
        session_id: str,
        prepared: PreparedResearchPlan,
        execution_context: ExecutionContext,
        *,
        hypothesis_ids: list[str],
        objective: str,
        assumptions: list[str] | None = None,
        idempotency_key: str | None = None,
    ) -> ResearchSessionRecord:
        """Submit an already composed plan through lifecycle.execute, with safe recovery.

        A repeated key never dispatches a second execution. An existing terminal experiment is
        returned from session state; a lingering running record is reconciled through the
        lifecycle's recovery API and returned as failed.
        """
        self._validate_request(
            session_id=session_id,
            objective=objective,
            context="",
            execution_context=execution_context,
            hypothesis_ids=hypothesis_ids,
            idempotency_key=idempotency_key,
        )
        self.validate_prepared_plan(session_id, prepared, execution_context)
        plan = _with_idempotency_identity(prepared.plan, session_id, idempotency_key)
        if plan.experiment_id != prepared.plan.experiment_id:
            raise ResearchLifecycleError(
                "prepared plan experiment identity does not match idempotency key"
            )

        current = self._lifecycle.get(session_id)
        existing = next(
            (item for item in current.experiments if item.experiment_id == str(plan.experiment_id)),
            None,
        )
        if existing is not None:
            if (
                existing.plan.model_dump(mode="json") != plan.model_dump(mode="json")
                or existing.objective != objective
                or existing.hypothesis_ids != hypothesis_ids
                or existing.input_dataset_ids != [execution_context.dataset_id]
            ):
                raise ResearchLifecycleError(
                    "idempotency key already belongs to a different experiment request"
                )
            if existing.execution_status == "running":
                return self._lifecycle.recover_incomplete(
                    session_id, experiment_id=existing.experiment_id
                )
            return current

        return self._lifecycle.execute(
            session_id,
            plan,
            _snapshot_execution_context(execution_context),
            hypothesis_ids=hypothesis_ids,
            objective=objective,
            assumptions=assumptions,
        )

    def compose_and_execute(
        self,
        session_id: str,
        *,
        objective: str,
        context: str,
        execution_context: ExecutionContext,
        hypothesis_ids: list[str],
        assumptions: list[str] | None = None,
        idempotency_key: str | None = None,
    ) -> ResearchSessionRecord:
        """Backward-compatible compose-and-submit convenience method."""
        self._validate_request(
            session_id=session_id,
            objective=objective,
            context=context,
            execution_context=execution_context,
            hypothesis_ids=hypothesis_ids,
            idempotency_key=idempotency_key,
        )
        prepared = self.prepare_plan(
            session_id,
            objective=objective,
            context=context,
            execution_context=execution_context,
            idempotency_key=idempotency_key,
        )
        return self.execute_prepared_plan(
            session_id,
            prepared,
            execution_context,
            hypothesis_ids=hypothesis_ids,
            objective=objective,
            assumptions=assumptions,
            idempotency_key=idempotency_key,
        )

    def _trusted_registry(self) -> OperationRegistry:
        registry = self._lifecycle.operation_registry
        if not isinstance(registry, OperationRegistry):
            raise ResearchLifecycleError("lifecycle executor has no trusted operation registry")
        return registry

    @staticmethod
    def _ensure_session_dataset(
        session: ResearchSessionRecord, execution_context: ExecutionContext
    ) -> None:
        if execution_context.dataset_id not in {
            reference.dataset_id for reference in session.dataset_references
        }:
            raise ResearchLifecycleError(
                "execution dataset is not declared by the requested research session"
            )

    @staticmethod
    def _validate_request(
        *,
        session_id: str,
        objective: str,
        context: str,
        execution_context: ExecutionContext,
        hypothesis_ids: list[str] | None,
        idempotency_key: str | None,
    ) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if not isinstance(objective, str) or len(objective.strip()) < 10:
            raise ValueError("objective must contain at least 10 non-whitespace characters")
        if not isinstance(context, str):
            raise TypeError("context must be a string")
        if not isinstance(execution_context, ExecutionContext):
            raise TypeError("execution_context must be an ExecutionContext")
        if hypothesis_ids is not None and (
            not isinstance(hypothesis_ids, list) or not hypothesis_ids
        ):
            raise ValueError("hypothesis_ids must be a non-empty list")
        if idempotency_key is not None and (
            not isinstance(idempotency_key, str) or not idempotency_key.strip()
        ):
            raise ValueError("idempotency_key must be a non-empty string when supplied")


def _snapshot_execution_context(context: ExecutionContext) -> ExecutionContext:
    return ExecutionContext(
        dataset=context.dataset.copy(deep=True),
        dataset_id=context.dataset_id,
        feature_columns=list(context.feature_columns),
        target_column=context.target_column,
        timestamp_column=context.timestamp_column,
        entity_column=context.entity_column,
        metadata=deepcopy(context.metadata),
    )


def fingerprint_execution_context(context: ExecutionContext) -> str:
    """Fingerprint dataset values and their execution contract without checkpointing the frame."""
    try:
        row_hash = pd.util.hash_pandas_object(context.dataset, index=True, categorize=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("execution dataset must contain hashable scalar values") from exc
    contract = {
        "dataset_id": context.dataset_id,
        "columns": [str(column) for column in context.dataset.columns],
        "dtypes": [str(dtype) for dtype in context.dataset.dtypes],
        "index_dtype": str(context.dataset.index.dtype),
        "feature_columns": context.feature_columns,
        "target_column": context.target_column,
        "timestamp_column": context.timestamp_column,
        "entity_column": context.entity_column,
    }
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode("utf-8"))
    digest.update(row_hash.to_numpy().tobytes())
    return digest.hexdigest()


def fingerprint_registry(registry: OperationRegistry) -> str:
    """Fingerprint current registered names, contracts, and handler identities."""
    definitions = []
    for name in registry.names():
        definition = registry.get(name)
        handler = definition.handler
        definitions.append(
            {
                "name": definition.name,
                "description": definition.description,
                "required_inputs": sorted(definition.required_inputs),
                "optional_inputs": sorted(definition.optional_inputs),
                "output_keys": sorted(definition.output_keys),
                "input_types": dict(sorted(definition.input_types.items())),
                "output_types": dict(sorted(definition.output_types.items())),
                "allow_dynamic_output_keys": definition.allow_dynamic_output_keys,
                "handler": [
                    getattr(handler, "__module__", type(handler).__module__),
                    getattr(handler, "__qualname__", type(handler).__qualname__),
                ],
            }
        )
    payload = json.dumps(definitions, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _with_idempotency_identity(
    plan: ExperimentPlan, session_id: str, idempotency_key: str | None
) -> ExperimentPlan:
    if idempotency_key is None:
        return plan
    return plan.model_copy(
        update={"experiment_id": _idempotency_experiment_id(session_id, idempotency_key)}
    )


def _idempotency_experiment_id(session_id: str, idempotency_key: str) -> UUID:
    experiment_id = uuid5(
        NAMESPACE_URL,
        f"quant-agent:{session_id}:{idempotency_key.strip()}",
    )
    return experiment_id


__all__ = [
    "PreparedResearchPlan",
    "ResearchRequestService",
    "fingerprint_execution_context",
    "fingerprint_registry",
]
