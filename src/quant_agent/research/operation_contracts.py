"""Optional semantic port contracts and conservative connection diagnostics.

Contracts are descriptive metadata. Evaluating a connection never resolves a plan
reference, invokes an operation, or changes the registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from collections.abc import Mapping
from types import MappingProxyType


class CompatibilityStatus(StrEnum):
    CONFIRMED = "CONFIRMED"
    POTENTIAL = "POTENTIAL"
    INCOMPATIBLE = "INCOMPATIBLE"


@dataclass(frozen=True)
class DataFrameSchemaContract:
    """Known/required tabular columns; dynamic schemas remain explicitly open."""

    required_columns: tuple[str, ...] = ()
    produced_columns: tuple[str, ...] = ()
    column_roles: Mapping[str, str] = field(default_factory=dict)
    required_column_roles: tuple[str, ...] = ()
    date_column: str | None = None
    entity_column: str | None = None
    index_structure: str | None = None
    frequency: str | None = None
    dynamic_columns: bool = False
    required_column_types: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for label, values in (
            ("required_columns", self.required_columns),
            ("produced_columns", self.produced_columns),
            ("required_column_roles", self.required_column_roles),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{label} must contain unique values")
        if any(not column or not role for column, role in self.column_roles.items()):
            raise ValueError("column_roles must map non-empty column names to non-empty roles")
        if self.produced_columns and set(self.column_roles) - set(self.produced_columns):
            raise ValueError("column_roles may describe only declared produced columns")
        object.__setattr__(self, "column_roles", MappingProxyType(dict(self.column_roles)))
        if any(not column or not value_type for column, value_type in self.required_column_types.items()):
            raise ValueError("required_column_types must map non-empty names and types")
        object.__setattr__(
            self, "required_column_types", MappingProxyType(dict(self.required_column_types))
        )


class LineageMode(StrEnum):
    PRESERVE = "preserve"
    TRANSFORM = "transform"
    PARTITION = "partition"
    AGGREGATE = "aggregate"
    MODEL = "model"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class OutputLineageRule:
    """Generic lineage policy declared for one operation output."""

    mode: LineageMode
    input_name: str | None = None
    context_resource: str | None = None
    semantic_role: str | None = None
    partition_role: str | None = None
    split_date_input: str | None = None
    date_column_input: str | None = None


@dataclass(frozen=True)
class LineagePolicy:
    outputs: Mapping[str, OutputLineageRule] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(not isinstance(value, OutputLineageRule) for value in self.outputs.values()):
            raise TypeError("lineage policy outputs must contain OutputLineageRule values")
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))


@dataclass(frozen=True)
class LineageContract:
    """Lineage facts/requirements; concrete IDs arrive as runtime evidence."""

    same_dataset: bool = False
    same_entity_universe: bool = False
    same_row_alignment: bool = False
    same_date_index: bool = False
    requires_split_provenance: bool = False
    partition_role: str | None = None
    same_split_as: str | None = None
    chronologically_before: str | None = None
    source_scope: str | None = None
    # Optional peer input used for multi-input alignment checks (e.g. returns/factors).
    same_as: str | None = None


@dataclass(frozen=True)
class TemporalContract:
    """Observable temporal facts and consumer constraints, without inference."""

    observation_timing: str | None = None
    accepted_observation_timings: tuple[str, ...] = ()
    partition_role: str | None = None
    requires_frozen_model: bool = False
    frozen_model: bool | None = None


@dataclass(frozen=True)
class PortContract:
    """Structural, semantic, schema, lineage, and temporal port metadata."""

    structural_type: str | None = None
    semantic_role: str | None = None
    dataframe_schema: DataFrameSchemaContract | None = None
    lineage: LineageContract = field(default_factory=LineageContract)
    temporal: TemporalContract = field(default_factory=TemporalContract)
    accepted_semantic_roles: tuple[str, ...] = ()
    require_runtime_confirmation: bool = False

    def __post_init__(self) -> None:
        if self.structural_type not in {None, "series", "dataframe", "mapping", "scalar"}:
            raise ValueError(f"unsupported contract structural_type: {self.structural_type!r}")
        if self.dataframe_schema is not None and self.structural_type not in {None, "dataframe"}:
            raise ValueError("dataframe_schema requires structural_type='dataframe'")


@dataclass(frozen=True)
class RuntimePortEvidence:
    """Concrete identities observed for one value at runtime or by a caller."""

    dataset_id: str | None = None
    entity_universe_id: str | None = None
    row_alignment_id: str | None = None
    date_index_id: str | None = None
    split_id: str | None = None
    split_ancestry: tuple[str, ...] = ()
    partition_role: str | None = None
    start_date: datetime | str | None = None
    end_date: datetime | str | None = None
    schema_roles: Mapping[str, str] = field(default_factory=dict)
    observation_timing: str | None = None
    frozen_model: bool | None = None
    dataset_fingerprint: str | None = None
    source_scope: str | None = None
    columns: tuple[str, ...] = ()
    column_types: Mapping[str, str] = field(default_factory=dict)
    transform_ancestry: tuple[str, ...] = ()
    _trust_seal: object | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_roles", MappingProxyType(dict(self.schema_roles)))
        object.__setattr__(self, "column_types", MappingProxyType(dict(self.column_types)))
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "transform_ancestry", tuple(self.transform_ancestry))
        object.__setattr__(self, "split_ancestry", tuple(self.split_ancestry))

    @property
    def is_trusted(self) -> bool:
        return self._trust_seal is _RUNTIME_TRUST_SEAL


_RUNTIME_TRUST_SEAL = object()


def _trusted_runtime_port(**values: object) -> RuntimePortEvidence:
    """Internal runtime-only minting; unsealed caller evidence remains diagnostic."""
    evidence = RuntimePortEvidence(**values)
    object.__setattr__(evidence, "_trust_seal", _RUNTIME_TRUST_SEAL)
    return evidence


@dataclass(frozen=True)
class RuntimeConnectionEvidence:
    """Runtime identities for an edge and any related consumer inputs."""

    producer: RuntimePortEvidence | None = None
    consumer: RuntimePortEvidence | None = None
    related_inputs: Mapping[str, RuntimePortEvidence] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "related_inputs", MappingProxyType(dict(self.related_inputs)))


@dataclass(frozen=True)
class CompatibilityResult:
    status: CompatibilityStatus
    matched_constraints: tuple[str, ...] = ()
    missing_evidence: tuple[str, ...] = ()
    incompatibilities: tuple[str, ...] = ()
    requires_runtime_metadata: bool = False
    explanation: str = ""


def _date(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def evaluate_compatibility(
    producer: PortContract,
    consumer: PortContract,
    runtime_metadata: RuntimeConnectionEvidence | None = None,
    *,
    require_trusted: bool = False,
) -> CompatibilityResult:
    """Conservatively evaluate one output-to-input edge from declared evidence."""
    matched: list[str] = []
    missing: list[str] = []
    invalid: list[str] = []
    runtime = runtime_metadata or RuntimeConnectionEvidence()
    if require_trusted:
        producer_runtime = runtime.producer if runtime.producer and runtime.producer.is_trusted else None
        consumer_runtime = runtime.consumer if runtime.consumer and runtime.consumer.is_trusted else None
        related = {
            key: item for key, item in runtime.related_inputs.items() if item.is_trusted
        }
        runtime = RuntimeConnectionEvidence(producer_runtime, consumer_runtime, related)
    p_runtime, c_runtime = runtime.producer, runtime.consumer

    if producer.structural_type and consumer.structural_type:
        if producer.structural_type != consumer.structural_type:
            invalid.append(
                f"structural type {producer.structural_type!r} does not match "
                f"{consumer.structural_type!r}"
            )
        else:
            matched.append(f"structural type: {producer.structural_type}")
    else:
        missing.append("producer and consumer structural types")

    effective_producer_role = producer.semantic_role
    if p_runtime is not None and p_runtime.is_trusted and p_runtime.partition_role:
        effective_producer_role = f"chronological_{p_runtime.partition_role}_partition"
    if consumer.semantic_role:
        if not effective_producer_role:
            missing.append(f"producer semantic role required: {consumer.semantic_role}")
        elif effective_producer_role == consumer.semantic_role:
            matched.append(f"semantic role: {consumer.semantic_role}")
        elif effective_producer_role in consumer.accepted_semantic_roles:
            matched.append(f"accepted semantic role: {effective_producer_role}")
        else:
            invalid.append(
                f"semantic role {effective_producer_role!r} does not match "
                f"{consumer.semantic_role!r}"
            )
    else:
        missing.append("consumer semantic role or other non-type compatibility evidence")

    p_schema, c_schema = producer.dataframe_schema, consumer.dataframe_schema
    if consumer.structural_type == "dataframe" and c_schema:
        if p_schema is None:
            missing.append("producer DataFrame schema")
        else:
            for column in c_schema.required_columns:
                if column in p_schema.produced_columns:
                    matched.append(f"required column: {column}")
                elif p_schema.dynamic_columns:
                    missing.append(f"runtime schema confirmation for column: {column}")
                else:
                    invalid.append(f"producer cannot provide required column: {column}")
            for role in c_schema.required_column_roles:
                declared_column = next(
                    (column for column, declared_role in p_schema.column_roles.items()
                     if declared_role == role), None
                )
                if declared_column is not None:
                    if p_runtime is not None and p_runtime.columns and declared_column not in p_runtime.columns:
                        invalid.append(
                            f"runtime DataFrame is missing column {declared_column!r} for role {role!r}"
                        )
                    else:
                        matched.append(f"column role: {role}")
                elif runtime.producer is not None and role in runtime.producer.schema_roles:
                    matched.append(f"runtime column role: {role}")
                elif p_schema.dynamic_columns:
                    missing.append(f"runtime schema role: {role}")
                else:
                    invalid.append(f"producer cannot provide required column role: {role}")
            for column, expected_type in c_schema.required_column_types.items():
                if p_runtime is None or not p_runtime.column_types:
                    missing.append(f"runtime type for column: {column}")
                elif column not in p_runtime.column_types:
                    invalid.append(f"runtime DataFrame is missing typed column: {column}")
                elif p_runtime.column_types[column] != expected_type:
                    invalid.append(
                        f"column {column!r} type {p_runtime.column_types[column]!r} "
                        f"does not match {expected_type!r}"
                    )
            for label, p_value, c_value in (
                ("date column", p_schema.date_column, c_schema.date_column),
                ("entity column", p_schema.entity_column, c_schema.entity_column),
                ("index structure", p_schema.index_structure, c_schema.index_structure),
                ("frequency", p_schema.frequency, c_schema.frequency),
            ):
                if c_value is None:
                    continue
                if p_value is None:
                    missing.append(f"producer {label}")
                elif p_value != c_value:
                    invalid.append(f"{label} {p_value!r} does not match {c_value!r}")
                else:
                    matched.append(f"{label}: {c_value}")

    p_lineage, c_lineage = producer.lineage, consumer.lineage
    if c_lineage.source_scope:
        if p_runtime is None or p_runtime.source_scope is None:
            missing.append(f"trusted source scope: {c_lineage.source_scope}")
        elif p_runtime.source_scope != c_lineage.source_scope:
            invalid.append(
                f"source scope {p_runtime.source_scope!r} does not match "
                f"{c_lineage.source_scope!r}"
            )
        else:
            matched.append(f"source scope: {c_lineage.source_scope}")
    for field_name, label in (
        ("dataset_id", "dataset lineage"),
        ("entity_universe_id", "entity-universe lineage"),
        ("row_alignment_id", "row-alignment identity"),
        ("date_index_id", "date-index identity"),
    ):
        if not getattr(c_lineage, {
            "dataset_id": "same_dataset",
            "entity_universe_id": "same_entity_universe",
            "row_alignment_id": "same_row_alignment",
            "date_index_id": "same_date_index",
        }[field_name]):
            continue
        left = getattr(p_runtime, field_name) if p_runtime else None
        right = getattr(c_runtime, field_name) if c_runtime else None
        if left is None or right is None:
            missing.append(label)
        elif left != right:
            invalid.append(f"{label} differs ({left!r} vs {right!r})")
        else:
            matched.append(f"matching {label}")

    if c_lineage.same_as:
        peer = runtime.related_inputs.get(c_lineage.same_as)
        if p_runtime is None or peer is None:
            missing.append(f"runtime lineage for related input {c_lineage.same_as}")
        else:
            for required, field_name, label in (
                (c_lineage.same_dataset, "dataset_id", "dataset lineage"),
                (c_lineage.same_entity_universe, "entity_universe_id", "entity-universe lineage"),
                (c_lineage.same_row_alignment, "row_alignment_id", "row-alignment identity"),
                (c_lineage.same_date_index, "date_index_id", "date-index identity"),
            ):
                if not required:
                    continue
                left, right = getattr(p_runtime, field_name), getattr(peer, field_name)
                if left is None or right is None:
                    missing.append(f"{label} for related input {c_lineage.same_as}")
                elif left != right:
                    invalid.append(f"{label} differs from related input {c_lineage.same_as}")
                else:
                    matched.append(f"matching {label} with related input {c_lineage.same_as}")

    if c_lineage.requires_split_provenance or c_lineage.partition_role or c_lineage.same_split_as:
        if p_runtime is None or not p_runtime.split_id:
            missing.append("chronological split provenance")
        else:
            expected_role = c_lineage.partition_role
            if expected_role and p_runtime.partition_role is None:
                missing.append("runtime chronological partition role")
            elif expected_role and p_runtime.partition_role != expected_role:
                invalid.append(
                    f"partition role {p_runtime.partition_role!r} does not match {expected_role!r}"
                )
            elif expected_role:
                matched.append(f"partition role: {expected_role}")
            if c_lineage.same_split_as:
                peer = runtime.related_inputs.get(c_lineage.same_split_as)
                if peer is None or not peer.split_id:
                    missing.append(f"split provenance for related input {c_lineage.same_split_as}")
                else:
                    left_ancestry = p_runtime.split_ancestry
                    right_ancestry = peer.split_ancestry
                    if left_ancestry and right_ancestry:
                        shared = (
                            left_ancestry[:len(right_ancestry)] == right_ancestry
                            or right_ancestry[:len(left_ancestry)] == left_ancestry
                        )
                    else:
                        shared = peer.split_id == p_runtime.split_id
                    if not shared:
                        invalid.append("training and validation inputs have different split ancestry")
                    else:
                        matched.append("shared chronological split ancestry")
                if peer is not None and p_runtime.dataset_id and peer.dataset_id:
                    if p_runtime.dataset_id != peer.dataset_id:
                        invalid.append(
                            "training and validation inputs come from different datasets"
                        )
                    else:
                        matched.append("same dataset across related partitions")
            if c_lineage.chronologically_before:
                peer = runtime.related_inputs.get(c_lineage.chronologically_before)
                producer_end = _date(p_runtime.end_date)
                peer_start = _date(peer.start_date) if peer else None
                if p_runtime.end_date is not None and producer_end is None:
                    invalid.append("malformed producer partition boundary timestamp")
                if peer is not None and peer.start_date is not None and peer_start is None:
                    invalid.append("malformed related partition boundary timestamp")
                if producer_end is None or peer_start is None:
                    missing.append("chronological partition boundaries")
                else:
                    try:
                        out_of_order = producer_end >= peer_start
                    except TypeError:
                        invalid.append(
                            "partition boundary timestamps use incompatible timezone information"
                        )
                        out_of_order = False
                    if out_of_order:
                        invalid.append(
                            "training partition must end strictly before validation begins"
                        )
                    else:
                        matched.append("strict chronological partition ordering")

    p_temporal, c_temporal = producer.temporal, consumer.temporal
    if c_temporal.accepted_observation_timings:
        timing = p_temporal.observation_timing
        if timing is None and p_runtime:
            timing = p_runtime.observation_timing
        if timing is None:
            missing.append("producer observation-availability timing")
        elif timing not in c_temporal.accepted_observation_timings:
            invalid.append(f"observation timing {timing!r} is not accepted by consumer")
        else:
            matched.append(f"observation timing: {timing}")
    if c_temporal.requires_frozen_model:
        frozen = p_temporal.frozen_model
        if frozen is None and p_runtime:
            frozen = p_runtime.frozen_model
        if frozen is None:
            missing.append("frozen-model evidence")
        elif not frozen:
            invalid.append("consumer requires a frozen model")
        else:
            matched.append("frozen model")

    if invalid:
        status = CompatibilityStatus.INCOMPATIBLE
    elif missing:
        status = CompatibilityStatus.POTENTIAL
    else:
        status = CompatibilityStatus.CONFIRMED
    explanation = {
        CompatibilityStatus.CONFIRMED: (
            "All declared structural, semantic, schema, lineage, and temporal "
            "constraints are evidenced."
        ),
        CompatibilityStatus.POTENTIAL: (
            "No contradiction is known, but required contract or runtime evidence is missing."
        ),
        CompatibilityStatus.INCOMPATIBLE: (
            "One or more declared connection constraints are explicitly violated."
        ),
    }[status]
    return CompatibilityResult(
        status=status,
        matched_constraints=tuple(matched),
        missing_evidence=tuple(missing),
        incompatibilities=tuple(invalid),
        requires_runtime_metadata=bool(missing),
        explanation=explanation,
    )


__all__ = [
    "CompatibilityResult", "CompatibilityStatus", "DataFrameSchemaContract",
    "LineageContract", "PortContract", "RuntimeConnectionEvidence",
    "RuntimePortEvidence", "TemporalContract", "evaluate_compatibility",
]
