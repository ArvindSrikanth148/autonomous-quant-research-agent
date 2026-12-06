"""Trusted execution-only dataset/resource identities and lineage propagation."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import pandas as pd

from quant_agent.research.operation_contracts import (
    LineageMode,
    OutputLineageRule,
    RuntimeConnectionEvidence,
    RuntimePortEvidence,
    _trusted_runtime_port,
)


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _values_identity(value: pd.DataFrame | pd.Series) -> str:
    hashed = pd.util.hash_pandas_object(value, index=True, categorize=True)
    return _digest(hashed.to_numpy().tobytes())


def resource_fingerprint(value: Any) -> str:
    if isinstance(value, (pd.DataFrame, pd.Series)):
        shape = {
            "columns": list(map(str, value.columns)) if isinstance(value, pd.DataFrame) else [str(value.name)],
            "dtypes": list(map(str, value.dtypes)) if isinstance(value, pd.DataFrame) else [str(value.dtype)],
            "index_dtype": str(value.index.dtype),
        }
        return _digest(json.dumps(shape, sort_keys=True).encode() + bytes.fromhex(_values_identity(value)))
    payload = json.dumps(value, sort_keys=True, allow_nan=False, default=str).encode()
    return _digest(payload)


def root_lineage(
    dataset: pd.DataFrame,
    *,
    dataset_id: str,
    dataset_fingerprint: str,
    timestamp_column: str,
    entity_column: str | None,
) -> RuntimePortEvidence:
    """Mint root evidence from the actual frame and prevalidated context fingerprint."""
    dates = pd.to_datetime(dataset[timestamp_column], errors="raise")
    entities = dataset[entity_column] if entity_column and entity_column in dataset else None
    date_id = _digest(pd.util.hash_pandas_object(dates, index=False).to_numpy().tobytes())
    entity_hashes = (
        pd.util.hash_pandas_object(entities.drop_duplicates(), index=False).to_numpy()
        if entities is not None else None
    )
    if entity_hashes is not None:
        sorted_entity_hashes = entity_hashes.copy()
        sorted_entity_hashes.sort()
        entity_id = _digest(sorted_entity_hashes.tobytes())
    else:
        entity_id = None
    row_hashes = [
        pd.util.hash_pandas_object(pd.Series(dataset.index), index=False).to_numpy().tobytes(),
        pd.util.hash_pandas_object(pd.Series(dates.to_numpy()), index=False).to_numpy().tobytes(),
    ]
    if entities is not None:
        row_hashes.append(pd.util.hash_pandas_object(pd.Series(entities.to_numpy()), index=False).to_numpy().tobytes())
    alignment_id = _digest(b"".join(row_hashes))
    roles = {"date": timestamp_column}
    if entity_column and entity_column in dataset:
        roles["entity"] = entity_column
    return _trusted_runtime_port(
        dataset_id=dataset_id,
        dataset_fingerprint=dataset_fingerprint,
        source_scope="execution_context_dataset",
        entity_universe_id=entity_id,
        row_alignment_id=alignment_id,
        date_index_id=date_id,
        start_date=dates.min().to_pydatetime(),
        end_date=dates.max().to_pydatetime(),
        schema_roles=roles,
        columns=tuple(map(str, dataset.columns)),
        column_types={str(c): str(t) for c, t in zip(dataset.columns, dataset.dtypes, strict=True)},
    )


def _observed_shape(value: Any) -> tuple[tuple[str, ...], dict[str, str]]:
    if isinstance(value, pd.DataFrame):
        return tuple(map(str, value.columns)), {
            str(c): str(dtype) for c, dtype in zip(value.columns, value.dtypes, strict=True)
        }
    return (), {}


def propagate_output_lineage(
    *,
    rule: OutputLineageRule | None,
    output: Any,
    resolved_inputs: Mapping[str, Any],
    input_lineage: Mapping[str, RuntimePortEvidence],
    context_lineage: RuntimePortEvidence,
    operation: str,
    split_date: Any = None,
    declared_schema: Any = None,
    context_dataset: pd.DataFrame | None = None,
    date_column: str | None = None,
) -> RuntimePortEvidence:
    """Apply declared policy; absent/unsupported policies return incomplete evidence."""
    columns, types = _observed_shape(output)
    declared_roles = {}
    if declared_schema is not None:
        declared_roles = {
            role: column for column, role in declared_schema.column_roles.items()
            if column in columns
        }
    # A partition policy names the date-column input explicitly. Preserve that
    # declared role on the split output even when the source column name is
    # dynamic and therefore cannot appear in the static output schema.
    if rule is not None and rule.date_column_input and date_column in columns:
        declared_roles.setdefault("date", date_column)
    if rule is None or rule.mode is LineageMode.UNKNOWN:
        return _trusted_runtime_port(columns=columns, column_types=types)
    parent = input_lineage.get(rule.input_name or "")
    if parent is None and rule.context_resource == "research_dataset":
        parent = context_lineage
    if rule.mode is LineageMode.MODEL:
        return _trusted_runtime_port(
            dataset_id=parent.dataset_id if parent else None,
            dataset_fingerprint=parent.dataset_fingerprint if parent else None,
            source_scope=parent.source_scope if parent else None,
            frozen_model=True,
            transform_ancestry=(*((parent.transform_ancestry) if parent else ()), operation),
        )
    if parent is None and rule.mode is LineageMode.PARTITION:
        literal = resolved_inputs.get(rule.input_name or "")
        if isinstance(literal, pd.DataFrame):
            observed_date_column = date_column or next(
                (column for column in ("Date", "timestamp", "date") if column in literal.columns),
                None,
            )
            dates = pd.to_datetime(literal[observed_date_column], errors="raise") if observed_date_column else None
            parent = _trusted_runtime_port(
                row_alignment_id=_values_identity(literal),
                date_index_id=(
                    _digest(pd.util.hash_pandas_object(dates, index=False).to_numpy().tobytes())
                    if dates is not None else None
                ),
                start_date=dates.min().to_pydatetime() if dates is not None and not dates.empty else None,
                end_date=dates.max().to_pydatetime() if dates is not None and not dates.empty else None,
                columns=tuple(map(str, literal.columns)),
                column_types={str(c): str(t) for c, t in zip(literal.columns, literal.dtypes, strict=True)},
            )
    if parent is None:
        return _trusted_runtime_port(columns=columns, column_types=types)

    common = {
        "dataset_id": parent.dataset_id,
        "dataset_fingerprint": parent.dataset_fingerprint,
        "source_scope": parent.source_scope,
        "entity_universe_id": parent.entity_universe_id,
        "schema_roles": {**dict(parent.schema_roles), **declared_roles},
        "columns": columns,
        "column_types": types,
        "observation_timing": parent.observation_timing,
        "transform_ancestry": (*parent.transform_ancestry, operation),
    }
    if (rule.mode is LineageMode.TRANSFORM and isinstance(output, pd.DataFrame)
            and operation.startswith("p1.features.")):
        # A transforming handler may reorder or reset its input index. Mint fresh
        # row/date identities from the actual output so later signal and target
        # consumers can prove they share this exact artifact.
        observed_date = resolved_inputs.get("date_column", date_column)
        observed_entity = resolved_inputs.get("group_column") or resolved_inputs.get("symbol_column")
        if declared_schema is not None:
            observed_date = declared_schema.date_column or observed_date
            observed_entity = declared_schema.entity_column or observed_entity
        if observed_date in output.columns:
            dates = pd.to_datetime(output[observed_date], errors="raise")
            common["date_index_id"] = _digest(
                pd.util.hash_pandas_object(dates, index=False).to_numpy().tobytes()
            )
            common["row_alignment_id"] = _digest(b"".join((
                pd.util.hash_pandas_object(pd.Series(output.index), index=False).to_numpy().tobytes(),
                pd.util.hash_pandas_object(pd.Series(dates.to_numpy()), index=False).to_numpy().tobytes(),
                pd.util.hash_pandas_object(pd.Series(output[observed_entity].to_numpy()), index=False).to_numpy().tobytes()
                if observed_entity in output.columns else b"",
            )))
            common["schema_roles"] = {**dict(parent.schema_roles), "date": observed_date}
            if observed_entity in output.columns:
                common["schema_roles"]["entity"] = observed_entity
                hashes = pd.util.hash_pandas_object(output[observed_entity].drop_duplicates(), index=False).to_numpy().copy()
                hashes.sort()
                common["entity_universe_id"] = _digest(hashes.tobytes())
            if not dates.empty:
                common["start_date"] = dates.min().to_pydatetime()
                common["end_date"] = dates.max().to_pydatetime()
    if isinstance(output, pd.DataFrame) and declared_schema is not None:
        date_column = declared_schema.date_column
        entity_column = declared_schema.entity_column
        if date_column and date_column in output.columns:
            output_dates = pd.to_datetime(output[date_column], errors="raise")
            common["date_index_id"] = _digest(
                pd.util.hash_pandas_object(output_dates, index=False).to_numpy().tobytes()
            )
            if not output_dates.empty:
                common["start_date"] = output_dates.min().to_pydatetime()
                common["end_date"] = output_dates.max().to_pydatetime()
        if entity_column and entity_column in output.columns:
            entity_hashes = pd.util.hash_pandas_object(
                output[entity_column].drop_duplicates(), index=False
            ).to_numpy().copy()
            entity_hashes.sort()
            common["entity_universe_id"] = _digest(entity_hashes.tobytes())
    if rule.mode is LineageMode.PRESERVE:
        if isinstance(output, (pd.DataFrame, pd.Series)):
            source = resolved_inputs.get(rule.input_name or "")
            if source is None and rule.context_resource == "research_dataset":
                source = context_dataset
            if isinstance(source, (pd.DataFrame, pd.Series)) and output.index.equals(source.index):
                values_preserved = True
                if isinstance(output, pd.DataFrame) and isinstance(source, pd.DataFrame):
                    shared_columns = [column for column in source.columns if column in output.columns]
                    values_preserved = bool(shared_columns) and source[shared_columns].equals(output[shared_columns])
                if values_preserved:
                    return _trusted_runtime_port(
                        **common, row_alignment_id=parent.row_alignment_id,
                        date_index_id=parent.date_index_id,
                    )
        return _trusted_runtime_port(**common)
    if rule.mode is LineageMode.PARTITION and isinstance(output, pd.DataFrame):
        ts_col = date_column or (
            "timestamp" if "timestamp" in output.columns
            else "Date" if "Date" in output.columns
            else None
        )
        dates = pd.to_datetime(output[ts_col], errors="raise") if ts_col else None
        role = rule.partition_role
        split_key = json.dumps(
            [parent.dataset_fingerprint, parent.row_alignment_id, str(split_date)],
            separators=(",", ":"),
        )
        split_id = _digest(split_key.encode())
        return _trusted_runtime_port(
            **common,
            row_alignment_id=_values_identity(output),
            date_index_id=_digest(pd.util.hash_pandas_object(dates, index=False).to_numpy().tobytes()) if dates is not None else None,
            split_id=split_id,
            split_ancestry=(*parent.split_ancestry, split_id),
            partition_role=(
                "validation" if parent.partition_role == "train" and role == "validation"
                else "test" if parent.partition_role == "validation" and role == "validation"
                else "validation" if parent.partition_role == "validation" and role == "train"
                else role
            ),
            start_date=dates.min().to_pydatetime() if dates is not None and not dates.empty else None,
            end_date=dates.max().to_pydatetime() if dates is not None and not dates.empty else None,
        )
    # Transform, aggregate, or otherwise non-row-preserving values get a new identity.
    alignment = common.get("row_alignment_id")
    if alignment is None and isinstance(output, (pd.DataFrame, pd.Series)):
        alignment = _values_identity(output)
    date_index_id = common.get("date_index_id")
    if isinstance(output, pd.Series) and pd.api.types.is_datetime64_any_dtype(output.index.dtype):
        dates = pd.to_datetime(output.index, errors="raise")
        date_index_id = _digest(pd.util.hash_pandas_object(dates, index=False).to_numpy().tobytes())
    common["date_index_id"] = date_index_id
    common["row_alignment_id"] = alignment
    return _trusted_runtime_port(**common)


def connection_evidence(
    producer: RuntimePortEvidence | None,
    consumer: RuntimePortEvidence | None,
    related_inputs: Mapping[str, RuntimePortEvidence] | None = None,
) -> RuntimeConnectionEvidence:
    return RuntimeConnectionEvidence(producer, consumer, related_inputs or {})


__all__ = ["root_lineage", "propagate_output_lineage", "connection_evidence", "resource_fingerprint"]
