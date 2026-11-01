
"""Load and normalize datasets described by DatasetSpec."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from quant_agent.schemas.dataset import (
    DatasetFormat,
    DatasetSpec,
    TargetMode,
)


CANONICAL_TIMESTAMP = "timestamp"
CANONICAL_ENTITY = "entity"


def _resolve_dataset_path(
    path: Path,
    base_dir: Path | None,
) -> Path:
    """Resolve a dataset path and verify that it exists."""
    if path.is_absolute():
        resolved = path.resolve()
    elif base_dir is not None:
        resolved = (base_dir / path).resolve()
    else:
        resolved = path.resolve()

    if not resolved.is_file():
        raise FileNotFoundError(f"Dataset file not found: {resolved}")

    return resolved


def _read_source(
    path: Path,
    file_format: DatasetFormat,
) -> pd.DataFrame:
    """Read a supported dataset format into a DataFrame."""
    if file_format == DatasetFormat.CSV:
        df = pd.read_csv(path)
    elif file_format == DatasetFormat.PARQUET:
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported dataset format: {file_format!r}")

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Dataset reader did not return a DataFrame.")

    if df.empty:
        raise ValueError("The dataset contains no rows.")

    if not df.columns.is_unique:
        raise ValueError("The dataset contains duplicate column names.")

    return df


def _select_feature_columns(
    df: pd.DataFrame,
    spec: DatasetSpec,
) -> list[str]:
    """Validate configured features or infer eligible numeric features."""
    reserved_source_columns = {
        spec.timestamp_column,
        spec.entity_column,
        spec.target_column,
        spec.target_name,
    }
    reserved_source_columns.discard(None)

    if spec.feature_columns:
        features = list(spec.feature_columns)
        missing = set(features).difference(df.columns)

        if missing:
            raise ValueError(
                f"Configured feature columns are missing: {sorted(missing)}"
            )
    else:
        features = [
            column
            for column in df.select_dtypes(include="number").columns
            if column not in reserved_source_columns
            and not is_bool_dtype(df[column].dtype)
        ]

    for column in features:
        if column in reserved_source_columns:
            raise ValueError(
                f"Feature {column!r} conflicts with a reserved column."
            )

        if not is_numeric_dtype(df[column].dtype):
            raise ValueError(
                f"Feature column {column!r} must be numeric."
            )

        if is_bool_dtype(df[column].dtype):
            raise ValueError(
                f"Feature column {column!r} cannot be boolean."
            )

    if not features:
        raise ValueError(
            "No eligible numeric features were found. Configure "
            "feature_columns explicitly or provide numeric source columns."
        )

    return features


def _construct_target(
    df: pd.DataFrame,
    spec: DatasetSpec,
) -> pd.Series:
    """Use an existing target or derive next-observation returns per entity."""
    if spec.target_mode == TargetMode.EXISTING_COLUMN:
        assert spec.target_column is not None

        target = pd.to_numeric(
            df[spec.target_column],
            errors="raise",
        )
        return target.astype(float)

    if spec.target_mode == TargetMode.NEXT_PERIOD_RETURN:
        assert spec.price_column is not None
        assert spec.entity_column is not None

        prices = pd.to_numeric(
            df[spec.price_column],
            errors="raise",
        )

        next_prices = prices.groupby(
            df[spec.entity_column],
            sort=False,
        ).shift(-1)

        # A return is undefined when the current price is missing or zero,
        # or when the next observation for the same entity does not exist.
        target = next_prices.div(prices).sub(1.0)
        target = target.where(
            prices.notna() & prices.ne(0) & next_prices.notna()
        )

        return target.astype(float)

    raise ValueError(f"Unsupported target mode: {spec.target_mode!r}")


def _parse_timestamps(
    values: pd.Series,
    column_name: str,
) -> pd.Series:
    """Parse timestamps without relying on ambiguous format inference.

    Requires pandas 2.0 or newer for format="mixed".

    Timezone-aware timestamps are normalized to UTC. Mixing timezone-aware
    and timezone-naive timestamps is rejected rather than silently assigning
    a timezone to naive values.
    """
    non_null = values.dropna()

    if non_null.empty:
        raise ValueError(
            f"Timestamp column {column_name!r} contains no valid timestamps."
        )

    # Detect whether the source mixes timezone-aware and timezone-naive values.
    awareness: set[bool] = set()

    for value in non_null:
        try:
            timestamp = pd.Timestamp(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(
                f"Invalid timestamp in column {column_name!r}: {value!r}"
            ) from exc

        awareness.add(timestamp.tzinfo is not None)

    if len(awareness) > 1:
        raise ValueError(
            f"Timestamp column {column_name!r} mixes timezone-aware and "
            "timezone-naive values. Normalize the source timestamps first."
        )

    timezone_aware = awareness == {True}

    try:
        parsed = pd.to_datetime(
            values,
            errors="raise",
            format="mixed",
            utc=timezone_aware,
        )
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(
            f"Could not parse timestamp column {column_name!r}. "
            "Check for invalid values and compatible date/time formats."
        ) from exc

    return parsed


def load_dataset(
    spec: DatasetSpec,
    *,
    base_dir: Path | None = None,
) -> pd.DataFrame:
    """Load, validate, sort, and normalize a dataset for research.

    The returned DataFrame contains:
    - timestamp: parsed timestamps
    - entity: entity identifiers, if configured
    - numeric features retaining their source names
    - spec.target_name: the configured or derived target

    Missing feature and target observations are retained. Experiment
    implementations must apply a suitable missing-data policy.
    """
    # A forward return must use the next chronological observation.
    if (
        spec.target_mode == TargetMode.NEXT_PERIOD_RETURN
        and not spec.sort_ascending
    ):
        raise ValueError(
            "Next-period returns require chronological ascending order."
        )

    resolved_path = _resolve_dataset_path(spec.path, base_dir)
    df = _read_source(resolved_path, spec.file_format)

    required = {spec.timestamp_column}

    if spec.entity_column is not None:
        required.add(spec.entity_column)

    if spec.target_mode == TargetMode.EXISTING_COLUMN:
        assert spec.target_column is not None
        required.add(spec.target_column)
    elif spec.target_mode == TargetMode.NEXT_PERIOD_RETURN:
        assert spec.price_column is not None
        required.add(spec.price_column)

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    # Avoid silently overwriting source columns while creating canonical names.
    if (
        CANONICAL_TIMESTAMP in df.columns
        and spec.timestamp_column != CANONICAL_TIMESTAMP
    ):
        raise ValueError(
            "Source already contains 'timestamp', which conflicts with "
            "the canonical timestamp name."
        )

    if (
        spec.entity_column is not None
        and CANONICAL_ENTITY in df.columns
        and spec.entity_column != CANONICAL_ENTITY
    ):
        raise ValueError(
            "Source already contains 'entity', which conflicts with "
            "the canonical entity name."
        )

    if spec.target_name in df.columns and spec.target_name not in {
        spec.target_column,
        spec.price_column,
    }:
        raise ValueError(
            f"target_name {spec.target_name!r} already exists in the source."
        )

    df = df.copy()

    df[CANONICAL_TIMESTAMP] = _parse_timestamps(
        df[spec.timestamp_column],
        spec.timestamp_column,
    )

    if df[CANONICAL_TIMESTAMP].isna().any():
        raise ValueError("Timestamp column contains missing values.")

    if spec.entity_column is not None:
        if df[spec.entity_column].isna().any():
            raise ValueError("Entity column contains missing values.")

        if spec.entity_column != CANONICAL_ENTITY:
            df[CANONICAL_ENTITY] = df[spec.entity_column]
    elif CANONICAL_ENTITY in df.columns:
        raise ValueError(
            "Source contains 'entity' but no entity_column was configured."
        )

    sort_columns = (
        [CANONICAL_ENTITY, CANONICAL_TIMESTAMP]
        if spec.entity_column is not None
        else [CANONICAL_TIMESTAMP]
    )

    df = df.sort_values(
        sort_columns,
        ascending=spec.sort_ascending,
        kind="mergesort",
    ).reset_index(drop=True)

    features = _select_feature_columns(df, spec)

    forbidden_features = {
        CANONICAL_TIMESTAMP,
        CANONICAL_ENTITY,
        spec.target_name,
    }

    overlap = set(features).intersection(forbidden_features)

    if overlap:
        raise ValueError(
            "Features cannot include canonical reserved columns: "
            f"{sorted(overlap)}"
        )

    target = _construct_target(df, spec)

    result = pd.DataFrame(index=df.index)
    result[CANONICAL_TIMESTAMP] = df[CANONICAL_TIMESTAMP]

    if spec.entity_column is not None:
        result[CANONICAL_ENTITY] = df[CANONICAL_ENTITY]

    for column in features:
        result[column] = pd.to_numeric(
            df[column],
            errors="raise",
        ).astype(float)

    result[spec.target_name] = target

    result.attrs["dataset_id"] = spec.dataset_id
    result.attrs["source_path"] = str(resolved_path)
    result.attrs["feature_columns"] = features
    result.attrs["target_column"] = spec.target_name

    return result
