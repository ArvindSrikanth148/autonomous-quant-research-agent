
"""Validated dataset contracts for the autonomous quant research agent.

A DatasetSpec describes how to locate a dataset and interpret its columns.
It is independent of any particular asset universe or physical column names.
Actual loading and data-quality checks belong to dataset adapters.
"""

from enum import Enum
from pathlib import Path
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    field_validator,
    model_validator,
)


NonEmptyString = Annotated[StrictStr, Field(min_length=1, max_length=200)]


class DatasetFormat(str, Enum):
    """Supported physical dataset formats."""

    CSV = "csv"
    PARQUET = "parquet"


class TargetMode(str, Enum):
    """How the evaluation target is obtained."""

    EXISTING_COLUMN = "existing_column"
    NEXT_PERIOD_RETURN = "next_period_return"


class DatasetSpec(BaseModel):
    """Configuration contract describing a research dataset.

    Column names refer to the source file, not fixed canonical names.
    For example, timestamp_column may be "Date" or "timestamp".
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    dataset_id: Annotated[
        StrictStr, Field(min_length=3, max_length=120, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    ] = Field(description="Stable identifier used to reference this dataset.")

    path: Path = Field(
        description="Path to the CSV or Parquet dataset, absolute or project-relative."
    )

    file_format: DatasetFormat = Field(
        description="Physical format of the source dataset."
    )

    timestamp_column: NonEmptyString = Field(
        description="Source column containing observation timestamps."
    )

    entity_column: NonEmptyString | None = Field(
        default=None,
        description=(
            "Optional source column identifying an entity, such as a stock, "
            "instrument, device, or customer."
        ),
    )

    target_mode: TargetMode = Field(
        default=TargetMode.EXISTING_COLUMN,
        description="Whether the target already exists or is derived as a return.",
    )

    target_column: NonEmptyString | None = Field(
        default=None,
        description="Source target column, required for existing_column mode.",
    )

    price_column: NonEmptyString | None = Field(
        default=None,
        description=(
            "Source price column, required for next_period_return mode."
        ),
    )

    target_name: NonEmptyString = Field(
        default="research_target",
        description="Name assigned to the target in the normalized research data.",
    )

    feature_columns: list[NonEmptyString] = Field(
        default_factory=list,
        description=(
            "Explicit source features to expose to research. If empty, the "
            "adapter may infer eligible numeric features after excluding "
            "timestamps, identifiers, and target-related columns."
        ),
    )

    sort_ascending: StrictBool = Field(
        default=True,
        description="Whether observations should be ordered chronologically.",
    )

    @field_validator("path")
    @classmethod
    def require_nonempty_path(cls, value: Path) -> Path:
        """Reject an empty path without requiring the file to exist yet."""
        if not str(value).strip() or str(value) == ".":
            raise ValueError("path must identify a dataset file.")
        return value

    @field_validator("feature_columns")
    @classmethod
    def require_unique_features(
        cls,
        value: list[str],
    ) -> list[str]:
        """Prevent duplicate feature declarations."""
        if len(value) != len(set(value)):
            raise ValueError("feature_columns must not contain duplicates.")
        return value

    @model_validator(mode="after")
    def validate_column_contract(self) -> "DatasetSpec":
        """Check that target construction and column roles are consistent."""
        if self.entity_column == self.timestamp_column:
            raise ValueError(
                "entity_column and timestamp_column must be different."
            )

        if self.target_name in {
            self.timestamp_column,
            self.entity_column,
        }:
            raise ValueError(
                "target_name must differ from timestamp and entity columns."
            )

        if self.target_mode == TargetMode.EXISTING_COLUMN:
            if self.target_column is None:
                raise ValueError(
                    "target_column is required for existing_column mode."
                )
            if self.price_column is not None:
                raise ValueError(
                    "price_column is only valid for next_period_return mode."
                )
            if self.target_column in {
                self.timestamp_column,
                self.entity_column,
            }:
                raise ValueError(
                    "target_column must differ from timestamp and entity columns."
                )
            if self.target_column == self.target_name:
                raise ValueError(
                    "target_name must differ from the source target_column."
                )

        elif self.target_mode == TargetMode.NEXT_PERIOD_RETURN:
            if self.price_column is None:
                raise ValueError(
                    "price_column is required for next_period_return mode."
                )
            if self.entity_column is None:
                raise ValueError(
                    "entity_column is required to calculate per-entity returns."
                )
            if self.target_column is not None:
                raise ValueError(
                    "target_column must be omitted when deriving returns."
                )
            if self.price_column in {
                self.timestamp_column,
                self.entity_column,
            }:
                raise ValueError(
                    "price_column must differ from timestamp and entity columns."
                )

        reserved_columns = {
            self.timestamp_column,
            self.entity_column,
            self.target_column,
            self.target_name,
        }
        if self.price_column is not None:
            reserved_columns.add(self.price_column)

        overlap = set(self.feature_columns).intersection(reserved_columns)
        if overlap:
            raise ValueError(
                "feature_columns cannot include reserved timestamp, entity, "
                f"target, or price columns: {sorted(overlap)}"
            )

        return self
