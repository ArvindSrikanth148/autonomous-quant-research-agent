"""Typed descriptors for references to scientific artifacts stored elsewhere."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


ArtifactRole = Literal[
    "dataset_panel", "feature_panel", "predictive_signal", "forward_return_target",
    "daily_ic_series", "ic_summary", "inference_result", "conditional_result",
    "chronological_train_partition", "chronological_validation_partition",
    "conditional_comparison", "fitted_model", "predictions", "model_predictions",
    "portfolio_weights", "portfolio_returns", "risk_statistics", "other",
    "portfolio_turnover", "transaction_costs", "net_portfolio_returns",
]


class ScientificPortContract(BaseModel):
    """Static compatibility contract for a scientific graph port."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    structural_type: Literal["dataframe", "series", "mapping", "scalar"]
    semantic_role: str = Field(min_length=2, max_length=80)
    accepted_semantic_roles: tuple[str, ...] = ()
    same_dataset: bool = True
    row_alignment: Literal["exact", "dataset", "none"] = "none"
    requires_target_identity: bool = False
    requires_prediction_horizon: bool = False
    prediction_horizon: str | None = None
    partition_provenance: Literal["any", "discovery", "validation", "train", "test"] = "any"
    availability_assumption: str | None = None


class ScientificGraphBinding(BaseModel):
    """Resolved, Python-owned binding metadata used during graph validation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    reference: str
    structural_type: Literal["dataframe", "series", "mapping", "scalar"]
    semantic_role: str
    dataset_id: str | None = None
    alignment_key: str | None = None
    row_alignment: Literal["exact", "dataset", "none"] = "none"
    target_identity: str | None = None
    prediction_horizon: str | None = None
    dataset_fingerprint: str | None = None
    partition_provenance: Literal["any", "discovery", "validation", "train", "test"] = "any"
    observation_start: str | None = None
    observation_end: str | None = None
    signal_identity: str | None = None
    availability_assumption: str | None = None


class ScientificArtifactMetadata(BaseModel):
    """Verified scientific meaning and provenance attached to a retained payload."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)

    structural_type: Literal["dataframe", "series", "mapping", "scalar"]
    semantic_role: ArtifactRole
    producing_experiment_id: str
    producing_operation: str
    output_role: str
    dataset_id: str | None = None
    dataset_fingerprint: str | None = None
    row_domain_identity: str | None = None
    signal_identity: str | None = None
    target_identity: str | None = None
    prediction_horizon: str | None = None
    timestamp_column: str | None = None
    entity_column: str | None = None
    partition_provenance: Literal["any", "discovery", "validation", "train", "test"] = "any"
    observation_start: str | None = None
    observation_end: str | None = None
    evaluation_scope: str | None = None
    availability_assumption: str | None = None
    scientific_parameters: dict[str, Any] = Field(default_factory=dict)
    producing_templates: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    consumed_artifact_ids: list[str] = Field(default_factory=list)
    input_roles: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def finite_metadata(self) -> ScientificArtifactMetadata:
        import json
        try:
            json.dumps(self.scientific_parameters, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("scientific artifact parameters must be finite JSON") from exc
        return self


class ScientificArtifactDescriptor(BaseModel):
    """Compatibility metadata around an existing in-memory/persisted artifact.

    This descriptor deliberately stores references and schema, not a second copy of
    the artifact payload.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    logical_name: str = Field(min_length=1, max_length=120)
    artifact_id: str = Field(min_length=1, max_length=128)
    structural_type: Literal["dataframe", "series", "mapping", "scalar"]
    semantic_role: ArtifactRole
    dataset_id: str | None = Field(default=None, max_length=120)
    columns: list[str] = Field(default_factory=list, max_length=2000)
    column_roles: dict[str, str] = Field(default_factory=dict)
    timestamp_column: str | None = None
    entity_column: str | None = None
    feature_columns: list[str] = Field(default_factory=list)
    target_columns: list[str] = Field(default_factory=list)
    temporal_availability: str | None = Field(default=None, max_length=120)
    lineage: dict[str, Any] = Field(default_factory=dict)
    evidence_reference: str | None = Field(default=None, max_length=128)
    compatibility: dict[str, Any] = Field(default_factory=dict)
    producing_experiment_id: str | None = None
    producing_operation: str | None = None
    signal_identity: str | None = None
    target_identity: str | None = None
    prediction_horizon: str | None = None
    partition_provenance: str = "any"
    availability_status: Literal["available", "missing", "corrupt", "unknown"] = "unknown"

    @model_validator(mode="after")
    def schema_consistency(self) -> ScientificArtifactDescriptor:
        if len(self.columns) != len(set(self.columns)):
            raise ValueError("artifact columns must be unique")
        if not set(self.feature_columns).issubset(self.columns):
            raise ValueError("feature columns must be declared in artifact columns")
        if not set(self.target_columns).issubset(self.columns):
            raise ValueError("target columns must be declared in artifact columns")
        if set(self.feature_columns) & set(self.target_columns):
            raise ValueError("a column cannot be both feature and target")
        if self.structural_type != "dataframe" and self.columns:
            raise ValueError("only dataframe artifacts may declare columns")
        return self


class ScientificArtifactCatalog:
    """Per-invocation logical-name resolver that rejects ambiguous display labels."""

    def __init__(self, artifacts: list[ScientificArtifactDescriptor]) -> None:
        by_name: dict[str, list[ScientificArtifactDescriptor]] = {}
        for artifact in artifacts:
            by_name.setdefault(artifact.logical_name.casefold(), []).append(artifact)
        self._by_name = by_name

    def resolve(self, logical_name: str) -> ScientificArtifactDescriptor:
        matches = self._by_name.get(logical_name.casefold(), [])
        if not matches:
            raise ValueError(f"No scientific artifact matches {logical_name!r}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous scientific artifact label {logical_name!r}")
        return matches[0]
