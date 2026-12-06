"""Registry for trusted operation handlers and their input/output contracts."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ValidationError
from quant_agent.research.operation_contracts import (
    CompatibilityResult,
    DataFrameSchemaContract,
    LineageContract,
    PortContract,
    RuntimeConnectionEvidence,
    TemporalContract,
    LineagePolicy,
    LineageMode,
    OutputLineageRule,
    evaluate_compatibility,
)

OperationHandler = Callable[[Any, Mapping[str, Any]], Mapping[str, Any]]


@dataclass(frozen=True)
class OperationDefinition:
    """Metadata used to validate plans before invoking a trusted handler."""

    name: str
    handler: OperationHandler
    required_inputs: frozenset[str] = field(default_factory=frozenset)
    optional_inputs: frozenset[str] = field(default_factory=frozenset)
    description: str = ""
    output_keys: frozenset[str] = field(default_factory=frozenset)
    input_types: Mapping[str, str] = field(default_factory=dict)
    output_types: Mapping[str, str] = field(default_factory=dict)
    input_roles: Mapping[str, str] = field(default_factory=dict)
    output_roles: Mapping[str, str] = field(default_factory=dict)
    allow_dynamic_output_keys: bool = False
    input_models: Mapping[str, type[BaseModel]] = field(default_factory=dict)
    input_contracts: Mapping[str, PortContract] = field(default_factory=dict)
    output_contracts: Mapping[str, PortContract] = field(default_factory=dict)
    lineage_policy: LineagePolicy = field(default_factory=LineagePolicy)
    # ``output_keys`` remains the legacy validator allowlist. This optional
    # subset is the stronger guarantee used by generic compilation/discovery.
    # None preserves the historical meaning for existing third-party definitions.
    stable_output_keys: frozenset[str] | None = None
    conditional_output_keys: Mapping[str, str] = field(default_factory=dict)
    # Authoritative per-operation classification for keys that are transport
    # metadata rather than scientific results. Names alone are not meaningful.
    wrapper_output_keys: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_inputs", frozenset(self.required_inputs))
        object.__setattr__(self, "optional_inputs", frozenset(self.optional_inputs))
        object.__setattr__(self, "output_keys", frozenset(self.output_keys))
        object.__setattr__(self, "wrapper_output_keys", frozenset(self.wrapper_output_keys))
        if not self.wrapper_output_keys <= self.output_keys:
            raise ValueError("wrapper_output_keys must be a subset of output_keys")
        if self.stable_output_keys is not None:
            object.__setattr__(self, "stable_output_keys", frozenset(self.stable_output_keys))
            if not self.stable_output_keys <= self.output_keys:
                raise ValueError("stable_output_keys must be a subset of output_keys")
        if set(self.conditional_output_keys) - self.output_keys:
            raise ValueError("conditional_output_keys must be declared in output_keys")
        if self.stable_output_keys is not None and set(self.conditional_output_keys) & self.stable_output_keys:
            raise ValueError("output keys cannot be both stable and conditional")
        if any(not isinstance(reason, str) or not reason.strip()
               for reason in self.conditional_output_keys.values()):
            raise ValueError("conditional output declarations require a non-empty condition")
        object.__setattr__(self, "conditional_output_keys",
                           MappingProxyType(dict(self.conditional_output_keys)))
        known_types = {"dataframe", "series", "mapping", "scalar"}
        declared_inputs = self.required_inputs | self.optional_inputs
        if set(self.input_types) - declared_inputs:
            raise ValueError("input_types may describe only declared operation inputs")
        if set(self.input_models) - declared_inputs:
            raise ValueError("input_models may describe only declared operation inputs")
        if any(
            not isinstance(model, type) or not issubclass(model, BaseModel)
            for model in self.input_models.values()
        ):
            raise TypeError("input_models values must be Pydantic BaseModel classes")
        if set(self.output_types) - self.output_keys:
            raise ValueError("output_types may describe only declared operation outputs")
        if set(self.input_roles) - declared_inputs:
            raise ValueError("input_roles may describe only declared operation inputs")
        if set(self.output_roles) - self.output_keys:
            raise ValueError("output_roles may describe only declared operation outputs")
        if set(self.input_contracts) - declared_inputs:
            raise ValueError("input_contracts may describe only declared operation inputs")
        for port_name, contract in self.input_contracts.items():
            peer_name = contract.lineage.same_as
            if peer_name is not None and peer_name not in declared_inputs:
                raise ValueError(
                    f"input {port_name!r} same_as must name another declared input"
                )
            if peer_name == port_name:
                raise ValueError(f"input {port_name!r} cannot require lineage equality with itself")
        if set(self.output_contracts) - self.output_keys:
            raise ValueError("output_contracts may describe only declared operation outputs")
        input_types = dict(self.input_types)
        output_types = dict(self.output_types)
        input_roles = dict(self.input_roles)
        output_roles = dict(self.output_roles)
        for ports, legacy_types, legacy_roles, label in (
            (self.input_contracts, input_types, input_roles, "input"),
            (self.output_contracts, output_types, output_roles, "output"),
        ):
            for port_name, contract in ports.items():
                if not isinstance(contract, PortContract):
                    raise TypeError(f"{label}_contracts values must be PortContract instances")
                if port_name in legacy_types and contract.structural_type and legacy_types[port_name] != contract.structural_type:
                    raise ValueError(f"{label} contract type conflicts with {label}_types for {port_name!r}")
                if port_name in legacy_roles and contract.semantic_role and legacy_roles[port_name] != contract.semantic_role:
                    raise ValueError(f"{label} contract role conflicts with {label}_roles for {port_name!r}")
                if contract.structural_type:
                    legacy_types.setdefault(port_name, contract.structural_type)
                if contract.semantic_role:
                    legacy_roles.setdefault(port_name, contract.semantic_role)
        if not set(input_types.values()) <= known_types:
            raise ValueError("input_types contains an unsupported value type")
        if not set(output_types.values()) <= known_types:
            raise ValueError("output_types contains an unsupported value type")
        # Legacy discovery/preflight fields are projections of enriched metadata.
        object.__setattr__(self, "input_types", input_types)
        object.__setattr__(self, "output_types", output_types)
        object.__setattr__(self, "input_roles", input_roles)
        object.__setattr__(self, "output_roles", output_roles)
        for name in (
            "input_types", "output_types", "input_roles", "output_roles",
            "input_models", "input_contracts", "output_contracts",
            "conditional_output_keys",
        ):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        if not isinstance(self.lineage_policy, LineagePolicy):
            raise TypeError("lineage_policy must be a LineagePolicy")

    def contract_for_input(self, name: str) -> PortContract:
        """Return enriched metadata or an explicitly incomplete legacy projection."""
        contract = self.input_contracts.get(name)
        if contract is not None:
            return contract
        return PortContract(
            structural_type=self.input_types.get(name),
            semantic_role=self.input_roles.get(name),
            accepted_semantic_roles=(
                ("chronological_train_partition", "chronological_validation_partition",
                 "chronological_test_partition")
                if self.input_roles.get(name) == "panel" else ()
            ),
        )

    def contract_for_output(self, name: str) -> PortContract:
        """Return enriched metadata or an explicitly incomplete legacy projection."""
        contract = self.output_contracts.get(name)
        if contract is not None:
            return contract
        return PortContract(
            structural_type=self.output_types.get(name),
            semantic_role=self.output_roles.get(name),
            dataframe_schema=(
                DataFrameSchemaContract(dynamic_columns=True)
                if self.output_types.get(name) == "dataframe" and self.allow_dynamic_output_keys
                else None
            ),
        )

    def compiler_output_keys(self) -> frozenset[str]:
        """Return guaranteed scientific ports (never wrapper-only metadata)."""
        stable = self.output_keys if self.stable_output_keys is None else self.stable_output_keys
        return stable - self.wrapper_output_keys

    def validate_inputs(self, inputs: Mapping[str, Any]) -> None:
        missing = self.required_inputs - set(inputs)
        unknown = set(inputs) - self.required_inputs - self.optional_inputs
        if missing:
            raise ValueError(f"Operation {self.name!r} is missing inputs: {sorted(missing)}")
        if unknown:
            raise ValueError(f"Operation {self.name!r} has unsupported inputs: {sorted(unknown)}")
        for input_name, model in self.input_models.items():
            if input_name not in inputs or _contains_reference(inputs[input_name]):
                continue
            try:
                model.model_validate(inputs[input_name])
            except (ValidationError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Operation {self.name!r} input {input_name!r} does not match "
                    f"{model.__name__}: {exc}"
                ) from exc


class OperationRegistry:
    """Explicit allowlist of executable research operations."""

    def __init__(self) -> None:
        self._definitions: dict[str, OperationDefinition] = {}

    def register(self, definition: OperationDefinition) -> None:
        if not definition.name or "." not in definition.name:
            raise ValueError("operation names must be non-empty and namespaced, e.g. stats.correlation")
        if not callable(definition.handler):
            raise TypeError("operation handler must be callable")
        if definition.name in self._definitions:
            raise ValueError(f"Operation already registered: {definition.name!r}")
        self._definitions[definition.name] = definition

    def get(self, name: str) -> OperationDefinition:
        try:
            return self._definitions[name]
        except KeyError as exc:
            raise ValueError(f"Operation is not allowlisted: {name!r}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._definitions))

    def validate_inputs(self, name: str, inputs: Mapping[str, Any]) -> None:
        self.get(name).validate_inputs(inputs)

    def evaluate_connection(
        self,
        producer_name: str,
        output_key: str,
        consumer_name: str,
        input_name: str,
        runtime_metadata: RuntimeConnectionEvidence | None = None,
    ) -> CompatibilityResult:
        """Evaluate a declared port connection without executing either handler."""
        producer = self.get(producer_name)
        consumer = self.get(consumer_name)
        if output_key not in producer.output_keys and not producer.allow_dynamic_output_keys:
            raise ValueError(f"Operation {producer_name!r} does not declare output {output_key!r}")
        if input_name not in consumer.required_inputs | consumer.optional_inputs:
            raise ValueError(f"Operation {consumer_name!r} does not declare input {input_name!r}")
        return evaluate_compatibility(
            producer.contract_for_output(output_key),
            consumer.contract_for_input(input_name),
            runtime_metadata,
        )

    def inspect_contracts(self, name: str) -> dict[str, dict[str, PortContract]]:
        """Return contracts for all declared ports, including partial legacy metadata."""
        definition = self.get(name)
        return {
            "inputs": {
                port: definition.contract_for_input(port)
                for port in sorted(definition.required_inputs | definition.optional_inputs)
            },
            "outputs": {
                port: definition.contract_for_output(port)
                for port in sorted(definition.output_keys)
            },
        }

    def install_on(self, executor: Any) -> None:
        """Register handlers on the existing DAG executor, preserving its runtime."""
        for definition in self._definitions.values():
            executor.register_operation(definition.name, definition.handler)


def _contains_reference(value: Any) -> bool:
    """Defer schema validation when a nested value is resolved from a prior step at runtime."""
    if isinstance(value, Mapping):
        if set(value) == {"$ref"}:
            return True
        if set(value) == {"$context"}:
            return True
        return any(_contains_reference(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_reference(item) for item in value)
    return False


def build_builtin_registry() -> OperationRegistry:
    """Build the standard registry from deterministic Project 2 operations."""
    from quant_agent.research.model_operations import fit_ridge_with_validation, predict_ridge
    from quant_agent.research.operations import (
        correlation,
        cross_sectional_ic,
        paired_ic_comparison,
        permutation_test,
        signal_evaluate,
        subgroup_ic,
        temporal_split,
    )
    from quant_agent.schemas.signal import SignalExpression

    registry = OperationRegistry()
    definitions = [
        OperationDefinition("signal.evaluate", signal_evaluate, frozenset({"expression"}),
                            frozenset({"dataset", "feature_columns", "timestamp_column", "entity_column"}),
                            (
                                'Evaluate a validated signal expression against the execution-context '
                                'dataset; feature form is the input object '
                                '{"kind":"feature","feature":"column"}, not a JSON-encoded string. '
                                "Omit dataset to use the supplied dataset."
                            ),
                            frozenset({"signal", "expression"}),
                            input_types={"expression": "mapping", "dataset": "dataframe"},
                            input_models={"expression": SignalExpression},
                            input_roles={"expression": "signal_expression", "dataset": "panel"},
                            input_contracts={"dataset": PortContract(
                                "dataframe", "panel",
                                dataframe_schema=DataFrameSchemaContract(dynamic_columns=True),
                                accepted_semantic_roles=("execution_dataset", "chronological_train_partition",
                                                         "chronological_validation_partition", "chronological_test_partition"),
                                lineage=LineageContract(same_dataset=True),
                                require_runtime_confirmation=True,
                            )},
                            output_types={"signal": "series", "expression": "mapping"},
                            output_roles={"signal": "predictive_signal", "expression": "signal_expression"},
                            output_contracts={"signal": PortContract(
                                "series", "predictive_signal",
                                lineage=LineageContract(
                                    same_dataset=True, same_row_alignment=True,
                                    same_date_index=True, source_scope="execution_context_dataset",
                                ),
                                temporal=TemporalContract(observation_timing="caller_supplied_feature"),
                            )},
                            lineage_policy=LineagePolicy(outputs={
                                "signal": OutputLineageRule(
                                    LineageMode.PRESERVE, input_name="dataset",
                                    context_resource="research_dataset",
                                    semantic_role="predictive_signal",
                                ),
                            })),
        OperationDefinition("stats.cross_sectional_ic", cross_sectional_ic, frozenset({"signal"}),
                            frozenset({"dataset", "target_column", "timestamp_column", "min_observations"}),
                            "Daily Pearson IC and Spearman Rank IC for a generated Series; target_column defaults to the execution-context target.",
                            frozenset({"daily_metrics", "mean_ic", "mean_rank_ic"}),
                            input_types={"signal": "series", "dataset": "dataframe"},
                            output_types={"daily_metrics": "dataframe", "mean_ic": "scalar", "mean_rank_ic": "scalar"},
                            input_roles={"signal": "predictive_signal"},
                            output_roles={"daily_metrics": "ic_metrics"},
                            output_contracts={"daily_metrics": PortContract(
                                "dataframe", "ic_metrics",
                                dataframe_schema=DataFrameSchemaContract(
                                    required_columns=("date", "ic"),
                                    produced_columns=("date", "ic", "rank_ic", "observations"),
                                    column_roles={"date": "date", "ic": "daily_ic"},
                                    date_column="date", frequency="daily", dynamic_columns=True,
                                ),
                            )},
                            lineage_policy=LineagePolicy(outputs={
                                "daily_metrics": OutputLineageRule(
                                    LineageMode.AGGREGATE, input_name="dataset"
                                ),
                            }),
                            input_contracts={"signal": PortContract(
                                "series", "predictive_signal",
                                lineage=LineageContract(
                                    same_dataset=True, same_row_alignment=True,
                                    same_date_index=True,
                                ),
                                require_runtime_confirmation=True,
                            ), "dataset": PortContract(
                                "dataframe", "panel",
                                dataframe_schema=DataFrameSchemaContract(dynamic_columns=True),
                                accepted_semantic_roles=("execution_dataset", "chronological_train_partition",
                                                         "chronological_validation_partition", "chronological_test_partition"),
                                require_runtime_confirmation=True,
                            )}),
        OperationDefinition("stats.correlation", correlation, frozenset({"left", "right"}),
                            frozenset({"method"}), "Row-aligned Pearson or Spearman correlation.",
                            frozenset({"correlation", "method", "observations"}),
                            input_types={"left": "series", "right": "series"},
                            output_types={"correlation": "scalar", "method": "scalar", "observations": "scalar"},
                            input_contracts={name: PortContract(
                                "series", "numeric_series",
                                lineage=LineageContract(
                                    same_row_alignment=True, same_date_index=True,
                                    same_as="right" if name == "left" else "left",
                                ),
                                accepted_semantic_roles=(
                                    "predictive_signal", "portfolio_returns", "turnover_series",
                                    "transaction_cost_series", "daily_ic",
                                ),
                                require_runtime_confirmation=True,
                            ) for name in ("left", "right")}),
        OperationDefinition("stats.paired_ic_comparison", paired_ic_comparison,
                            frozenset({"left", "right"}),
                            frozenset({"date_column", "ic_column", "max_lag"}),
                            "Paired mean daily IC difference on common dates with Bartlett Newey-West HAC inference; normal approximation.",
                            frozenset({"comparison", "n_common_dates", "mean_ic_left", "mean_ic_right", "mean_ic_difference",
                                       "hac_standard_error", "max_lag", "t_statistic", "p_value_two_sided",
                                       "confidence_interval_lower", "confidence_interval_upper", "inference_status"}),
                            input_types={"left": "dataframe", "right": "dataframe"},
                            output_types={"comparison": "mapping", "n_common_dates": "scalar", "mean_ic_left": "scalar",
                                          "mean_ic_right": "scalar", "mean_ic_difference": "scalar",
                                          "hac_standard_error": "scalar", "max_lag": "scalar",
                                          "t_statistic": "scalar", "p_value_two_sided": "scalar",
                                          "confidence_interval_lower": "scalar", "confidence_interval_upper": "scalar",
                                          "inference_status": "scalar"},
                            input_roles={"left": "daily_ic_series", "right": "daily_ic_series"},
                            input_contracts={name: PortContract(
                                "dataframe", "daily_ic_series",
                                dataframe_schema=DataFrameSchemaContract(required_columns=("date", "ic")),
                                accepted_semantic_roles=("daily_ic_series", "ic_metrics"),
                                temporal=TemporalContract(observation_timing="daily_forward_outcome"),
                                require_runtime_confirmation=True,
                            ) for name in ("left", "right")}),
        OperationDefinition("stats.subgroup_ic", subgroup_ic, frozenset({"signal", "group_column"}),
                            frozenset({"dataset", "target_column", "timestamp_column", "min_observations"}),
                            "Compare daily signal IC and summary statistics across execution-context groups.",
                            frozenset({"daily_metrics", "summary"}),
                            input_types={"signal": "series", "dataset": "dataframe"},
                            output_types={"daily_metrics": "dataframe", "summary": "dataframe"},
                            input_roles={"signal": "predictive_signal"},
                            output_roles={"daily_metrics": "ic_metrics", "summary": "group_summary"},
                            input_contracts={"dataset": PortContract(
                                "dataframe", "panel",
                                dataframe_schema=DataFrameSchemaContract(dynamic_columns=True),
                                accepted_semantic_roles=("execution_dataset", "chronological_train_partition",
                                                         "chronological_validation_partition", "chronological_test_partition"),
                                require_runtime_confirmation=True,
                            )}),
        OperationDefinition("validation.temporal_split", temporal_split, frozenset({"split_date"}),
                            frozenset({"timestamp_column"}), "Chronological discovery/validation split.",
                            frozenset({"discovery", "validation", "split_date"}),
                            output_types={"discovery": "dataframe", "validation": "dataframe", "split_date": "scalar"},
                            output_roles={
                                "discovery": "chronological_train_partition",
                                "validation": "chronological_validation_partition",
                            },
                            output_contracts={
                                "discovery": PortContract(
                                    "dataframe", "chronological_train_partition",
                                    DataFrameSchemaContract(dynamic_columns=True),
                                    LineageContract(requires_split_provenance=True,
                                                    partition_role="train",
                                                    source_scope="execution_context_dataset"),
                                    TemporalContract(partition_role="train"),
                                ),
                                "validation": PortContract(
                                    "dataframe", "chronological_validation_partition",
                                    DataFrameSchemaContract(dynamic_columns=True),
                                    LineageContract(requires_split_provenance=True,
                                                    partition_role="validation",
                                                    source_scope="execution_context_dataset"),
                                    TemporalContract(partition_role="validation"),
                                ),
                            },
                            lineage_policy=LineagePolicy(outputs={
                                "discovery": OutputLineageRule(
                                    LineageMode.PARTITION, context_resource="research_dataset",
                                    partition_role="train", split_date_input="split_date",
                                    date_column_input="timestamp_column",
                                ),
                                "validation": OutputLineageRule(
                                    LineageMode.PARTITION, context_resource="research_dataset",
                                    partition_role="validation", split_date_input="split_date",
                                    date_column_input="timestamp_column",
                                ),
                            })),
        OperationDefinition("stats.permutation_test", permutation_test, frozenset({"signal"}),
                            frozenset({"dataset", "target_column", "timestamp_column", "min_observations", "n_permutations", "random_seed"}),
                            "Within-date permutation hypothesis test of mean Pearson IC for statistical significance, p-values, and falsification against a randomized null.",
                            frozenset({"observed_mean_ic", "permutation_p_value", "permutations"}),
                            input_types={"signal": "series", "dataset": "dataframe"},
                            output_types={"observed_mean_ic": "scalar", "permutation_p_value": "scalar", "permutations": "scalar"},
                            input_roles={"signal": "predictive_signal"},
                            input_contracts={"signal": PortContract(
                                "series", "predictive_signal",
                                lineage=LineageContract(
                                    same_dataset=True, same_row_alignment=True,
                                    same_date_index=True,
                                ),
                                temporal=TemporalContract(
                                    accepted_observation_timings=("decision_date", "caller_supplied_feature"),
                                ),
                                require_runtime_confirmation=True,
                            ), "dataset": PortContract(
                                "dataframe", "panel",
                                dataframe_schema=DataFrameSchemaContract(dynamic_columns=True),
                                accepted_semantic_roles=("execution_dataset", "chronological_train_partition",
                                                         "chronological_validation_partition", "chronological_test_partition"),
                                require_runtime_confirmation=True,
                            )}),
        OperationDefinition(
            "model.fit_ridge", fit_ridge_with_validation,
            frozenset({"train_df", "validation_df", "feature_columns", "target_column"}),
            frozenset({"date_column", "alphas"}),
            "Select standardized linear Ridge regularization by chronological validation MSE; refit on development only.",
            frozenset({"model", "selected_alpha", "validation_mse", "validation_rows", "development_rows"}),
            input_types={"train_df": "dataframe", "validation_df": "dataframe"},
            output_types={"model": "mapping", "selected_alpha": "scalar", "validation_mse": "scalar"},
            input_roles={
                "train_df": "chronological_train_partition",
                "validation_df": "chronological_validation_partition",
            },
            input_contracts={
                "train_df": PortContract(
                    "dataframe", "chronological_train_partition",
                    DataFrameSchemaContract(required_column_roles=("date",), dynamic_columns=True),
                    LineageContract(
                        # Shared split ancestry proves the training/validation
                        # relationship. Literal panels remain supported and do
                        # not assert owner-supplied dataset identity.
                        requires_split_provenance=True,
                        partition_role="train", same_split_as="validation_df",
                        chronologically_before="validation_df",
                    ),
                    TemporalContract(partition_role="train"),
                    require_runtime_confirmation=True,
                ),
                "validation_df": PortContract(
                    "dataframe", "chronological_validation_partition",
                    DataFrameSchemaContract(required_column_roles=("date",), dynamic_columns=True),
                    LineageContract(
                        requires_split_provenance=True,
                        partition_role="validation", same_split_as="train_df",
                    ),
                    TemporalContract(partition_role="validation"),
                    require_runtime_confirmation=True,
                ),
            },
            output_roles={"model": "fitted_model"},
            output_contracts={"model": PortContract(
                "mapping", "fitted_model",
                temporal=TemporalContract(frozen_model=True),
            )},
            lineage_policy=LineagePolicy(outputs={
                "model": OutputLineageRule(LineageMode.MODEL, input_name="train_df"),
            }),
        ),
        OperationDefinition(
            "model.predict_ridge", predict_ridge,
            frozenset({"model", "panel"}), frozenset({"output_column", "date_column"}),
            "Apply a frozen standardized linear Ridge model to one panel partition.",
            frozenset({"data", "row_count", "columns"}),
            input_types={"model": "mapping", "panel": "dataframe"},
            output_types={"data": "dataframe"},
            input_roles={"model": "fitted_model"},
            input_contracts={"model": PortContract(
                "mapping", "fitted_model",
                temporal=TemporalContract(requires_frozen_model=True),
                require_runtime_confirmation=True,
            )},
        ),
    ]
    for definition in definitions:
        registry.register(definition)
    return registry
