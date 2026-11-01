"""Registry for trusted operation handlers and their input/output contracts."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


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
    allow_dynamic_output_keys: bool = False

    def __post_init__(self) -> None:
        known_types = {"dataframe", "series", "mapping", "scalar"}
        declared_inputs = self.required_inputs | self.optional_inputs
        if set(self.input_types) - declared_inputs:
            raise ValueError("input_types may describe only declared operation inputs")
        if set(self.output_types) - self.output_keys:
            raise ValueError("output_types may describe only declared operation outputs")
        if not set(self.input_types.values()) <= known_types:
            raise ValueError("input_types contains an unsupported value type")
        if not set(self.output_types.values()) <= known_types:
            raise ValueError("output_types contains an unsupported value type")

    def validate_inputs(self, inputs: Mapping[str, Any]) -> None:
        missing = self.required_inputs - set(inputs)
        unknown = set(inputs) - self.required_inputs - self.optional_inputs
        if missing:
            raise ValueError(f"Operation {self.name!r} is missing inputs: {sorted(missing)}")
        if unknown:
            raise ValueError(f"Operation {self.name!r} has unsupported inputs: {sorted(unknown)}")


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

    def install_on(self, executor: Any) -> None:
        """Register handlers on the existing DAG executor, preserving its runtime."""
        for definition in self._definitions.values():
            executor.register_operation(definition.name, definition.handler)


def build_builtin_registry() -> OperationRegistry:
    """Build the standard registry from deterministic Project 2 operations."""
    from quant_agent.research.operations import (
        correlation,
        cross_sectional_ic,
        permutation_test,
        signal_evaluate,
        subgroup_ic,
        temporal_split,
    )
    from quant_agent.research.model_operations import fit_ridge_with_validation, predict_ridge

    registry = OperationRegistry()
    definitions = [
        OperationDefinition("signal.evaluate", signal_evaluate, frozenset({"expression"}),
                            frozenset({"dataset", "feature_columns", "timestamp_column", "entity_column"}),
                            (
                                'Evaluate a validated signal expression against the execution-context '
                                'dataset; feature form is {"kind":"feature","feature":"column"}. '
                                "Omit dataset to use the supplied dataset."
                            ),
                            frozenset({"signal", "expression"}),
                            input_types={"dataset": "dataframe"},
                            output_types={"signal": "series", "expression": "mapping"}),
        OperationDefinition("stats.cross_sectional_ic", cross_sectional_ic, frozenset({"signal"}),
                            frozenset({"target_column", "timestamp_column", "min_observations"}),
                            "Daily Pearson IC and Spearman Rank IC; target_column defaults to the execution-context target.",
                            frozenset({"daily_metrics", "mean_ic", "mean_rank_ic"}),
                            input_types={"signal": "series"}),
        OperationDefinition("stats.correlation", correlation, frozenset({"left", "right"}),
                            frozenset({"method"}), "Row-aligned Pearson or Spearman correlation.",
                            frozenset({"correlation", "method", "observations"}),
                            input_types={"left": "series", "right": "series"},
                            output_types={"correlation": "scalar", "method": "scalar", "observations": "scalar"}),
        OperationDefinition("stats.subgroup_ic", subgroup_ic, frozenset({"signal", "group_column"}),
                            frozenset({"target_column", "timestamp_column", "min_observations"}),
                            "Compare signal IC across groups.", frozenset({"daily_metrics", "summary"}),
                            input_types={"signal": "series"}),
        OperationDefinition("validation.temporal_split", temporal_split, frozenset({"split_date"}),
                            frozenset({"timestamp_column"}), "Chronological discovery/validation split.",
                            frozenset({"discovery", "validation", "split_date"}),
                            output_types={"discovery": "dataframe", "validation": "dataframe", "split_date": "scalar"}),
        OperationDefinition("stats.permutation_test", permutation_test, frozenset({"signal"}),
                            frozenset({"target_column", "timestamp_column", "min_observations", "n_permutations", "random_seed"}),
                            "Within-date permutation test for mean Pearson IC.",
                            frozenset({"observed_mean_ic", "permutation_p_value", "permutations"}),
                            input_types={"signal": "series"}),
        OperationDefinition(
            "model.fit_ridge", fit_ridge_with_validation,
            frozenset({"train_df", "validation_df", "feature_columns", "target_column"}),
            frozenset({"date_column", "alphas"}),
            "Select standardized linear Ridge regularization by chronological validation MSE; refit on development only.",
            frozenset({"model", "selected_alpha", "validation_mse", "validation_rows", "development_rows"}),
            input_types={"train_df": "dataframe", "validation_df": "dataframe"},
            output_types={"model": "mapping", "selected_alpha": "scalar", "validation_mse": "scalar"},
        ),
        OperationDefinition(
            "model.predict_ridge", predict_ridge,
            frozenset({"model", "panel"}), frozenset({"output_column", "date_column"}),
            "Apply a frozen standardized linear Ridge model to one panel partition.",
            frozenset({"data", "row_count", "columns"}),
            input_types={"model": "mapping", "panel": "dataframe"},
            output_types={"data": "dataframe"},
        ),
    ]
    for definition in definitions:
        registry.register(definition)
    return registry
