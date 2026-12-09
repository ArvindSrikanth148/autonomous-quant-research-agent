"""Consolidated dataset, experiment, hypothesis, and signal schema tests."""

from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from quant_agent.schemas.dataset import (
    DatasetFormat,
    DatasetSpec,
    TargetMode,
)
from quant_agent.schemas.experiment import (
    ExperimentSpecification,
    OOSValidationConfig,
    ParameterRobustnessConfig,
    PlaceboPermutationConfig,
    SignalDecayConfig,
    SubperiodStabilityConfig,
)
from quant_agent.schemas.hypothesis import (
    ExpectedDirection,
    HypothesisOrigin,
    ResearchHypothesis,
)
from quant_agent.schemas.signal import (
    BinaryOperator,
    ExpressionKind,
    RollingOperator,
    SignalExpression,
    SignalSpecification,
    UnaryOperator,
)

# ---- Migrated from test_dataset.py ----
"""Unit tests for dataset specifications and target configuration."""


def make_spec(**overrides) -> DatasetSpec:
    """Create a valid dataset specification for test cases."""
    values = {
        "dataset_id": "sample_equities",
        "path": "data/sample.parquet",
        "file_format": "parquet",
        "timestamp_column": "Date",
        "entity_column": "Symbol",
        "target_mode": "existing_column",
        "target_column": "forward_return",
        "feature_columns": ["momentum", "volume"],
    }
    values.update(overrides)
    return DatasetSpec(**values)


def test_valid_existing_target_specification():
    spec = make_spec()

    assert spec.dataset_id == "sample_equities"
    assert spec.file_format == DatasetFormat.PARQUET
    assert spec.target_mode == TargetMode.EXISTING_COLUMN
    assert spec.target_column == "forward_return"
    assert spec.feature_columns == ["momentum", "volume"]


def test_valid_next_period_return_specification():
    spec = make_spec(
        target_mode="next_period_return",
        target_column=None,
        price_column="adjusted_close",
        target_name="forward_return",
    )

    assert spec.target_mode == TargetMode.NEXT_PERIOD_RETURN
    assert spec.price_column == "adjusted_close"
    assert spec.target_column is None


def test_accepts_csv_and_different_source_column_names():
    spec = make_spec(
        dataset_id="crypto_bars",
        path="data/crypto.csv",
        file_format="csv",
        timestamp_column="timestamp",
        entity_column="ticker",
        target_column="future_return",
        feature_columns=["close", "volume", "volatility"],
    )

    assert spec.file_format == DatasetFormat.CSV
    assert spec.timestamp_column == "timestamp"
    assert spec.entity_column == "ticker"


def test_existing_target_mode_requires_target_column():
    with pytest.raises(ValidationError, match="target_column is required"):
        make_spec(target_column=None)


def test_next_return_mode_requires_price_column():
    with pytest.raises(ValidationError, match="price_column is required"):
        make_spec(
            target_mode="next_period_return",
            target_column=None,
        )


def test_next_return_mode_requires_entity_column():
    with pytest.raises(ValidationError, match="entity_column is required"):
        make_spec(
            target_mode="next_period_return",
            target_column=None,
            price_column="close",
            entity_column=None,
        )


def test_next_return_mode_rejects_existing_target_column():
    with pytest.raises(ValidationError, match="target_column must be omitted"):
        make_spec(
            target_mode="next_period_return",
            price_column="close",
        )


def test_existing_target_mode_rejects_price_column():
    with pytest.raises(ValidationError, match="price_column is only valid"):
        make_spec(price_column="close")


def test_duplicate_features_are_rejected():
    with pytest.raises(ValidationError, match="must not contain duplicates"):
        make_spec(feature_columns=["momentum", "momentum"])


def test_feature_cannot_be_target_column():
    with pytest.raises(ValidationError, match="reserved"):
        make_spec(feature_columns=["momentum", "forward_return"])


def test_timestamp_and_entity_columns_must_differ():
    with pytest.raises(ValidationError, match="must be different"):
        make_spec(entity_column="Date")


def test_unknown_configuration_fields_are_rejected():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        make_spec(unrecognized_option=True)


def test_dataset_identifier_has_restricted_characters():
    with pytest.raises(ValidationError):
        make_spec(dataset_id="../external-data")


def test_file_need_not_exist_during_schema_validation():
    spec = make_spec(path="data/not_created_yet.parquet")

    assert str(spec.path).endswith("not_created_yet.parquet")


# ---- Migrated from test_experiment.py ----
"""Tests for engine-aligned experiment schemas."""


@pytest.fixture
def common_data() -> dict:
    return {
        "hypothesis_id": str(uuid4()),
        "signal_id": str(uuid4()),
        "name": "Reversal decay experiment",
        "research_question": "How quickly does reversal predictive information decay?",
        "dataset_id": "adjusted_research_panel_v1",
        "universe": "NIFTY100",
        "start_date": "2015-01-01",
        "end_date": "2021-12-31",
        "config": {
            "kind": "signal_decay",
            "signal_column": "reversal_5d",
            "price_column": "Close_adjusted",
            "horizons": [1, 2, 3, 5, 10],
        },
    }


def test_valid_signal_decay_experiment(common_data: dict) -> None:
    experiment = ExperimentSpecification.model_validate(common_data)

    assert isinstance(experiment.config, SignalDecayConfig)
    assert experiment.config.horizons == (1, 2, 3, 5, 10)
    assert experiment.config.signal_column == "reversal_5d"
    assert experiment.experiment_id.version == 4


def test_unknown_top_level_fields_are_rejected(common_data: dict) -> None:
    common_data["execute_code"] = "import os"
    with pytest.raises(ValidationError):
        ExperimentSpecification.model_validate(common_data)


def test_unknown_config_fields_are_rejected(common_data: dict) -> None:
    common_data["config"]["arbitrary_python"] = True
    with pytest.raises(ValidationError):
        ExperimentSpecification.model_validate(common_data)


def test_unknown_experiment_kind_is_rejected(common_data: dict) -> None:
    common_data["config"]["kind"] = "generic_backtest"
    with pytest.raises(ValidationError):
        ExperimentSpecification.model_validate(common_data)


@pytest.mark.parametrize(
    "horizons",
    [[], [0], [-1, 5], [1, 1], [253]],
)
def test_invalid_decay_horizons_are_rejected(common_data: dict, horizons: list[int]) -> None:
    common_data["config"]["horizons"] = horizons
    with pytest.raises(ValidationError):
        ExperimentSpecification.model_validate(common_data)


def test_parameter_robustness_requires_baseline_in_grid(common_data: dict) -> None:
    common_data["config"] = {
        "kind": "parameter_robustness",
        "lookbacks": [1, 3, 10],
        "holding_horizons": [1, 2, 5],
        "baseline_lookback": 5,
        "baseline_horizon": 1,
    }
    with pytest.raises(ValidationError, match="baseline_lookback"):
        ExperimentSpecification.model_validate(common_data)


def test_valid_parameter_robustness_configuration() -> None:
    config = ParameterRobustnessConfig(
        kind="parameter_robustness",
        lookbacks=(1, 3, 5, 10),
        holding_horizons=(1, 2, 3, 5, 10),
        baseline_lookback=5,
        baseline_horizon=1,
    )
    assert config.baseline_lookback in config.lookbacks


def test_invalid_placebo_settings_are_rejected(common_data: dict) -> None:
    common_data["config"] = {
        "kind": "placebo_permutation",
        "n_permutations": 10,
        "portfolio_types": ["equal_weighted"],
    }
    with pytest.raises(ValidationError):
        ExperimentSpecification.model_validate(common_data)


def test_duplicate_placebo_portfolio_types_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        PlaceboPermutationConfig(
            kind="placebo_permutation",
            portfolio_types=("equal_weighted", "equal_weighted"),
        )


def test_oos_split_must_be_inside_experiment_window(common_data: dict) -> None:
    common_data["config"] = {
        "kind": "oos_validation",
        "split_date": "2022-01-01",
    }
    with pytest.raises(ValidationError, match="split_date"):
        ExperimentSpecification.model_validate(common_data)


def test_valid_oos_configuration(common_data: dict) -> None:
    common_data["end_date"] = "2025-12-31"
    common_data["config"] = {
        "kind": "oos_validation",
        "split_date": "2022-01-01",
        "portfolio_type": "equal_weighted",
    }
    experiment = ExperimentSpecification.model_validate(common_data)
    assert isinstance(experiment.config, OOSValidationConfig)
    assert experiment.config.split_date == date(2022, 1, 1)


def test_subperiods_must_not_overlap() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        SubperiodStabilityConfig(
            kind="subperiod_stability",
            subperiods={
                "early": (date(2015, 1, 1), date(2018, 1, 1)),
                "late": (date(2017, 12, 1), date(2020, 1, 1)),
            },
        )


def test_naive_created_at_is_rejected(common_data: dict) -> None:
    common_data["created_at"] = datetime(2026, 1, 1, 12, 0, 0)
    with pytest.raises(ValidationError, match="timezone-aware"):
        ExperimentSpecification.model_validate(common_data)


def test_json_round_trip_preserves_discriminated_config(common_data: dict) -> None:
    original = ExperimentSpecification.model_validate(common_data)
    reconstructed = ExperimentSpecification.model_validate_json(original.model_dump_json())
    assert reconstructed.experiment_id == original.experiment_id
    assert isinstance(reconstructed.config, SignalDecayConfig)
    assert reconstructed.config.horizons == original.config.horizons


# ---- Migrated from test_hypothesis.py ----
"""Unit tests for the ResearchHypothesis schema."""


@pytest.fixture
def valid_hypothesis_data() -> dict:
    """Return a valid baseline hypothesis payload for reuse across tests."""
    return {
        "title": "Short-term reversal in liquid equities",
        "research_question": (
            "Do recent negative returns predict positive next-day returns "
            "among large-cap Indian equities?"
        ),
        "economic_mechanism": (
            "Temporary liquidity pressure and investor overreaction may cause "
            "short-term price dislocations that partially reverse."
        ),
        "testable_prediction": (
            "Stocks with more negative recent returns will exhibit higher "
            "subsequent returns over the next trading day."
        ),
        "expected_direction": "positive",
        "target_variable": "forward_return_1d",
        "prediction_horizon_days": 1,
        "universe": "NIFTY 100",
        "assumptions": [
            "The adjusted return data correctly account for corporate actions.",
            "The signal uses only information available at prediction time.",
        ],
        "falsification_criteria": [
            "The signal has no predictive association in the development sample.",
            "The observed relationship disappears in chronological out-of-sample data.",
        ],
    }


def test_valid_hypothesis_is_created(valid_hypothesis_data: dict) -> None:
    """A valid payload should produce a fully populated hypothesis."""
    hypothesis = ResearchHypothesis(**valid_hypothesis_data)

    assert isinstance(hypothesis.hypothesis_id, UUID)
    assert hypothesis.title == valid_hypothesis_data["title"]
    assert hypothesis.expected_direction == ExpectedDirection.POSITIVE
    assert hypothesis.origin == HypothesisOrigin.AGENT
    assert hypothesis.prediction_horizon_days == 1
    assert hypothesis.created_at.tzinfo is not None


def test_default_values_are_generated_independently(
    valid_hypothesis_data: dict,
) -> None:
    """Separate hypotheses should receive distinct IDs and creation times."""
    first = ResearchHypothesis(**valid_hypothesis_data)
    second = ResearchHypothesis(**valid_hypothesis_data)

    assert first.hypothesis_id != second.hypothesis_id
    assert first.created_at <= second.created_at


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("title", "Short"),
        ("research_question", "Too short"),
        ("economic_mechanism", "Insufficient explanation"),
        ("testable_prediction", "Too short"),
        ("target_variable", "x"),
        ("universe", "x"),
        ("prediction_horizon_days", 0),
        ("prediction_horizon_days", 253),
        ("assumptions", []),
        ("falsification_criteria", []),
    ],
)
def test_invalid_field_values_are_rejected(
    valid_hypothesis_data: dict,
    field: str,
    invalid_value: object,
) -> None:
    """Values violating schema constraints should raise ValidationError."""
    payload = {
        **valid_hypothesis_data,
        field: invalid_value,
    }

    with pytest.raises(ValidationError):
        ResearchHypothesis(**payload)


def test_missing_required_field_is_rejected(
    valid_hypothesis_data: dict,
) -> None:
    """The schema must reject a hypothesis without its economic mechanism."""
    payload = valid_hypothesis_data.copy()
    del payload["economic_mechanism"]

    with pytest.raises(ValidationError):
        ResearchHypothesis(**payload)


def test_unknown_field_is_rejected(
    valid_hypothesis_data: dict,
) -> None:
    """Undeclared fields must not silently enter the research contract."""
    payload = {
        **valid_hypothesis_data,
        "unvalidated_backtest_sharpe": 4.5,
    }

    with pytest.raises(ValidationError):
        ResearchHypothesis(**payload)


@pytest.mark.parametrize(
    "field",
    ["assumptions", "falsification_criteria"],
)
def test_blank_list_entries_are_rejected(
    valid_hypothesis_data: dict,
    field: str,
) -> None:
    """Whitespace-only entries must not be accepted as research criteria."""
    payload = {
        **valid_hypothesis_data,
        field: ["A valid entry", "   "],
    }

    with pytest.raises(ValidationError):
        ResearchHypothesis(**payload)


def test_list_entries_are_stripped(
    valid_hypothesis_data: dict,
) -> None:
    """Valid research criteria should have surrounding whitespace removed."""
    payload = {
        **valid_hypothesis_data,
        "assumptions": ["  Data is point-in-time correct  "],
    }

    hypothesis = ResearchHypothesis(**payload)

    assert hypothesis.assumptions == ["Data is point-in-time correct"]


def test_timezone_naive_timestamp_is_rejected(
    valid_hypothesis_data: dict,
) -> None:
    """A timestamp without timezone information must be rejected."""
    payload = {
        **valid_hypothesis_data,
        "created_at": datetime(2025, 1, 1, 12, 0, 0),
    }

    with pytest.raises(ValidationError):
        ResearchHypothesis(**payload)


def test_timezone_aware_timestamp_is_accepted(
    valid_hypothesis_data: dict,
) -> None:
    """An explicit timezone-aware timestamp should be preserved."""
    timestamp = datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC)
    payload = {
        **valid_hypothesis_data,
        "created_at": timestamp,
    }

    hypothesis = ResearchHypothesis(**payload)

    assert hypothesis.created_at == timestamp


def test_revised_hypothesis_can_reference_parent(
    valid_hypothesis_data: dict,
) -> None:
    """A revised hypothesis should be able to retain its lineage."""
    parent_id = uuid4()
    payload = {
        **valid_hypothesis_data,
        "origin": "revised",
        "parent_hypothesis_id": str(parent_id),
    }

    hypothesis = ResearchHypothesis(**payload)

    assert hypothesis.origin == HypothesisOrigin.REVISED
    assert hypothesis.parent_hypothesis_id == parent_id


def test_hypothesis_can_be_serialized_to_json(
    valid_hypothesis_data: dict,
) -> None:
    """The schema should support JSON serialization for research records."""
    hypothesis = ResearchHypothesis(**valid_hypothesis_data)

    serialized = hypothesis.model_dump_json()
    restored = ResearchHypothesis.model_validate_json(serialized)

    assert restored.hypothesis_id == hypothesis.hypothesis_id
    assert restored.title == hypothesis.title
    assert restored.created_at == hypothesis.created_at


# ---- Migrated from test_signal.py ----
"""Unit tests for signal expression trees and signal specifications."""


@pytest.fixture
def feature_expression() -> SignalExpression:
    """Return a valid reference to a research feature."""
    return SignalExpression(
        kind=ExpressionKind.FEATURE,
        feature="return_1d",
    )


@pytest.fixture
def valid_signal_data(feature_expression: SignalExpression) -> dict:
    """Return a valid signal specification payload."""
    return {
        "hypothesis_id": str(uuid4()),
        "name": "One-day reversal",
        "description": (
            "Tests whether recent negative returns predict positive "
            "subsequent returns in the selected equity universe."
        ),
        "expression": {
            "kind": "unary",
            "operator": "negate",
            "children": [
                {
                    "kind": "feature",
                    "feature": "return_1d",
                }
            ],
        },
        "target_variable": "forward_return_1d",
        "prediction_horizon_days": 1,
        "universe": "NIFTY 100",
    }


def test_feature_expression_is_valid() -> None:
    """A feature node should accept a feature name without children."""
    expression = SignalExpression(
        kind=ExpressionKind.FEATURE,
        feature="return_1d",
    )

    assert expression.kind == ExpressionKind.FEATURE
    assert expression.feature == "return_1d"
    assert expression.children == []


def test_constant_expression_is_valid() -> None:
    """A constant node should accept a numeric literal."""
    expression = SignalExpression(
        kind=ExpressionKind.CONSTANT,
        value=2.5,
    )

    assert expression.kind == ExpressionKind.CONSTANT
    assert expression.value == 2.5


def test_unary_expression_is_valid(
    feature_expression: SignalExpression,
) -> None:
    """A unary node should accept exactly one child expression."""
    expression = SignalExpression(
        kind=ExpressionKind.UNARY,
        operator=UnaryOperator.NEGATE,
        children=[feature_expression],
    )

    assert expression.operator == UnaryOperator.NEGATE
    assert len(expression.children) == 1


def test_binary_expression_is_valid() -> None:
    """A binary node should accept exactly two child expressions."""
    expression = SignalExpression(
        kind=ExpressionKind.BINARY,
        operator=BinaryOperator.SUBTRACT,
        children=[
            SignalExpression(kind=ExpressionKind.FEATURE, feature="return_1d"),
            SignalExpression(kind=ExpressionKind.FEATURE, feature="return_5d"),
        ],
    )

    assert expression.operator == BinaryOperator.SUBTRACT
    assert len(expression.children) == 2


def test_rolling_expression_is_valid() -> None:
    """A rolling node should require one child and a valid window."""
    expression = SignalExpression(
        kind=ExpressionKind.ROLLING,
        operator=RollingOperator.MEAN,
        window=5,
        children=[
            SignalExpression(kind=ExpressionKind.FEATURE, feature="return_1d"),
        ],
    )

    assert expression.operator == RollingOperator.MEAN
    assert expression.window == 5


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "feature"},
        {"kind": "feature", "feature": "return_1d", "value": 1},
        {"kind": "constant"},
        {"kind": "constant", "value": 1, "children": [{"kind": "feature", "feature": "return_1d"}]},
        {
            "kind": "unary",
            "operator": "negate",
            "children": [],
        },
        {
            "kind": "unary",
            "operator": "negate",
            "children": [
                {"kind": "feature", "feature": "return_1d"},
                {"kind": "feature", "feature": "return_5d"},
            ],
        },
        {
            "kind": "binary",
            "operator": "subtract",
            "children": [
                {"kind": "feature", "feature": "return_1d"},
            ],
        },
        {
            "kind": "rolling",
            "operator": "mean",
            "window": 5,
            "children": [],
        },
        {
            "kind": "rolling",
            "operator": "mean",
            "children": [
                {"kind": "feature", "feature": "return_1d"},
            ],
        },
        {
            "kind": "unary",
            "operator": "mean",
            "children": [
                {"kind": "feature", "feature": "return_1d"},
            ],
        },
        {
            "kind": "binary",
            "operator": "divide",
            "window": 5,
            "children": [
                {"kind": "feature", "feature": "return_1d"},
                {"kind": "feature", "feature": "return_5d"},
            ],
        },
    ],
)
def test_invalid_expression_structure_is_rejected(payload: dict) -> None:
    """Malformed nodes and incompatible operators should be rejected."""
    with pytest.raises(ValidationError):
        SignalExpression.model_validate(payload)


def test_unknown_expression_fields_are_rejected() -> None:
    """Expression nodes must not accept undeclared fields."""
    with pytest.raises(ValidationError):
        SignalExpression.model_validate(
            {
                "kind": "feature",
                "feature": "return_1d",
                "python_code": "arbitrary_code()",
            }
        )


def test_invalid_rolling_window_is_rejected() -> None:
    """Rolling windows must remain within the declared limits."""
    with pytest.raises(ValidationError):
        SignalExpression.model_validate(
            {
                "kind": "rolling",
                "operator": "mean",
                "window": 1,
                "children": [
                    {"kind": "feature", "feature": "return_1d"},
                ],
            }
        )


def test_nested_expression_tree_is_valid() -> None:
    """A valid expression may contain multiple nested operator nodes."""
    expression = SignalExpression.model_validate(
        {
            "kind": "binary",
            "operator": "subtract",
            "children": [
                {
                    "kind": "rolling",
                    "operator": "mean",
                    "window": 5,
                    "children": [
                        {"kind": "feature", "feature": "return_1d"},
                    ],
                },
                {
                    "kind": "constant",
                    "value": 0.0,
                },
            ],
        }
    )

    assert expression.kind == ExpressionKind.BINARY
    assert expression.children[0].kind == ExpressionKind.ROLLING
    assert expression.children[1].kind == ExpressionKind.CONSTANT


def test_valid_signal_specification_is_created(valid_signal_data: dict) -> None:
    """A complete signal specification should validate successfully."""
    signal = SignalSpecification(**valid_signal_data)

    assert signal.name == "One-day reversal"
    assert signal.prediction_horizon_days == 1
    assert signal.expression.kind == ExpressionKind.UNARY
    assert signal.version == 1


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("name", "ab"),
        ("description", "Too short"),
        ("target_variable", "x"),
        ("universe", "x"),
        ("prediction_horizon_days", 0),
        ("prediction_horizon_days", 253),
        ("version", 0),
    ],
)
def test_invalid_signal_metadata_is_rejected(
    valid_signal_data: dict,
    field: str,
    invalid_value: object,
) -> None:
    """Signal metadata must respect the declared field constraints."""
    payload = {
        **valid_signal_data,
        field: invalid_value,
    }

    with pytest.raises(ValidationError):
        SignalSpecification(**payload)


def test_missing_hypothesis_id_is_rejected(valid_signal_data: dict) -> None:
    """Every signal must identify the hypothesis it is intended to test."""
    payload = valid_signal_data.copy()
    del payload["hypothesis_id"]

    with pytest.raises(ValidationError):
        SignalSpecification(**payload)


def test_signal_timezone_naive_timestamp_is_rejected(valid_signal_data: dict) -> None:
    """Signal creation timestamps must include timezone information."""
    payload = {
        **valid_signal_data,
        "created_at": datetime(2025, 1, 1, 12, 0, 0),
    }

    with pytest.raises(ValidationError):
        SignalSpecification(**payload)


def test_signal_timezone_aware_timestamp_is_accepted(valid_signal_data: dict) -> None:
    """A valid timezone-aware timestamp should be preserved."""
    timestamp = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    payload = {
        **valid_signal_data,
        "created_at": timestamp,
    }

    signal = SignalSpecification(**payload)

    assert signal.created_at == timestamp


def test_signal_can_be_serialized_and_restored(
    valid_signal_data: dict,
) -> None:
    """A signal specification should survive JSON serialization."""
    signal = SignalSpecification(**valid_signal_data)

    restored = SignalSpecification.model_validate_json(signal.model_dump_json())

    assert restored.signal_id == signal.signal_id
    assert restored.hypothesis_id == signal.hypothesis_id
    assert restored.expression == signal.expression
