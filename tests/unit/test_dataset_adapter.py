
"""Tests for CSV/Parquet loading and dataset normalization."""

import pandas as pd
import pytest

from quant_agent.adapters.dataset_adapter import load_dataset
from quant_agent.schemas.dataset import DatasetSpec


def make_spec(path, **overrides):
    """Build a valid dataset contract for a temporary test dataset."""
    values = {
        "dataset_id": "test_panel",
        "path": path,
        "file_format": "csv",
        "timestamp_column": "Date",
        "entity_column": "Symbol",
        "target_mode": "existing_column",
        "target_column": "future_return",
        "feature_columns": ["momentum", "volume"],
    }
    values.update(overrides)
    return DatasetSpec(**values)


@pytest.fixture
def sample_frame():
    """Return intentionally unsorted panel data."""
    return pd.DataFrame(
        {
            "Date": [
                "2025-01-02",
                "2025-01-01",
                "2025-01-02",
                "2025-01-01",
            ],
            "Symbol": ["A", "A", "B", "B"],
            "momentum": [0.2, 0.1, -0.1, 0.05],
            "volume": [200.0, 100.0, 300.0, 150.0],
            "future_return": [0.03, 0.02, -0.01, 0.04],
        }
    )


def test_load_csv_normalizes_columns_and_sorts_rows(tmp_path, sample_frame):
    path = tmp_path / "sample.csv"
    sample_frame.to_csv(path, index=False)

    result = load_dataset(make_spec(path))

    assert list(result.columns) == [
        "timestamp",
        "entity",
        "momentum",
        "volume",
        "research_target",
    ]

    actual_order = list(
        result[["entity", "timestamp"]].itertuples(index=False, name=None)
    )
    assert actual_order == [
        ("A", pd.Timestamp("2025-01-01")),
        ("A", pd.Timestamp("2025-01-02")),
        ("B", pd.Timestamp("2025-01-01")),
        ("B", pd.Timestamp("2025-01-02")),
    ]

    assert result.attrs["dataset_id"] == "test_panel"
    assert result.attrs["feature_columns"] == ["momentum", "volume"]
    assert result.attrs["target_column"] == "research_target"


def test_load_parquet_dataset(tmp_path, sample_frame):
    path = tmp_path / "sample.parquet"
    sample_frame.to_parquet(path, index=False)

    result = load_dataset(make_spec(path, file_format="parquet"))

    assert len(result) == len(sample_frame)
    assert result["timestamp"].notna().all()


def test_relative_path_uses_base_directory(tmp_path, sample_frame):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    sample_frame.to_csv(data_dir / "panel.csv", index=False)

    result = load_dataset(
        make_spec("data/panel.csv"),
        base_dir=tmp_path,
    )

    assert len(result) == 4


def test_missing_file_raises_file_not_found(tmp_path):
    spec = make_spec(tmp_path / "missing.csv")

    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        load_dataset(spec)


def test_missing_required_column_is_rejected(tmp_path, sample_frame):
    path = tmp_path / "missing_target.csv"
    sample_frame.drop(columns=["future_return"]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(make_spec(path))


def test_invalid_timestamp_is_rejected(tmp_path, sample_frame):
    sample_frame.loc[0, "Date"] = "not-a-date"
    path = tmp_path / "invalid_date.csv"
    sample_frame.to_csv(path, index=False)

    with pytest.raises((ValueError, TypeError)):
        load_dataset(make_spec(path))


def test_missing_entity_value_is_rejected(tmp_path, sample_frame):
    sample_frame.loc[0, "Symbol"] = None
    path = tmp_path / "missing_entity.csv"
    sample_frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Entity column contains missing"):
        load_dataset(make_spec(path))


def test_numeric_features_can_be_inferred(tmp_path, sample_frame):
    path = tmp_path / "inferred.csv"
    sample_frame.to_csv(path, index=False)

    result = load_dataset(make_spec(path, feature_columns=[]))

    assert "momentum" in result.columns
    assert "volume" in result.columns
    assert "future_return" not in result.columns
    assert result.attrs["feature_columns"] == ["momentum", "volume"]


def test_non_numeric_configured_feature_is_rejected(tmp_path, sample_frame):
    sample_frame["category"] = ["x", "y", "x", "y"]
    path = tmp_path / "bad_feature.csv"
    sample_frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="must be numeric"):
        load_dataset(make_spec(path, feature_columns=["category"]))


def test_next_period_returns_are_calculated_per_entity(
    tmp_path,
    sample_frame,
):
    sample_frame["price"] = [110.0, 100.0, 220.0, 200.0]
    path = tmp_path / "prices.csv"
    sample_frame.to_csv(path, index=False)

    spec = make_spec(
        path,
        target_mode="next_period_return",
        target_column=None,
        price_column="price",
        target_name="next_return",
        feature_columns=["volume"],
    )
    result = load_dataset(spec)

    first_targets = (
        result.dropna(subset=["next_return"])
        .groupby("entity")["next_return"]
        .first()
    )

    assert first_targets["A"] == pytest.approx(0.10)
    assert first_targets["B"] == pytest.approx(0.10)


def test_last_observation_per_entity_has_missing_target(
    tmp_path,
    sample_frame,
):
    sample_frame["price"] = [110.0, 100.0, 220.0, 200.0]
    path = tmp_path / "prices.csv"
    sample_frame.to_csv(path, index=False)

    spec = make_spec(
        path,
        target_mode="next_period_return",
        target_column=None,
        price_column="price",
        target_name="next_return",
        feature_columns=["momentum"],
    )
    result = load_dataset(spec)

    missing_by_entity = result.groupby("entity")["next_return"].apply(
        lambda values: values.isna().sum()
    )

    assert missing_by_entity.to_dict() == {"A": 1, "B": 1}


def test_descending_order_is_rejected_for_next_period_returns(
    tmp_path,
    sample_frame,
):
    path = tmp_path / "prices.csv"
    sample_frame.to_csv(path, index=False)

    spec = make_spec(
        path,
        target_mode="next_period_return",
        target_column=None,
        price_column="momentum",
        target_name="next_return",
        feature_columns=["volume"],
        sort_ascending=False,
    )

    with pytest.raises(ValueError, match="chronological ascending"):
        load_dataset(spec)
