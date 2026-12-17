import pandas as pd
import pytest

from src.feature_schema import REQUIRED_RAW_FEATURES


@pytest.mark.data
@pytest.mark.unit
def test_required_dataset_exists(test_df: pd.DataFrame):
    assert not test_df.empty
    assert len(test_df) > 0


@pytest.mark.data
@pytest.mark.unit
def test_required_features_exist(test_df: pd.DataFrame):
    for feature in REQUIRED_RAW_FEATURES:
        assert feature in test_df.columns, f"Missing required feature: {feature}"


@pytest.mark.data
@pytest.mark.unit
def test_target_exists(test_df: pd.DataFrame):
    assert "is_late" in test_df.columns


@pytest.mark.data
@pytest.mark.unit
def test_target_is_binary(test_df: pd.DataFrame):
    unique_values = set(test_df["is_late"].dropna().unique())
    assert unique_values.issubset({0, 1})


@pytest.mark.data
@pytest.mark.unit
def test_important_missing_value_checks(test_df: pd.DataFrame):
    required_data = test_df[REQUIRED_RAW_FEATURES]
    assert not required_data.isnull().all(axis=1).any()
    assert not test_df["order_purchase_timestamp"].isnull().any()
    assert not test_df["order_estimated_delivery_date"].isnull().any()
