import pandas as pd

from src.feature_schema import REQUIRED_RAW_FEATURES


def test_test_data_exists():
    df = pd.read_parquet("data/test.parquet")

    assert not df.empty


def test_required_raw_features_exist():
    df = pd.read_parquet("data/test.parquet")

    for feature in REQUIRED_RAW_FEATURES:
        assert feature in df.columns, f"Missing feature: {feature}"


def test_target_exists():
    df = pd.read_parquet("data/test.parquet")

    assert "is_late" in df.columns


def test_target_is_binary():
    df = pd.read_parquet("data/test.parquet")

    unique_values = set(df["is_late"].dropna().unique())

    assert unique_values.issubset({0, 1})


def test_no_missing_required_features():
    df = pd.read_parquet("data/test.parquet")

    required_data = df[REQUIRED_RAW_FEATURES]

    assert not required_data.isnull().all(axis=1).any()