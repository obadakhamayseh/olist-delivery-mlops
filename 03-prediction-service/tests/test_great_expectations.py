import pandas as pd
import pytest

from src.feature_schema import REQUIRED_RAW_FEATURES
from src.gx_validation import validate_dataframe


@pytest.fixture(scope="module")
def valid_gx_df(test_df: pd.DataFrame) -> pd.DataFrame:
    df = test_df.iloc[:1][REQUIRED_RAW_FEATURES].copy()
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["order_estimated_delivery_date"] = pd.to_datetime(
        df["order_estimated_delivery_date"]
    )
    return df


@pytest.mark.integration
@pytest.mark.data
def test_gx_valid_input_passes(valid_gx_df: pd.DataFrame):
    assert validate_dataframe(valid_gx_df.copy()) is True


@pytest.mark.integration
@pytest.mark.data
def test_gx_invalid_input_fails(valid_gx_df: pd.DataFrame):
    invalid_df = valid_gx_df.copy()
    # item_count must be >= 1 according to Great Expectations schema
    invalid_df.loc[invalid_df.index[0], "item_count"] = 0.0
    assert validate_dataframe(invalid_df) is False


@pytest.mark.integration
@pytest.mark.data
def test_gx_schema_violations_fail(valid_gx_df: pd.DataFrame):
    invalid_df = valid_gx_df.copy().drop(columns=["total_price"])
    assert validate_dataframe(invalid_df) is False
