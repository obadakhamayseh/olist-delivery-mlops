import pandas as pd
import pytest

from src.feature_schema import REQUIRED_RAW_FEATURES
from src.validation import validate_order_input


def get_valid_order():
    df = pd.read_parquet("data/test.parquet")

    return df.iloc[0][REQUIRED_RAW_FEATURES].to_dict()


def test_valid_order_passes_validation():
    order = get_valid_order()

    validate_order_input(order)


def test_missing_required_feature_fails():
    order = get_valid_order()

    order.pop("total_price")

    with pytest.raises(ValueError, match="Missing required features"):
        validate_order_input(order)


def test_invalid_datetime_fails():
    order = get_valid_order()

    order["order_purchase_timestamp"] = "not-a-date"

    with pytest.raises(ValueError, match="valid datetime"):
        validate_order_input(order)


def test_none_datetime_fails():
    order = get_valid_order()

    order["order_purchase_timestamp"] = None

    with pytest.raises(ValueError, match="cannot be None"):
        validate_order_input(order)


def test_non_dictionary_input_fails():

    with pytest.raises(ValueError, match="must be a dictionary"):
        validate_order_input("invalid input")