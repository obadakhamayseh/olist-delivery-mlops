import pytest

from src.validation import validate_order_input


@pytest.mark.unit
def test_valid_order_passes_validation(raw_order: dict):
    validate_order_input(raw_order.copy())


@pytest.mark.unit
def test_missing_required_feature_fails(raw_order: dict):
    order = raw_order.copy()
    order.pop("total_price")
    with pytest.raises(ValueError, match="Missing required features"):
        validate_order_input(order)


@pytest.mark.unit
def test_invalid_datetime_fails(raw_order: dict):
    order = raw_order.copy()
    order["order_purchase_timestamp"] = "not-a-date"
    with pytest.raises(ValueError, match="valid datetime"):
        validate_order_input(order)


@pytest.mark.unit
def test_none_datetime_fails(raw_order: dict):
    order = raw_order.copy()
    order["order_purchase_timestamp"] = None
    with pytest.raises(ValueError, match="cannot be None"):
        validate_order_input(order)


@pytest.mark.unit
def test_non_dictionary_input_fails():
    with pytest.raises(ValueError, match="must be a dictionary"):
        validate_order_input("invalid input")
