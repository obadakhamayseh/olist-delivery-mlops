from datetime import datetime

from src.feature_schema import REQUIRED_RAW_FEATURES


def validate_order_input(order_data: dict) -> None:
    """
    Validate one raw order before prediction.
    """

    # 1. Input must be a dictionary
    if not isinstance(order_data, dict):
        raise ValueError("Order input must be a dictionary.")

    # 2. Check required fields
    missing_features = [
        feature
        for feature in REQUIRED_RAW_FEATURES
        if feature not in order_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # 3. Check that required datetime fields are valid
    datetime_features = [
        "order_purchase_timestamp",
        "order_estimated_delivery_date",
    ]

    for feature in datetime_features:
        value = order_data[feature]

        if value is None:
            raise ValueError(
                f"Feature '{feature}' cannot be None."
            )

        try:
            datetime.fromisoformat(str(value))
        except ValueError:
            raise ValueError(
                f"Feature '{feature}' must be a valid datetime."
            )