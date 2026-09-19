import numpy as np


def engineer_features(df):
    """
    Reproduce the feature engineering used during training.
    """
    df = df.copy()

    # Date/time features
    df["purchase_year"] = df["order_purchase_timestamp"].dt.year
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["purchase_day"] = df["order_purchase_timestamp"].dt.day
    df["purchase_weekday"] = df["order_purchase_timestamp"].dt.dayofweek
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour

    # Estimated delivery time
    df["estimated_delivery_days"] = (
        df["order_estimated_delivery_date"]
        - df["order_purchase_timestamp"]
    ).dt.days

    # Price per item
    df["price_per_item"] = (
        df["total_price"] / df["item_count"].replace(0, np.nan)
    )

    # Freight ratio
    df["freight_ratio"] = (
        df["total_freight"] / (df["total_payment_value"] + 1e-8)
    )

    return df