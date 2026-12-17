import great_expectations as gx
import pandas as pd

from src.feature_schema import REQUIRED_RAW_FEATURES

NUMERICAL_FEATURES = [
    "item_count",
    "total_price",
    "avg_price",
    "total_freight",
    "unique_product_count",
    "unique_seller_count",
    "payment_count",
    "total_payment_value",
    "max_payment_installments",
    "customer_zip_code_prefix",
]

CATEGORICAL_FEATURES = [
    "customer_state",
    "primary_payment_type",
    "customer_city",
]

DATETIME_FEATURES = [
    "order_purchase_timestamp",
    "order_estimated_delivery_date",
]


def validate_dataframe(df: pd.DataFrame) -> bool:
    """Validate incoming inference data using Great Expectations.

    Returns:
        True  -> validation passed
        False -> validation failed
    """
    try:
        context = gx.get_context(mode="file")

        data_source = context.data_sources.add_or_update_pandas(
            name="olist_pandas_source"
        )

        data_asset = data_source.add_dataframe_asset(name="olist_input_data")

        batch_definition = data_asset.add_batch_definition_whole_dataframe(
            "olist_batch"
        )

        batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

        suite_name = "olist_input_schema"

        try:
            suite = context.suites.get(suite_name)
        except Exception:
            suite = context.suites.add(gx.ExpectationSuite(name=suite_name))

        validator = context.get_validator(
            batch=batch,
            expectation_suite=suite,
        )

        # 1. Required columns
        for column in REQUIRED_RAW_FEATURES:
            res = validator.expect_column_to_exist(column)
            if not res.success:
                return False

        # 2. Numerical columns
        for column in NUMERICAL_FEATURES:
            validator.expect_column_values_to_not_be_null(column)

            expected_type = "float64" if df[column].dtype == "float64" else "int64"

            validator.expect_column_values_to_be_of_type(
                column,
                expected_type,
            )

        # 3. Categorical columns
        for column in CATEGORICAL_FEATURES:
            validator.expect_column_values_to_not_be_null(column)

        # 4. Datetime columns
        for column in DATETIME_FEATURES:
            validator.expect_column_values_to_not_be_null(column)

        # 5. Basic value constraints
        validator.expect_column_values_to_be_between(
            "item_count",
            min_value=1,
        )

        validator.expect_column_values_to_be_between(
            "total_price",
            min_value=0,
        )

        validator.expect_column_values_to_be_between(
            "total_freight",
            min_value=0,
        )

        validator.expect_column_values_to_be_between(
            "total_payment_value",
            min_value=0,
        )

        result = validator.validate()

        return result.success
    except Exception:
        return False
