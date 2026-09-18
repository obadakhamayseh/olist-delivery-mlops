# Task 2 -- From Tables to Notebooks

**MLOps Training 2026/2027**

## Overview

End-to-end MLOps pipeline that takes raw e-commerce data from a PostgreSQL database and produces a trained, evaluated machine learning model for predicting late delivery of orders.

## Project Structure

```
Task2_Solution/
├── artifacts/
│   ├── eda/                  # EDA plots and findings
│   ├── transformers/         # Fitted preprocessing objects
│   ├── model/                # Trained model and evaluation plots
│   ├── ml_table.parquet      # Raw ML table (NB1 output)
│   ├── labeled_ml_table.parquet  # With target (NB2 output)
│   ├── train.parquet         # Training split
│   ├── validation.parquet    # Validation split
│   ├── test.parquet          # Test split
│   ├── X_train.parquet       # Processed features
│   ├── X_validation.parquet
│   ├── X_test.parquet
│   ├── y_train.parquet
│   ├── y_validation.parquet
│   ├── y_test.parquet
│   ├── feature_list.json     # Feature metadata
│   └── results.json          # Model evaluation results
├── 01_read_and_join.ipynb
├── 02_create_labels.ipynb
├── 03_train_val_test_split.ipynb
├── 04_eda.ipynb
├── 05_feature_engineering.ipynb
├── 06_train_tune_evaluate.ipynb
└── README.md
```

## Pipeline

```
PostgreSQL (olist database)
        |
        v
01_read_and_join.ipynb
   - Reads 9 tables
   - Aggregates one-to-many tables (order_items, order_payments, order_reviews)
   - Builds ML table: ONE ROW = ONE ORDER
        |
        v
artifacts/ml_table.parquet
        |
        v
02_create_labels.ipynb
   - Creates binary target: is_late = 1 if actual delivery > estimated delivery
   - Excludes non-delivered orders and orders with missing dates
        |
        v
artifacts/labeled_ml_table.parquet
        |
        v
03_train_val_test_split.ipynb
   - Time-based split: Train (70%) | Validation (15%) | Test (15%)
        |
        v
artifacts/train.parquet | validation.parquet | test.parquet
        |
        v
04_eda.ipynb  [TRAIN ONLY]
   - 12-section structured EDA
   - Identifies features, distributions, leakage risks
        |
        v
artifacts/eda/
        |
        v
05_feature_engineering.ipynb
   - Engineers features from raw columns
   - Fits preprocessor on TRAIN ONLY
   - Transforms all three splits identically
        |
        v
artifacts/X_*.parquet | y_*.parquet | transformers/ | feature_list.json
        |
        v
06_train_tune_evaluate.ipynb
   - Baseline -> Logistic Regression -> Random Forest
   - Tunes on TRAIN via cross-validation
   - Selects model using VALIDATION
   - Evaluates ONCE on TEST
        |
        v
artifacts/model/final_model.joblib | results.json
```

## Data Source

PostgreSQL 16 running in Docker container `olist_postgres`.
Database: `olist` containing the Brazilian e-commerce Olist dataset.

Connection: `postgresql+psycopg2://postgres:postgres@127.0.0.1:5433/olist`

## Data Grain

**ONE ROW = ONE ORDER**

The `orders` table defines the grain. One-to-many child tables
(order_items, order_payments, order_reviews) must be aggregated before joining:

- `orders -> order_items` (one-to-many: multiple products per order)
- `orders -> order_payments` (one-to-many: multiple payment methods)
- `orders -> order_reviews` (one-to-many: rare but possible)

Direct join would cause row multiplication. Example:
3 items x 2 payments x 2 reviews = 12 rows for ONE order.

## Label Definition

`is_late = 1` if `order_delivered_customer_date > order_estimated_delivery_date`

Only labeled for orders where:
- `order_status == 'delivered'`
- Both delivery dates are present (not null)

## Split Strategy

**Time-based split** (chronological order by `order_purchase_timestamp`):
- Train: oldest 70% of orders
- Validation: next 15%
- Test: most recent 15%

Rationale: Simulates real deployment where model is trained on historical data
and predicts for new incoming orders.

## EDA

EDA is performed on TRAINING DATA ONLY.
Validation and test data are never examined during EDA.

## Feature Engineering

### Safe Features (available at order placement time)
- Order item aggregates: item_count, total_price, total_freight, unique sellers/products
- Payment aggregates: payment_count, total_payment_value, payment_type
- Customer location: customer_state, customer_city
- Date/time features from order_purchase_timestamp
- estimated_delivery_days (from purchase to seller's estimate)

### Excluded Features (leakage)
- `order_delivered_customer_date`: used to construct the label
- `order_delivered_carrier_date`: arrives after order
- `avg_review_score` / `review_count`: arrive after delivery

### Preprocessing (fitted on TRAIN only, transforms all splits)
- Numerical: Median imputation + StandardScaler
- Categorical: Constant imputation + OneHotEncoder

## Modeling

1. **Baseline**: DummyClassifier (majority class) -- minimum bar to beat
2. **Logistic Regression**: interpretable linear model with class_weight=balanced
3. **Random Forest**: ensemble model, tuned via RandomizedSearchCV (20 iter, 3-fold CV)
4. Final model selected based on **Validation F1 score**
5. Test evaluated **ONCE**, at the very end

## Metrics

Primary metrics for imbalanced binary classification:
- **F1 (late class)**: balances precision and recall for the minority class
- **ROC-AUC**: discrimination ability across thresholds
- **PR-AUC**: more informative than ROC-AUC under severe class imbalance

Accuracy is reported but NOT used for model selection.

## Reproducibility

All notebooks use `RANDOM_STATE = 42`.
Run notebooks in order (01 -> 02 -> 03 -> 04 -> 05 -> 06).
Each notebook reads its input from disk (artifact files), not from in-memory variables.
