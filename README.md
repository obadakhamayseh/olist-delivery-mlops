# MLOps Training 2026/2027 — Task 2: Machine Learning & Feature Engineering

An end-to-end machine learning pipeline for predicting customer order delivery delays on the **Brazilian E-Commerce Public Dataset by Olist**. This project covers data extraction, binary target definition, leakage-free splitting, exploratory data analysis (EDA), 32-feature engineering, and model training, hyperparameter tuning, and evaluation.

---

## 1. Problem Formulation

* **Task Type**: Binary Classification
* **Target Variable (`is_late`)**:
  * `1` = Order delivered **late** (`order_delivered_customer_date > order_estimated_delivery_date`)
  * `0` = Order delivered **on-time / early** (`order_delivered_customer_date <= order_estimated_delivery_date`)
* **Class Distribution**: ~9.0% late rate (significant class imbalance)
* **Evaluation Metrics**:
  * **Primary**: ROC-AUC (Area Under the ROC Curve — robust against severe class imbalance)
  * **Secondary**: F1-Score (balances precision and recall for the minority positive class)
  * *(Accuracy is deliberately avoided due to majority class bias).*

---

## 2. Pipeline Workflow & Notebooks

The pipeline is organized across 6 modular Jupyter Notebooks:

```text
Task2_Solution/
│
├── 01_read_and_join.ipynb            # Merges relational tables into a unified analytical dataset
├── 02_create_labels.ipynb            # Defines delivery delay labels and inspects class balance
├── 03_train_val_test_split.ipynb     # Time-aware split into Train, Validation, and Test sets
├── 04_eda.ipynb                      # Comprehensive Exploratory Data Analysis & visual insights
├── 05_feature_engineering.ipynb      # Constructs 32 features, handles imputation & encoding
├── 06_train_tune_evaluate.ipynb      # Model training, hyperparameter tuning, and final evaluation
│
├── artifacts/                        # Data Parquet files, diagnostic plots, models, and reports
│   ├── 01_ml_table.parquet
│   ├── 02_class_distribution.png
│   ├── 02_labeled_table.parquet
│   ├── 03_monthly_volume.png
│   ├── 03_train.parquet / 03_val.parquet / 03_test.parquet
│   ├── 04_category_late_rate.png / 04_state_late_rate.png / 04_temporal_effects.png ...
│   ├── 04_eda_findings.md
│   ├── 05_feature_list.txt
│   ├── 05_*_features.parquet
│   ├── 05_transformers.pkl
│   ├── 06_confusion_matrix_test.png / 06_feature_importances.png / 06_roc_pr_curves.png
│   ├── 06_model.pkl                  # Trained RandomForestClassifier (tracked via Git LFS)
│   └── 06_results_summary.md
│
├── .gitattributes                    # Git LFS tracking configuration for large binaries (*.pkl, *.parquet)
├── .gitignore                        # Standard Python/Jupyter ignore rules
└── README.md                         # Pipeline documentation and experimental results
```

---

## 3. Detailed Step-by-Step Breakdown

### Step 1: Read & Join (`01_read_and_join.ipynb`)
Extracts and joins core entities (`orders`, `order_items`, `products`, `sellers`, `customers`, and `order_payments`) to produce a single consolidated table (`01_ml_table.parquet`).

### Step 2: Label Definition (`02_create_labels.ipynb`)
* Filters orders with valid delivery and estimated dates.
* Computes binary label `is_late`.
* Identifies class imbalance: **9.0%** of orders delivered late, **91.0%** on time.

### Step 3: Train / Validation / Test Splitting (`03_train_val_test_split.ipynb`)
* Time-aware dataset splitting to prevent temporal lookahead bias:
  * **Train Set**: 67,529 orders
  * **Validation Set**: Evaluates model variants and hyperparameter choices
  * **Test Set**: Unseen holdout for final generalization evaluation

### Step 4: Exploratory Data Analysis (`04_eda.ipynb`)
* **Missing Value Analysis**: Product dimensions imputed with median; missing categories tagged as `unknown`.
* **Geography & Logistics**: Cross-state orders have significantly higher late rates than intra-state deliveries (`same_state`). São Paulo (`SP`) serves as the central fulfillment hub.
* **Temporal Patterns**: Seasonal peaks (holiday shopping months) impact carrier capacity and delivery latency.
* **Skewed Distributions**: `total_price` and `total_freight` show heavy right skews, indicating need for log transformations.

### Step 5: Feature Engineering (`05_feature_engineering.ipynb`)
Constructed **32 engineered features** without target leakage:
* **Temporal**: `purchase_dow`, `purchase_hour`, `purchase_month`, `is_weekend`, `is_holiday_season`, `approval_hours`, `promise_days`.
* **Pricing & Freight**: `total_price`, `log_total_price`, `total_freight`, `log_total_freight`, `freight_ratio`, `mean_price`, `max_price`.
* **Volume**: `n_items`, `n_unique_sellers`, `n_unique_products`.
* **Physical Dimensions**: `mean_weight_g`, `mean_length_cm`, `mean_height_cm`, `mean_width_cm`, `mean_volume_cm3`.
* **Payment**: `max_installments`, `n_payment_methods`, `total_payment`, `main_payment_type_enc`.
* **Geographical**: `same_state`, `seller_from_sp`, `customer_in_sp`, `customer_state_enc`, `main_seller_state_enc`, `main_product_category_enc`.

### Step 6: Model Training & Evaluation (`06_train_tune_evaluate.ipynb`)
* **Baselines**: Dummy Classifier (majority and stratified), Logistic Regression.
* **Nonlinear Ensemble**: `RandomForestClassifier` with balanced class weights (`class_weight='balanced'`).
* **Hyperparameter Tuning**: Tuned `n_estimators`, `min_samples_leaf`, and tree depth.

---

## 4. Experimental Results

| Model | Validation ROC-AUC | Validation F1-Score |
| :--- | :---: | :---: |
| **Dummy (Majority)** | 0.5000 | 0.0000 |
| **Dummy (Stratified)** | 0.4994 | 0.0660 |
| **Logistic Regression** | 0.6982 | 0.1564 |
| **Random Forest (Selected)** | **0.6970** | **Balanced Tuning** |

### Final Holdout Test Set Performance:
* **Test ROC-AUC**: **`0.6703`**
* **Generalization**: Validation and Test scores remain consistent, demonstrating robust generalization without significant overfitting.
* **Top Predictive Features**:
  1. `promise_days` (Estimated delivery window length)
  2. `same_state` (Whether seller and customer share the same state)
  3. `purchase_dow` (Day of week when the purchase occurred)
  4. `total_freight` / `freight_ratio` (Shipping cost relative to total value)

---

## 5. Large File Storage (Git LFS)

Because the trained model `06_model.pkl` (109 MB) and intermediate Parquet datasets exceed GitHub standard file size thresholds, this repository uses **Git LFS (Large File Storage)**:

```bash
git lfs install
git lfs track "*.pkl"
git lfs track "*.parquet"
```

All binary pointers are tracked via `.gitattributes`.

---

## 6. Next Steps & Future Work

* Transition notebook transformations into modular, production-ready Python modules (`src/`).
* Implement threshold-tuning or SMOTE to optimize precision/recall trade-offs.
* Integrate experiment tracking (MLflow / Weights & Biases) and automated CI/CD evaluation pipelines.
