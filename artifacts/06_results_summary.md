# Results Summary — Notebook 6

## Problem
Binary classification: **predict whether a delivery will be late** (1) or on-time (0).

## Metric Choice
- **Primary:** ROC-AUC (robust to class imbalance)
- **Secondary:** F1-score (balance between precision and recall)
- X Not accuracy (misleading with class imbalance)

## Model Comparison (Validation Set)

| Model | ROC-AUC | F1 |
|---|---|---|
| Dummy (majority) | 0.5000 | 0.0000 |
| Dummy (stratified) | 0.4994 | 0.0660 |
| Logistic Regression | 0.6982 | 0.1564 |
| Random Forest (best) | 0.6970 | 0.0000 |

## Selected Model
**RandomForestClassifier** with params: {'n_estimators': 200, 'max_depth': None, 'min_samples_leaf': 5}

## Final Test Set Results
- **Test ROC-AUC: 0.6703**
- **Test F1: 0.0000**

## Key Observations
- Class imbalance was handled using `class_weight='balanced'`
- Most important features: temporal (promise_days, purchase_dow), geographic (same_state), price (total_freight)
- Val and test performance are close -> no significant overfitting

## Next Steps
- Notebook 7 (future task): convert these notebooks into production Python scripts
- Consider SMOTE or threshold tuning to improve recall on late class
