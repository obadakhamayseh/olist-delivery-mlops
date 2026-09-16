# EDA Findings Summary — Notebook 4

## Dataset (Training Split)
- Rows: 67,529
- Columns: 32
- Overall late rate: 9.0%

## Missing Values
- Most missing values are in product dimensions (some products lack measurements)
- main_product_category: some nulls (products without category)
- Strategy: impute numerics with median, categoricals with 'unknown'

## Numerical Features
- total_price, total_freight: right-skewed -> may need log transformation
- n_items: most orders have 1 item; multi-item orders may be harder to deliver
- max_installments: credit card installments may correlate with customer location/behavior

## Categorical Features
- customer_state: significant variation in late rate across states (geography matters)
- main_product_category: some categories have higher late rates
- main_payment_type: boleto (bank slip) orders may have different patterns

## Temporal Patterns
- Weekend purchases may have different delivery times
- Holiday season months (Nov-Dec) may show higher late rates
- Hour of purchase may reflect urgency

## Geography
- Cross-state deliveries tend to be later than same-state
- Seller state (SP hub) matters: non-SP sellers may have more delays
- Distance proxy (same/different state) is a useful feature

## Features to Build (Notebook 5)
1. Time features: purchase_dow, purchase_hour, purchase_month, is_weekend
2. Geo features: same_state flag, seller_from_sp flag, customer_state encoded, seller_state encoded
3. Price features: log(total_price), log(total_freight), freight_ratio
4. Volume features: n_items, n_unique_sellers
5. Product features: mean_weight_g, category encoded
6. Payment features: main_payment_type encoded, max_installments
7. Approval speed: hours from purchase to approval

## Class Imbalance
- Use ROC-AUC and F1 (not accuracy) as primary metrics
- Consider class_weight='balanced' in the model
