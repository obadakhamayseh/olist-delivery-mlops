-- =============================================================================
-- MLOps Training 2026/2027 — Task 1: Data Ingestion
-- Script: sql/load_data.sql
-- Description: Ingests Olist CSV dataset files mounted at /data into PostgreSQL
-- =============================================================================

-- 1. Ingest Customers
COPY customers
FROM '/data/olist_customers_dataset.csv'
WITH (FORMAT csv, HEADER true);

-- 2. Ingest Geolocation
COPY geolocation
FROM '/data/olist_geolocation_dataset.csv'
WITH (FORMAT csv, HEADER true);

-- 3. Ingest Orders
COPY orders
FROM '/data/olist_orders_dataset.csv'
WITH (FORMAT csv, HEADER true);

-- 4. Ingest Order Items
COPY order_items
FROM '/data/olist_order_items_dataset.csv'
WITH (FORMAT csv, HEADER true);

-- 5. Ingest Order Payments
COPY order_payments
FROM '/data/olist_order_payments_dataset.csv'
WITH (FORMAT csv, HEADER true);

-- 6. Ingest Order Reviews
COPY order_reviews
FROM '/data/olist_order_reviews_dataset.csv'
WITH (FORMAT csv, HEADER true);

-- 7. Ingest Products
COPY products
FROM '/data/olist_products_dataset.csv'
WITH (FORMAT csv, HEADER true);

-- 8. Ingest Sellers
COPY sellers
FROM '/data/olist_sellers_dataset.csv'
WITH (FORMAT csv, HEADER true);

-- 9. Ingest Product Category Name Translation
COPY product_category_name_translation
FROM '/data/product_category_name_translation.csv'
WITH (FORMAT csv, HEADER true);
