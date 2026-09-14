-- =============================================================================
-- MLOps Training 2026/2027 — Task 1: Verification & Testing Queries
-- Script: sql/queries.sql
-- Description: Queries used to inspect tables, verify row counts, and test JOIN relationships
-- =============================================================================

-- =============================================================================
-- 1. Table Inspection
-- =============================================================================

-- Inspect sample records from core tables
SELECT * FROM customers LIMIT 5;
SELECT * FROM orders LIMIT 5;
SELECT * FROM order_items LIMIT 5;
SELECT * FROM products LIMIT 5;
SELECT * FROM sellers LIMIT 5;
SELECT * FROM order_payments LIMIT 5;
SELECT * FROM order_reviews LIMIT 5;
SELECT * FROM geolocation LIMIT 5;
SELECT * FROM product_category_name_translation LIMIT 5;


-- =============================================================================
-- 2. Row Count Verification
-- =============================================================================

-- Verify loaded row counts across all 9 tables
-- Expected Result: 99,441
SELECT COUNT(*) AS total_customers FROM customers;

-- Expected Result: 1,000,163
SELECT COUNT(*) AS total_geolocation FROM geolocation;

-- Expected Result: 99,441
SELECT COUNT(*) AS total_orders FROM orders;

-- Expected Result: 112,650
SELECT COUNT(*) AS total_order_items FROM order_items;

-- Expected Result: 103,886
SELECT COUNT(*) AS total_order_payments FROM order_payments;

-- Expected Result: 99,224
SELECT COUNT(*) AS total_order_reviews FROM order_reviews;

-- Expected Result: 32,951
SELECT COUNT(*) AS total_products FROM products;

-- Expected Result: 3,095
SELECT COUNT(*) AS total_sellers FROM sellers;

-- Expected Result: 71
SELECT COUNT(*) AS total_category_translations FROM product_category_name_translation;


-- =============================================================================
-- 3. Relational JOIN Testing
-- =============================================================================

-- 3.1 Test JOIN: orders.customer_id -> customers.customer_id
-- Verifies that orders correctly link to customer profiles and location data
SELECT
    o.order_id,
    o.order_status,
    o.order_purchase_timestamp,
    c.customer_id,
    c.customer_unique_id,
    c.customer_city,
    c.customer_state
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
LIMIT 10;

-- 3.2 Test JOIN: orders -> order_items -> products
-- Verifies the link from an order to individual purchased items and product details
SELECT
    o.order_id,
    o.order_purchase_timestamp,
    oi.order_item_id,
    oi.price,
    oi.freight_value,
    p.product_id,
    p.product_category_name
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
JOIN products p ON oi.product_id = p.product_id
LIMIT 10;

-- 3.3 Test JOIN: order_items -> sellers
-- Verifies that items within an order link to corresponding merchant/seller records
SELECT
    oi.order_id,
    oi.order_item_id,
    oi.price,
    s.seller_id,
    s.seller_city,
    s.seller_state
FROM order_items oi
JOIN sellers s ON oi.seller_id = s.seller_id
LIMIT 10;
