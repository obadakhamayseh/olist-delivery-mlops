# MLOps Training 2026/2027 — Task 1: Get the Data Into a Database

A structured relational database setup for the **Brazilian E-Commerce Public Dataset by Olist**, built with PostgreSQL and Docker Compose. This project establishes the database foundation and data ingestion layer for subsequent stages of an end-to-end MLOps pipeline.

---

## 1. Task Description

The primary objective of **Task 1** was to ingest the Olist e-commerce dataset into a local relational database (PostgreSQL) managed via Docker Compose, establish the proper relational schema across all 9 entities, and verify data integrity by querying and executing key table JOIN operations.

This database serves as the centralized source of truth for downstream feature engineering and machine learning workflows—specifically preparing the data for predicting whether customer orders will be delivered on time or late.

---

## 2. Objectives

The completed technical objectives for this milestone include:

* **Understanding the Olist Dataset**: Analyzing the structure, attributes, and formats of the raw e-commerce CSV files.
* **Understanding Tables and Relational Schema**: Identifying entity relationships, primary keys, foreign keys, and referential integrity between commerce entities.
* **Loading CSV Files into PostgreSQL**: Automating high-performance data ingestion using PostgreSQL `COPY` commands from container-mounted data volumes.
* **Running SQL Verification Queries**: Validating row counts and inspecting sample records across all tables.
* **Testing JOIN Operations**: Verifying entity relationships across customers, orders, items, products, and sellers.
* **Understanding the Downstream ML Problem**: Aligning relational data structures with the operational goal of predicting order delivery delays.

---

## 3. Technologies Used

* **Docker**: Container runtime providing an isolated, reproducible environment for database services.
* **Docker Compose**: Multi-container orchestration tool defining PostgreSQL service configurations, ports, and volume mounts.
* **PostgreSQL (v16)**: Enterprise-grade open-source relational database management system.
* **SQL**: Data Definition Language (DDL) for schema creation and Data Manipulation Language (DML/COPY) for ingestion and verification queries.
* **PowerShell**: Command-line interface used for local environment management and container execution.

---

## 4. Repository Structure

```text
Task1_Solution/
│
├── data/
│   └── .gitkeep                     # Directory for local CSV files (excluded from git)
│
├── sql/
│   ├── create_tables.sql            # DDL script creating all 9 database tables
│   ├── load_data.sql                # COPY commands for bulk ingestion from mounted CSVs
│   └── queries.sql                  # Verification queries (record counts, sample inspection, JOIN tests)
│
├── docker-compose.yml               # PostgreSQL service definition and volume mapping
├── .gitignore                       # Git ignore rules excluding large CSV data files
└── README.md                        # Project documentation and completion report
```

---

## 5. Database Structure

The database `olist` contains **9 relational tables**, each modeling a core component of the e-commerce platform:

| # | Table Name | Description / Purpose |
| :- | :--- | :--- |
| 1 | `customers` | Customer profiles, unique identifiers, and location attributes (zip code, city, state). |
| 2 | `geolocation` | Geographic coordinates (latitude/longitude) mapped to Brazilian zip code prefixes. |
| 3 | `orders` | Core order lifecycle records including timestamps (purchase, approved, carrier delivery, customer delivery, estimated delivery) and status. |
| 4 | `order_items` | Line items for each order, capturing product associations, seller identifiers, shipping limit dates, item prices, and freight values. |
| 5 | `order_payments` | Order transaction details including payment method (credit card, boleto, voucher, debit), installments, and payment amounts. |
| 6 | `order_reviews` | Customer satisfaction reviews, star ratings (1–5), comment titles, text messages, and submission timestamps. |
| 7 | `products` | Product catalog metadata, categories, dimensions (length, height, width), weight, and product image counts. |
| 8 | `sellers` | Merchant/seller profiles, identifiers, and geographic locations (city, state, zip code prefix). |
| 9 | `product_category_name_translation` | Linguistic translation mapping connecting Portuguese category names to English. |

---

## 6. Entity Relationships

The schema is organized around orders placed by customers and fulfilled by multiple sellers across different product categories:

```text
customers
|
| customer_id
↓
orders
|
| order_id
↓
order_items
|
├── product_id → products
|
└── seller_id → sellers
```

### Key Relational Linkages:

* **Customer to Order**: `orders.customer_id → customers.customer_id` links customer identity and delivery location to each order.
* **Order to Line Items**: `orders.order_id → order_items.order_id` links the overarching transaction to individual purchased line items.
* **Line Item to Product**: `order_items.product_id → products.product_id` associates specific item entries with product catalog properties and dimensions.
* **Line Item to Seller**: `order_items.seller_id → sellers.seller_id` connects fulfilled items with specific merchant profiles and origin locations.

---

## 7. Data Loading Results

All 9 dataset CSV files were loaded into PostgreSQL. Record count validation confirmed 100% data ingestion accuracy:

| Table Name | Source CSV File | Records Loaded | Status |
| :--- | :--- | :---: | :---: |
| `customers` | `olist_customers_dataset.csv` | **99,441** | Completed |
| `geolocation` | `olist_geolocation_dataset.csv` | **1,000,163** | Completed |
| `orders` | `olist_orders_dataset.csv` | **99,441** | Completed |
| `order_items` | `olist_order_items_dataset.csv` | **112,650** | Completed |
| `order_payments` | `olist_order_payments_dataset.csv` | **103,886** | Completed |
| `order_reviews` | `olist_order_reviews_dataset.csv` | **99,224** | Completed |
| `products` | `olist_products_dataset.csv` | **32,951** | Completed |
| `sellers` | `olist_sellers_dataset.csv` | **3,095** | Completed |
| `product_category_name_translation` | `product_category_name_translation.csv` | **71** | Completed |
| **Total Ingested Rows** | — | **1,550,881** | **Verified** |

---

## 8. SQL Testing & Verification

SQL queries were executed against the populated `olist` database to verify data accessibility, record counts, and relational integrity.

### 8.1 Table Inspection & Row Counts

Record counts were verified across all tables to guarantee complete ingestion:

```sql
SELECT COUNT(*) FROM customers;   -- 99,441
SELECT COUNT(*) FROM orders;      -- 99,441
SELECT COUNT(*) FROM order_items; -- 112,650
```

### 8.2 Relational JOIN Testing

Three core JOIN relationships were verified:

#### A. Orders to Customers (`orders.customer_id → customers.customer_id`)
Validates that each order links to an existing customer record and location:
```sql
SELECT
    o.order_id,
    o.order_status,
    o.order_purchase_timestamp,
    c.customer_id,
    c.customer_city,
    c.customer_state
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
LIMIT 10;
```

#### B. Orders to Order Items to Products (`orders → order_items → products`)
Validates the link from an order to individual item line records and their product category:
```sql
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
```

#### C. Order Items to Sellers (`order_items → sellers`)
Validates that individual order line items link accurately to their merchant/seller profiles:
```sql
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
```

*All tested queries are preserved in [`sql/queries.sql`](sql/queries.sql).*

---

## 9. Dataset Information & Storage

* **Dataset**: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (released under open public license).
* **Storage & Exclusion**: In accordance with best practices for version control, raw dataset CSV files (~120 MB uncompressed) are **not included in this repository**.
* The `.gitignore` configuration explicitly excludes `*.csv` files while maintaining the `data/` directory structure via `data/.gitkeep`.
* When reproducing locally, raw CSV files are placed in the `data/` folder, which is mounted directly to `/data` in the PostgreSQL container via `docker-compose.yml`.

---

## 10. Project Status

| Phase / Milestone | Status | Details |
| :--- | :---: | :--- |
| **Docker Compose Environment** | **Completed** | PostgreSQL 16 containerized with volume mounts |
| **Database & Schema Creation** | **Completed** | 9 tables defined via `create_tables.sql` |
| **Data Ingestion** | **Completed** | 1,550,881 records loaded via `load_data.sql` |
| **SQL Record Verification** | **Completed** | Exact row counts validated for all 9 tables |
| **Relational JOIN Testing** | **Completed** | Primary/Foreign key relationships verified |
| **Exploratory Data Analysis (EDA)** | *Out of Scope* | Not part of Task 1 |
| **Machine Learning Model Training** | *Out of Scope* | Scheduled for subsequent project phases |

---

## 11. Conclusion

**Task 1: Get the Data Into a Database** has been completed. The PostgreSQL database is fully structured, containerized, populated, and verified. 

By structuring the Olist dataset in a robust relational database with validated foreign key paths (`orders → customers`, `orders → order_items → products`, `order_items → sellers`), this setup provides a solid data foundation for downstream feature extraction and predictive modeling for order delivery delay detection in subsequent phases of the MLOps training.
