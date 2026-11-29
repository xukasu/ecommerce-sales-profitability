-- Run once as a database administrator in the loaded Olist database.
BEGIN;

CREATE ROLE olist_dbt_transform NOLOGIN;
CREATE ROLE olist_bi_reader NOLOGIN;
CREATE SCHEMA analytics AUTHORIZATION olist_dbt_transform;

GRANT USAGE ON SCHEMA warehouse, reporting TO olist_dbt_transform;
GRANT SELECT ON warehouse.dim_product, warehouse.dim_seller, warehouse.dim_customer
    TO olist_dbt_transform;
GRANT SELECT ON reporting.calendar, reporting.order_items, reporting.order_performance,
    reporting.monthly_commercial, reporting.monthly_fulfillment TO olist_dbt_transform;
GRANT EXECUTE ON FUNCTION reporting.customer_rfm(date, date),
    reporting.seller_concentration(date, date) TO olist_dbt_transform;

GRANT USAGE ON SCHEMA analytics TO olist_bi_reader;
ALTER DEFAULT PRIVILEGES FOR ROLE olist_dbt_transform IN SCHEMA analytics
    GRANT SELECT ON TABLES TO olist_bi_reader;

COMMIT;
