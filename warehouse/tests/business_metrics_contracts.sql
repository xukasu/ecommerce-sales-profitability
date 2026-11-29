BEGIN;

INSERT INTO warehouse.load_batch (load_batch_id, source_version) VALUES (9101, 'metric-contract-fixture');
INSERT INTO warehouse.dim_date (calendar_date) VALUES
    (DATE '2091-01-10'), (DATE '2091-01-20'), (DATE '2091-01-21'),
    (DATE '2091-01-22'), (DATE '2091-01-23'), (DATE '2091-02-01');
INSERT INTO warehouse.dim_customer (customer_unique_id) VALUES ('metric-c1'), ('metric-c2'), ('metric-c3');
INSERT INTO warehouse.dim_product (product_id) VALUES ('metric-p1');
INSERT INTO warehouse.dim_seller (seller_id) VALUES
    ('metric-s1'), ('metric-s2'), ('metric-s3'), ('metric-s4'), ('metric-s5');

INSERT INTO warehouse.fact_order (
    order_id, customer_unique_id, order_status, purchase_ts, purchase_date,
    item_coverage_suitable, load_batch_id
) VALUES
    ('metric-o1', 'metric-c1', 'delivered', '2091-01-10', '2091-01-10', true, 9101),
    ('metric-o2', 'metric-c1', 'delivered', '2091-01-20', '2091-01-20', true, 9101),
    ('metric-o3', 'metric-c2', 'delivered', '2091-01-21', '2091-01-21', true, 9101),
    ('metric-o4', 'metric-c3', 'canceled',  '2091-01-22', '2091-01-22', true, 9101),
    ('metric-o5', NULL,        'delivered', '2091-01-23', '2091-01-23', true, 9101),
    ('metric-o6', 'metric-c3', 'delivered', '2091-02-01', '2091-02-01', true, 9101);

INSERT INTO warehouse.fact_order_item (
    order_id, order_item_id, product_id, seller_id, price_brl, freight_brl, load_batch_id
) VALUES
    ('metric-o1', 1, 'metric-p1', 'metric-s1', 60, 2, 9101),
    ('metric-o2', 1, 'metric-p1', 'metric-s2', 20, 2, 9101),
    ('metric-o3', 1, 'metric-p1', 'metric-s3', 10, 2, 9101),
    ('metric-o4', 1, 'metric-p1', 'metric-s4', 10, 2, 9101),
    ('metric-o5', 1, 'metric-p1', 'metric-s5',  0, 2, 9101),
    ('metric-o6', 1, 'metric-p1', 'metric-s1', 99, 2, 9101);

DO $test$
DECLARE
    result record;
BEGIN
    SELECT * INTO STRICT result FROM reporting.seller_concentration('2091-01-01', '2091-02-01');
    IF (result.seller_count, result.sellers_to_80_pct, result.top_20_pct_sellers,
        result.top_20_pct_share_pct, result.total_merchandise_brl)
        IS DISTINCT FROM (5::bigint, 2::bigint, 1::bigint, 60::numeric, 100::numeric) THEN
        RAISE EXCEPTION 'Expected half-open seller window, zero-price seller, and exact 80%% threshold';
    END IF;

    SELECT * INTO STRICT result FROM reporting.seller_concentration('2091-01-23', '2091-01-24');
    IF result.seller_count <> 1 OR result.total_merchandise_brl <> 0
        OR result.sellers_to_80_pct IS NOT NULL OR result.top_20_pct_share_pct IS NOT NULL THEN
        RAISE EXCEPTION 'Zero merchandise does not support a seller share';
    END IF;

    SELECT * INTO STRICT result FROM reporting.seller_concentration('2091-01-01', '2091-01-02');
    IF result.seller_count <> 0 OR result.total_merchandise_brl <> 0
        OR result.sellers_to_80_pct IS NOT NULL OR result.top_20_pct_share_pct IS NOT NULL THEN
        RAISE EXCEPTION 'Empty seller window should have zero counts and unavailable share';
    END IF;

    BEGIN
        PERFORM reporting.seller_concentration('2091-02-01', '2091-02-01');
        RAISE EXCEPTION 'An invalid seller window must fail explicitly';
    EXCEPTION WHEN invalid_parameter_value THEN
        NULL;
    END;

    SELECT * INTO STRICT result FROM reporting.repeat_customer_rate('2091-01-01', '2091-02-01');
    IF (result.eligible_customers, result.repeat_customers, result.observed_repeat_purchase_rate_pct)
        IS DISTINCT FROM (2::bigint, 1::bigint, 50::numeric) THEN
        RAISE EXCEPTION 'Observed repeat rate must use distinct eligible customers and purchases';
    END IF;

    SELECT * INTO STRICT result FROM reporting.repeat_customer_rate('2091-01-01', '2091-01-02');
    IF result.eligible_customers <> 0 OR result.repeat_customers <> 0
        OR result.observed_repeat_purchase_rate_pct IS NOT NULL THEN
        RAISE EXCEPTION 'Empty customer population must leave the repeat rate unavailable';
    END IF;
END;
$test$;

SELECT 6 AS passed_checks, 'business metric contracts' AS suite;

ROLLBACK;
