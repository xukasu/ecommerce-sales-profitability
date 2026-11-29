-- Run after the warehouse and reporting migrations. Fixture data and assertions are temporary.
BEGIN;

CREATE TEMP TABLE reporting_contract_results (contract_name text PRIMARY KEY);

CREATE FUNCTION pg_temp.assert_contract(condition boolean, contract_name text)
RETURNS void
LANGUAGE plpgsql
AS $$
BEGIN
    IF condition IS DISTINCT FROM TRUE THEN
        RAISE EXCEPTION 'Reporting contract failed: %', contract_name;
    END IF;
    INSERT INTO reporting_contract_results VALUES (contract_name);
END;
$$;

CREATE TEMP TABLE reporting_contract_batch (load_batch_id bigint PRIMARY KEY);

WITH inserted AS (
    INSERT INTO warehouse.load_batch (source_version)
    VALUES ('reporting-contract-fixture')
    RETURNING load_batch_id
)
INSERT INTO reporting_contract_batch SELECT load_batch_id FROM inserted;

INSERT INTO warehouse.dim_date (calendar_date)
VALUES
    (DATE '2090-01-10'), (DATE '2090-01-15'), (DATE '2090-01-20'),
    (DATE '2090-01-22'), (DATE '2090-01-23'), (DATE '2090-01-25'),
    (DATE '2090-02-01'), (DATE '2090-03-01')
ON CONFLICT (calendar_date) DO NOTHING;

INSERT INTO warehouse.dim_customer (customer_unique_id)
VALUES ('qa-contract-customer-a'), ('qa-contract-customer-b'), ('qa-contract-customer-c');

INSERT INTO warehouse.dim_product (product_id, category_name, category_name_en)
VALUES
    ('qa-contract-product-a', 'utilidades_domesticas', 'housewares'),
    ('qa-contract-product-b', NULL, NULL),
    ('qa-contract-product-c', 'brinquedos', NULL);

INSERT INTO warehouse.dim_seller (seller_id, seller_state)
VALUES ('qa-contract-seller-a', 'SP'), ('qa-contract-seller-b', 'RJ');

INSERT INTO warehouse.fact_order (
    order_id, customer_unique_id, customer_state, order_status, purchase_ts,
    purchase_date, delivered_ts, estimated_delivery_date, item_coverage_suitable,
    unattributed_item_exclusions_exist, load_batch_id
)
SELECT
    order_id, customer_id, state, status, purchased_at::timestamp,
    purchased_at::date, delivered_at::timestamp, estimated_date::date,
    coverage_suitable, unattributed_exclusions, batch.load_batch_id
FROM (VALUES
    ('qa-contract-order-a', 'qa-contract-customer-a', 'SP', 'delivered',
     '2090-01-10 10:00:00', '2090-01-12 18:00:00', '2090-01-12', true, false),
    ('qa-contract-order-b', 'qa-contract-customer-a', 'SP', 'delivered',
     '2090-01-15 08:00:00', '2090-01-19 08:00:00', '2090-01-18', false, false),
    ('qa-contract-order-c', 'qa-contract-customer-b', 'RJ', 'delivered',
     '2090-01-20 10:00:00', '2090-01-21 10:00:00', NULL, true, false),
    ('qa-contract-order-d', 'qa-contract-customer-b', 'RJ', 'delivered',
     '2090-01-22 10:00:00', NULL, '2090-01-24', true, false),
    ('qa-contract-order-e', 'qa-contract-customer-a', 'SP', 'canceled',
     '2090-01-23 10:00:00', '2090-01-24 10:00:00', '2090-01-24', true, false),
    ('qa-contract-order-f', 'qa-contract-customer-a', 'SP', 'delivered',
     '2090-02-01 10:00:00', '2090-02-02 10:00:00', '2090-02-03', true, false),
    ('qa-contract-order-g', NULL, NULL, 'canceled',
     NULL, NULL, NULL, false, false),
    ('qa-contract-order-h', 'qa-contract-customer-c', 'RJ', 'delivered',
     '2090-03-01 10:00:00', '2090-03-01 08:00:00', '2090-03-01', false, false),
    ('qa-contract-order-i', NULL, NULL, 'delivered',
     '2090-01-25 12:00:00', '2090-01-26 12:00:00', '2090-01-24', true, true)
) AS fixture (order_id, customer_id, state, status, purchased_at, delivered_at, estimated_date,
              coverage_suitable, unattributed_exclusions)
CROSS JOIN reporting_contract_batch AS batch;

INSERT INTO warehouse.fact_order_item (
    order_id, order_item_id, product_id, seller_id, price_brl, freight_brl, load_batch_id
)
SELECT fixture.*, batch.load_batch_id
FROM (VALUES
    ('qa-contract-order-a', 1, 'qa-contract-product-a', 'qa-contract-seller-a', 100.00, 12.00),
    ('qa-contract-order-a', 2, 'qa-contract-product-b', 'qa-contract-seller-b',  40.00,  8.00),
    ('qa-contract-order-b', 1, 'qa-contract-product-a', 'qa-contract-seller-a',  60.00,  5.00),
    ('qa-contract-order-c', 1, 'qa-contract-product-c', 'qa-contract-seller-b',  20.00,  2.00),
    ('qa-contract-order-e', 1, 'qa-contract-product-b', 'qa-contract-seller-a',  10.00,  1.00),
    ('qa-contract-order-f', 1, 'qa-contract-product-a', 'qa-contract-seller-a',  70.00,  7.00),
    ('qa-contract-order-g', 1, 'qa-contract-product-b', 'qa-contract-seller-b',   5.00,  1.00),
    ('qa-contract-order-i', 1, 'qa-contract-product-a', 'qa-contract-seller-a',   0.00,  0.00)
) AS fixture (order_id, order_item_id, product_id, seller_id, price_brl, freight_brl)
CROSS JOIN reporting_contract_batch AS batch;

INSERT INTO warehouse.fact_order_payment (order_id, payment_sequential, payment_value_brl, load_batch_id)
SELECT fixture.*, batch.load_batch_id
FROM (VALUES
    ('qa-contract-order-a', 1,  50.00),
    ('qa-contract-order-a', 2, 110.00),
    ('qa-contract-order-d', 1,  99.00)
) AS fixture (order_id, payment_sequential, payment_value_brl)
CROSS JOIN reporting_contract_batch AS batch;

INSERT INTO warehouse.fact_order_review (
    order_id, review_observation_count, valid_review_count, review_score_sum,
    review_identity_issue, load_batch_id
)
SELECT fixture.*, batch.load_batch_id
FROM (VALUES
    ('qa-contract-order-a', 3, 2, 8, true),
    ('qa-contract-order-b', 1, 1, 3, false),
    ('qa-contract-order-c', 1, 1, 5, false),
    ('qa-contract-order-d', 1, 1, 2, false),
    ('qa-contract-order-f', 1, 1, 1, false),
    ('qa-contract-order-h', 2, 0, 0, true)
) AS fixture (order_id, review_observation_count, valid_review_count, review_score_sum, review_identity_issue)
CROSS JOIN reporting_contract_batch AS batch;

DO $$
BEGIN
    PERFORM pg_temp.assert_contract(
        (SELECT count(*) = 9 AND count(DISTINCT order_id) = 9
         FROM reporting.order_performance WHERE order_id LIKE 'qa-contract-order-%'),
        'order_performance_grain'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT count(*) = 8 AND count(DISTINCT (order_id, order_item_id)) = 8
         FROM reporting.order_items WHERE order_id LIKE 'qa-contract-order-%'),
        'order_items_grain'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT eligible_item_count = 2 AND merchandise_brl = 140 AND freight_brl = 20
                AND payment_event_count = 2 AND payment_brl = 160
                AND order_average_review_score = 4 AND review_identity_issue
         FROM reporting.order_performance WHERE order_id = 'qa-contract-order-a'),
        'independent_item_payment_review_aggregation'
    );

    PERFORM pg_temp.assert_contract(
        ARRAY(SELECT reporting_category FROM reporting.order_items
              WHERE order_id = 'qa-contract-order-a' ORDER BY order_item_id)
        = ARRAY['housewares', 'Unknown category']
        AND
        (SELECT reporting_category = 'brinquedos' FROM reporting.order_items
         WHERE order_id = 'qa-contract-order-c'),
        'category_language_precedence_and_unknown_fallback'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT eligible_item_count = 0 AND merchandise_brl IS NULL AND freight_brl IS NULL
                AND payment_event_count = 1 AND payment_brl = 99 AND item_coverage_complete IS FALSE
         FROM reporting.order_performance WHERE order_id = 'qa-contract-order-d'),
        'payment_only_order_keeps_item_subtotals_unknown'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT late_delivery IS FALSE AND abs(delivery_days - 56.0 / 24) < 1e-10
         FROM reporting.order_performance WHERE order_id = 'qa-contract-order-a'),
        'estimated_calendar_date_includes_same_day_delivery'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT late_delivery IS TRUE AND delivery_days = 4
         FROM reporting.order_performance WHERE order_id = 'qa-contract-order-b'),
        'late_delivery_requires_a_later_calendar_date'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT late_delivery IS NULL AND delivery_days = 1
         FROM reporting.order_performance WHERE order_id = 'qa-contract-order-c'),
        'unavailable_estimate_preserves_valid_duration'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT late_delivery IS NULL AND delivery_days IS NULL
         FROM reporting.order_performance WHERE order_id = 'qa-contract-order-d'),
        'missing_delivery_stays_unknown'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT late_delivery IS NULL AND delivery_days IS NULL
                AND order_average_review_score IS NULL AND review_identity_issue
         FROM reporting.order_performance WHERE order_id = 'qa-contract-order-h'),
        'invalid_chronology_and_unusable_reviews_stay_unknown'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT late_delivery IS NULL AND delivery_days = 1 AND item_coverage_complete IS FALSE
         FROM reporting.order_performance WHERE order_id = 'qa-contract-order-i'),
        'invalid_estimate_and_unattributed_exclusions'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT late_delivery IS NULL AND delivery_days IS NULL AND merchandise_brl = 10
         FROM reporting.order_performance WHERE order_id = 'qa-contract-order-e'),
        'cancelled_order_retained_as_observed_commercial_activity_only'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT eligible_items = 6 AND represented_orders = 5 AND source_order_count = 6
                AND merchandise_brl = 230 AND freight_brl = 28
                AND abs(average_item_value_brl - 230.0 / 6) < 1e-9
         FROM reporting.monthly_commercial WHERE month_start = DATE '2090-01-01'),
        'monthly_commercial_counts_and_monetary_denominators'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT source_order_count = 1 AND eligible_items = 0 AND represented_orders = 0
                AND average_item_value_brl IS NULL
         FROM reporting.monthly_commercial WHERE month_start = DATE '2090-03-01'),
        'order_only_month_is_visible_without_average_item_value'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT delivered_orders = 5 AND punctuality_eligible_orders = 2 AND late_orders = 1
                AND late_rate_pct = 50 AND usable_durations = 4 AND abs(p90_delivery_days - 3.5) < 1e-10
                AND reviewed_orders = 4 AND review_coverage_pct = 80
         FROM reporting.monthly_fulfillment WHERE month_start = DATE '2090-01-01'),
        'monthly_fulfillment_uses_separate_eligibility_denominators'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT paired_duration_review_orders = 3
                AND abs(duration_review_pearson - expected.pearson) < 1e-10
         FROM reporting.monthly_fulfillment
         CROSS JOIN (SELECT corr(days, score) AS pearson
                     FROM (VALUES (56.0 / 24, 4), (4, 3), (1, 5)) AS pair (days, score)) AS expected
         WHERE month_start = DATE '2090-01-01'),
        'duration_review_correlation_uses_complete_order_pairs'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT paired_duration_review_orders = 1 AND duration_review_pearson IS NULL
         FROM reporting.monthly_fulfillment WHERE month_start = DATE '2090-02-01'),
        'duration_review_correlation_requires_three_pairs'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT delivered_orders = 1 AND punctuality_eligible_orders = 0 AND late_rate_pct IS NULL
                AND usable_durations = 0 AND p90_delivery_days IS NULL
                AND reviewed_orders = 0 AND review_coverage_pct = 0
         FROM reporting.monthly_fulfillment WHERE month_start = DATE '2090-03-01'),
        'zero_eligibility_does_not_produce_late_rate_or_duration_percentile'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT eligible_purchases = 2 AND last_purchase_date = DATE '2090-01-15' AND recency_days = 17
                AND observed_merchandise_brl = 200 AND complete_merchandise_brl IS NULL
         FROM reporting.customer_rfm(DATE '2090-01-10', DATE '2090-02-01')
         WHERE customer_unique_id = 'qa-contract-customer-a'),
        'rfm_inclusive_start_exclusive_snapshot_and_incomplete_coverage'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT eligible_purchases = 2 AND last_purchase_date = DATE '2090-01-22'
                AND observed_merchandise_brl = 20 AND complete_merchandise_brl IS NULL
         FROM reporting.customer_rfm(DATE '2090-01-10', DATE '2090-02-01')
         WHERE customer_unique_id = 'qa-contract-customer-b'),
        'rfm_counts_delivered_orders_without_eligible_items'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT eligible_purchases = 1 AND observed_merchandise_brl = 70 AND complete_merchandise_brl = 70
         FROM reporting.customer_rfm(DATE '2090-02-01', DATE '2090-03-01')
         WHERE customer_unique_id = 'qa-contract-customer-a'),
        'rfm_complete_merchandise_for_fully_covered_purchases'
    );

    PERFORM pg_temp.assert_contract(
        (SELECT count(*) = 2 FROM reporting.customer_rfm(DATE '2090-01-10', DATE '2090-02-01')),
        'rfm_requires_known_customer_and_eligible_purchase'
    );
END;
$$;

DO $$
DECLARE
    batch_id bigint := (SELECT load_batch_id FROM reporting_contract_batch);
BEGIN
    BEGIN
        INSERT INTO warehouse.fact_order_item
            (order_id, order_item_id, product_id, seller_id, price_brl, freight_brl, load_batch_id)
        VALUES ('qa-contract-order-a', 1, 'qa-contract-product-a', 'qa-contract-seller-a', 1, 1, batch_id);
        RAISE EXCEPTION 'Duplicate item business key was accepted';
    EXCEPTION WHEN unique_violation THEN
        PERFORM pg_temp.assert_contract(true, 'duplicate_item_business_key_rejected');
    END;

    BEGIN
        INSERT INTO warehouse.fact_order_item
            (order_id, order_item_id, product_id, seller_id, price_brl, freight_brl, load_batch_id)
        VALUES ('qa-contract-order-a', 3, 'qa-contract-product-a', 'qa-contract-seller-a', numeric 'NaN', 1, batch_id);
        RAISE EXCEPTION 'Nonfinite merchandise amount was accepted';
    EXCEPTION WHEN check_violation THEN
        PERFORM pg_temp.assert_contract(true, 'nonfinite_item_amount_rejected');
    END;

    BEGIN
        INSERT INTO warehouse.fact_order_payment (order_id, payment_sequential, payment_value_brl, load_batch_id)
        VALUES ('qa-contract-order-a', 3, -1, batch_id);
        RAISE EXCEPTION 'Negative payment amount was accepted';
    EXCEPTION WHEN check_violation THEN
        PERFORM pg_temp.assert_contract(true, 'negative_payment_amount_rejected');
    END;

    BEGIN
        INSERT INTO warehouse.fact_order_review
            (order_id, review_observation_count, valid_review_count, review_score_sum, load_batch_id)
        VALUES ('qa-contract-order-e', 1, 1, 6, batch_id);
        RAISE EXCEPTION 'Review score outside eligible bounds was accepted';
    EXCEPTION WHEN check_violation THEN
        PERFORM pg_temp.assert_contract(true, 'impossible_review_score_sum_rejected');
    END;

    BEGIN
        INSERT INTO warehouse.fact_order (order_id, order_status, purchase_ts, purchase_date, load_batch_id)
        VALUES ('qa-contract-order-invalid-date', 'canceled', TIMESTAMP '2090-01-10 10:00:00', DATE '2090-01-15', batch_id);
        RAISE EXCEPTION 'Inconsistent purchase timestamp and date were accepted';
    EXCEPTION WHEN check_violation THEN
        PERFORM pg_temp.assert_contract(true, 'purchase_timestamp_and_date_must_agree');
    END;

    BEGIN
        INSERT INTO warehouse.fact_order_item
            (order_id, order_item_id, product_id, seller_id, price_brl, freight_brl, load_batch_id)
        VALUES ('qa-contract-missing-order', 1, 'qa-contract-product-a', 'qa-contract-seller-a', 1, 1, batch_id);
        RAISE EXCEPTION 'Orphan order item was accepted';
    EXCEPTION WHEN foreign_key_violation THEN
        PERFORM pg_temp.assert_contract(true, 'orphan_order_item_rejected');
    END;

    IF (SELECT count(*) FROM reporting_contract_results) <> 28 THEN
        RAISE EXCEPTION 'Unexpected number of completed reporting contracts';
    END IF;
END;
$$;

SELECT count(*)::integer AS passed_checks FROM reporting_contract_results;

ROLLBACK;
