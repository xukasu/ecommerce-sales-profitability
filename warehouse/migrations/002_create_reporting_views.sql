BEGIN;

CREATE SCHEMA reporting;

CREATE VIEW reporting.calendar AS
SELECT
    calendar_date,
    date_trunc('month', calendar_date::timestamp)::date AS month_start,
    extract(year FROM calendar_date)::integer AS calendar_year,
    extract(quarter FROM calendar_date)::integer AS calendar_quarter,
    extract(month FROM calendar_date)::integer AS calendar_month,
    extract(isodow FROM calendar_date)::integer AS iso_weekday
FROM warehouse.dim_date;

CREATE VIEW reporting.order_items AS
SELECT
    i.order_id,
    i.order_item_id,
    i.product_id,
    i.seller_id,
    o.purchase_date,
    o.customer_unique_id,
    o.customer_state,
    o.order_status,
    p.reporting_category,
    i.price_brl,
    i.freight_brl
FROM warehouse.fact_order_item AS i
JOIN warehouse.fact_order AS o ON o.order_id = i.order_id
JOIN warehouse.dim_product AS p ON p.product_id = i.product_id;

CREATE VIEW reporting.order_performance AS
WITH item_totals AS (
    SELECT
        order_id,
        count(*) AS eligible_item_count,
        sum(price_brl) AS merchandise_brl,
        sum(freight_brl) AS freight_brl
    FROM warehouse.fact_order_item
    GROUP BY order_id
), payment_totals AS (
    SELECT
        order_id,
        count(*) AS payment_event_count,
        sum(payment_value_brl) AS payment_brl
    FROM warehouse.fact_order_payment
    GROUP BY order_id
), order_outcomes AS (
    SELECT
        o.*,
        CASE
            WHEN o.order_status = 'delivered'
                AND o.delivered_ts >= o.purchase_ts
            THEN extract(epoch FROM (o.delivered_ts - o.purchase_ts))::double precision / 86400.0
        END AS delivery_days
    FROM warehouse.fact_order AS o
)
SELECT
    o.order_id,
    o.purchase_date,
    o.customer_unique_id,
    o.customer_state,
    o.order_status,
    coalesce(i.eligible_item_count, 0::bigint) AS eligible_item_count,
    i.merchandise_brl,
    i.freight_brl,
    coalesce(p.payment_event_count, 0::bigint) AS payment_event_count,
    p.payment_brl,
    r.review_score_sum::numeric / nullif(r.valid_review_count, 0) AS order_average_review_score,
    coalesce(r.review_identity_issue, false) AS review_identity_issue,
    o.delivery_days,
    CASE
        WHEN o.delivery_days IS NOT NULL AND o.estimated_delivery_date >= o.purchase_date
        THEN o.delivered_ts::date > o.estimated_delivery_date
    END AS late_delivery,
    o.item_coverage_suitable AND NOT o.unattributed_item_exclusions_exist
        AND i.eligible_item_count IS NOT NULL AS item_coverage_complete
FROM order_outcomes AS o
LEFT JOIN item_totals AS i ON i.order_id = o.order_id
LEFT JOIN payment_totals AS p ON p.order_id = o.order_id
LEFT JOIN warehouse.fact_order_review AS r ON r.order_id = o.order_id;

CREATE VIEW reporting.monthly_commercial AS
WITH order_months AS (
    SELECT
        date_trunc('month', purchase_date::timestamp)::date AS month_start,
        count(*) AS source_order_count
    FROM warehouse.fact_order
    WHERE purchase_date IS NOT NULL
    GROUP BY 1
), item_months AS (
    SELECT
        date_trunc('month', purchase_date::timestamp)::date AS month_start,
        count(*) AS eligible_items,
        count(DISTINCT order_id) AS represented_orders,
        sum(price_brl) AS merchandise_brl,
        sum(freight_brl) AS freight_brl
    FROM reporting.order_items
    WHERE purchase_date IS NOT NULL
    GROUP BY 1
)
SELECT
    o.month_start,
    coalesce(i.eligible_items, 0::bigint) AS eligible_items,
    coalesce(i.represented_orders, 0::bigint) AS represented_orders,
    o.source_order_count,
    i.merchandise_brl,
    i.freight_brl,
    i.merchandise_brl / nullif(i.eligible_items, 0) AS average_item_value_brl
FROM order_months AS o
LEFT JOIN item_months AS i ON i.month_start = o.month_start;

CREATE VIEW reporting.monthly_fulfillment AS
WITH outcomes AS (
    SELECT
        date_trunc('month', purchase_date::timestamp)::date AS month_start,
        order_status = 'delivered' AS is_delivered,
        late_delivery,
        delivery_days,
        order_average_review_score::double precision AS review_score,
        delivery_days IS NOT NULL AND order_average_review_score IS NOT NULL AS is_complete_pair
    FROM reporting.order_performance
    WHERE purchase_date IS NOT NULL
), monthly AS (
    SELECT
        month_start,
        count(*) FILTER (WHERE is_delivered) AS delivered_orders,
        count(late_delivery) AS punctuality_eligible_orders,
        count(*) FILTER (WHERE late_delivery) AS late_orders,
        count(delivery_days) AS usable_durations,
        percentile_cont(0.9) WITHIN GROUP (ORDER BY delivery_days) AS p90_delivery_days,
        count(review_score) FILTER (WHERE is_delivered) AS reviewed_orders,
        count(*) FILTER (WHERE is_complete_pair) AS paired_duration_review_orders,
        min(delivery_days) FILTER (WHERE is_complete_pair) AS paired_min_days,
        max(delivery_days) FILTER (WHERE is_complete_pair) AS paired_max_days,
        min(review_score) FILTER (WHERE is_complete_pair) AS paired_min_score,
        max(review_score) FILTER (WHERE is_complete_pair) AS paired_max_score,
        corr(delivery_days, review_score) FILTER (WHERE is_complete_pair) AS paired_pearson
    FROM outcomes
    GROUP BY month_start
)
SELECT
    month_start,
    delivered_orders,
    punctuality_eligible_orders,
    late_orders,
    100.0 * late_orders / nullif(punctuality_eligible_orders, 0) AS late_rate_pct,
    usable_durations,
    p90_delivery_days,
    reviewed_orders,
    100.0 * reviewed_orders / nullif(delivered_orders, 0) AS review_coverage_pct,
    paired_duration_review_orders,
    CASE
        WHEN paired_duration_review_orders >= 3
            AND paired_min_days <> paired_max_days
            AND paired_min_score <> paired_max_score
        THEN paired_pearson
    END AS duration_review_pearson
FROM monthly;

CREATE FUNCTION reporting.customer_rfm(window_start date, snapshot_date date)
RETURNS TABLE (
    customer_unique_id text,
    eligible_purchases bigint,
    last_purchase_date date,
    recency_days integer,
    observed_merchandise_brl numeric,
    complete_merchandise_brl numeric
)
LANGUAGE plpgsql
STABLE
AS $function$
BEGIN
    IF window_start IS NULL OR snapshot_date IS NULL OR window_start >= snapshot_date THEN
        RAISE EXCEPTION USING ERRCODE = '22023',
            MESSAGE = 'The customer window must start before the exclusive snapshot date';
    END IF;

    RETURN QUERY
    SELECT
        o.customer_unique_id,
        count(*),
        max(o.purchase_date),
        snapshot_date - max(o.purchase_date),
        sum(o.merchandise_brl),
        CASE WHEN bool_and(o.item_coverage_complete) THEN sum(o.merchandise_brl) END
    FROM reporting.order_performance AS o
    WHERE o.order_status = 'delivered'
        AND o.customer_unique_id IS NOT NULL
        AND o.purchase_date >= window_start
        AND o.purchase_date < snapshot_date
    GROUP BY o.customer_unique_id;
END;
$function$;

COMMENT ON VIEW reporting.order_items IS 'Eligible order items with purchase and reporting dimensions. Item values exclude payment facts.';
COMMENT ON VIEW reporting.order_performance IS 'One row per source order. Absent financial evidence stays null; elapsed and punctuality metrics use distinct eligibility rules.';
COMMENT ON VIEW reporting.monthly_commercial IS 'Observed purchase months. An order-only month retains source order counts and has no observed item value.';
COMMENT ON VIEW reporting.monthly_fulfillment IS 'Orders grouped by purchase month, with separate denominators for delivered orders, eligible punctuality, and matched review pairs.';
COMMENT ON FUNCTION reporting.customer_rfm(date, date) IS 'Customer frequency, recency, and observed merchandise from eligible delivered purchases in a half-open purchase window.';

COMMIT;
