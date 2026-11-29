-- Compare a loaded warehouse against the published focused Olist baseline.
WITH scope AS (
    SELECT DATE '2017-01-01' AS start_date, DATE '2018-09-01' AS end_date
), items AS (
    SELECT COUNT(*) AS eligible_items, COALESCE(SUM(item.price_brl), 0) AS merchandise_brl
    FROM reporting.order_items AS item
    CROSS JOIN scope AS s
    WHERE item.purchase_date >= s.start_date AND item.purchase_date < s.end_date
), fulfillment AS (
    SELECT COUNT(*) AS delivered_orders,
           COUNT(o.late_delivery) AS punctuality_eligible_orders,
           COUNT(*) FILTER (WHERE o.late_delivery) AS late_orders,
           COUNT(*) FILTER (WHERE o.delivery_days IS NOT NULL AND o.order_average_review_score IS NOT NULL) AS paired_orders,
           CORR(o.delivery_days, o.order_average_review_score::double precision) AS pearson_r
    FROM reporting.order_performance AS o
    CROSS JOIN scope AS s
    WHERE o.purchase_date >= s.start_date AND o.purchase_date < s.end_date
      AND o.order_status = 'delivered'
), sellers AS (
    SELECT c.*
    FROM scope AS s
    CROSS JOIN LATERAL reporting.seller_concentration(s.start_date, s.end_date) AS c
), customers AS (
    SELECT r.*
    FROM scope AS s
    CROSS JOIN LATERAL reporting.repeat_customer_rate(s.start_date, s.end_date) AS r
)
SELECT check_result.metric, check_result.actual, check_result.expected,
       COALESCE(ABS(check_result.actual - check_result.expected) <= check_result.tolerance, false) AS matches
FROM items AS i
CROSS JOIN fulfillment AS f
CROSS JOIN sellers AS s
CROSS JOIN customers AS c
CROSS JOIN LATERAL (
    VALUES
        (1, 'eligible_items', i.eligible_items::numeric, 112279, 0),
        (2, 'recorded_merchandise_brl', i.merchandise_brl, 13541712.78, 0),
        (3, 'delivered_orders', f.delivered_orders, 96211, 0),
        (4, 'punctuality_eligible_orders', f.punctuality_eligible_orders, 96203, 0),
        (5, 'late_orders', f.late_orders, 6531, 0),
        (6, 'complete_duration_review_pairs', f.paired_orders, 95560, 0),
        (7, 'duration_review_pearson', f.pearson_r::numeric, -0.33460603706029124, 0.000001),
        (8, 'observed_sellers', s.seller_count, 3068, 0),
        (9, 'sellers_reaching_80_percent', s.sellers_to_80_pct, 541, 0),
        (10, 'eligible_customers', c.eligible_customers, 93104, 0),
        (11, 'repeat_customers', c.repeat_customers, 2789, 0)
) AS check_result(position, metric, actual, expected, tolerance)
ORDER BY check_result.position;
