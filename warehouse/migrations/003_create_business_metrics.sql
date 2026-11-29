BEGIN;

CREATE FUNCTION reporting.seller_concentration(window_start date, window_end date)
RETURNS TABLE (
    seller_count bigint,
    sellers_to_80_pct bigint,
    top_20_pct_sellers bigint,
    top_20_pct_share_pct numeric,
    total_merchandise_brl numeric
)
LANGUAGE plpgsql STABLE
AS $function$
BEGIN
    IF window_start IS NULL OR window_end IS NULL OR window_start >= window_end THEN
        RAISE EXCEPTION 'Expected a nonempty purchase window with an exclusive end date'
            USING ERRCODE = '22023';
    END IF;

    RETURN QUERY
    WITH seller_totals AS (
        SELECT item.seller_id, SUM(item.price_brl) AS merchandise_brl
        FROM reporting.order_items AS item
        WHERE item.purchase_date >= window_start AND item.purchase_date < window_end
        GROUP BY item.seller_id
    ), totals AS (
        SELECT COUNT(*) AS seller_n, COALESCE(SUM(s.merchandise_brl), 0) AS total_brl
        FROM seller_totals AS s
    ), ranked AS (
        SELECT s.merchandise_brl,
               ROW_NUMBER() OVER seller_order AS seller_rank,
               SUM(s.merchandise_brl) OVER seller_order AS cumulative_brl
        FROM seller_totals AS s
        WINDOW seller_order AS (
            ORDER BY s.merchandise_brl DESC, s.seller_id COLLATE "C"
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        )
    )
    SELECT t.seller_n,
           (SELECT MIN(r.seller_rank) FROM ranked AS r
            WHERE t.total_brl > 0 AND r.cumulative_brl >= 0.80 * t.total_brl),
           CEIL(0.20 * t.seller_n)::bigint,
           100 * (SELECT SUM(r.merchandise_brl) FROM ranked AS r
                  WHERE r.seller_rank <= CEIL(0.20 * t.seller_n)) / NULLIF(t.total_brl, 0),
           t.total_brl
    FROM totals AS t;
END;
$function$;

COMMENT ON FUNCTION reporting.seller_concentration(date, date) IS
    'Recomputes seller contributions from item merchandise over a half-open purchase window.';

CREATE FUNCTION reporting.repeat_customer_rate(window_start date, snapshot_date date)
RETURNS TABLE (
    eligible_customers bigint,
    repeat_customers bigint,
    observed_repeat_purchase_rate_pct numeric
)
LANGUAGE sql STABLE
AS $function$
    SELECT COUNT(*),
           COUNT(*) FILTER (WHERE c.eligible_purchases >= 2),
           100.0 * COUNT(*) FILTER (WHERE c.eligible_purchases >= 2) / NULLIF(COUNT(*), 0)
    FROM reporting.customer_rfm(window_start, snapshot_date) AS c;
$function$;

COMMENT ON FUNCTION reporting.repeat_customer_rate(date, date) IS
    'Counts customers with multiple eligible delivered purchases in the selected observation window.';

COMMIT;
