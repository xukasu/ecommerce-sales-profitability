{{ config(enabled=var('verify_focused_olist_baseline', true)) }}

with scope as (
    select date '2017-01-01' as start_date, date '2018-09-01' as end_date
),
focused_items as (
    select item.price_brl
    from {{ ref('fct_order_items') }} as item
    cross join scope
    where item.purchase_date >= scope.start_date
      and item.purchase_date < scope.end_date
),
focused_deliveries as (
    select orders.late_delivery, orders.delivery_days,
           orders.order_average_review_score
    from {{ ref('fct_order_performance') }} as orders
    cross join scope
    where orders.purchase_date >= scope.start_date
      and orders.purchase_date < scope.end_date
      and orders.order_status = 'delivered'
),
items as (
    select count(*) as eligible_items, coalesce(sum(price_brl), 0) as merchandise_brl
    from focused_items
),
fulfillment as (
    select count(*) as delivered_orders,
           count(late_delivery) as punctuality_eligible_orders,
           count(*) filter (where late_delivery) as late_orders,
           count(*) filter (
               where delivery_days is not null and order_average_review_score is not null
           ) as paired_orders,
           corr(delivery_days, order_average_review_score::double precision) as pearson_r
    from focused_deliveries
),
ranked_sellers as (
    select seller_rank, cumulative_merchandise_brl,
           sum(merchandise_brl) over () as total_brl
    from {{ ref('mart_seller_concentration') }}
),
sellers as (
    select count(*) as seller_count,
           min(seller_rank) filter (
               where total_brl > 0 and cumulative_merchandise_brl >= 0.80 * total_brl
           ) as sellers_to_80_pct
    from ranked_sellers
),
customers as (
    select count(*) as eligible_customers,
           count(*) filter (where eligible_purchases >= 2) as repeat_customers
    from {{ ref('mart_customer_rfm') }}
),
checks as (
    select expected_results.*
    from items
    cross join fulfillment
    cross join sellers
    cross join customers
    cross join lateral (
        values
            ('eligible_items', items.eligible_items::numeric, 112279, 0),
            ('recorded_merchandise_brl', items.merchandise_brl, 13541712.78, 0),
            ('delivered_orders', fulfillment.delivered_orders, 96211, 0),
            ('punctuality_eligible_orders', fulfillment.punctuality_eligible_orders, 96203, 0),
            ('late_orders', fulfillment.late_orders, 6531, 0),
            ('complete_duration_review_pairs', fulfillment.paired_orders, 95560, 0),
            ('duration_review_pearson', fulfillment.pearson_r::numeric, -0.33460603706029124, 0.000001),
            ('observed_sellers', sellers.seller_count, 3068, 0),
            ('sellers_reaching_80_percent', sellers.sellers_to_80_pct, 541, 0),
            ('eligible_customers', customers.eligible_customers, 93104, 0),
            ('repeat_customers', customers.repeat_customers, 2789, 0)
    ) as expected_results(metric, actual, expected, tolerance)
)
select metric, actual, expected, tolerance
from checks
where actual is null or abs(actual - expected) > tolerance
