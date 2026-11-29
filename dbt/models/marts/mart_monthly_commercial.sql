with order_months as (
    select
        date_trunc('month', purchase_date::timestamp)::date as month_start,
        count(*) as source_order_count
    from {{ ref('fct_order_performance') }}
    where purchase_date is not null
    group by 1
), item_months as (
    select
        date_trunc('month', purchase_date::timestamp)::date as month_start,
        count(*) as eligible_items,
        count(distinct order_id) as represented_orders,
        sum(price_brl) as merchandise_brl,
        sum(freight_brl) as freight_brl
    from {{ ref('fct_order_items') }}
    where purchase_date is not null
    group by 1
)
select
    orders.month_start,
    coalesce(items.eligible_items, 0::bigint) as eligible_items,
    coalesce(items.represented_orders, 0::bigint) as represented_orders,
    orders.source_order_count,
    items.merchandise_brl,
    items.freight_brl,
    items.merchandise_brl / nullif(items.eligible_items, 0) as average_item_value_brl
from order_months as orders
left join item_months as items using (month_start)
