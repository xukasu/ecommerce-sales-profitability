with item_totals as (
    select order_id, count(*) as eligible_item_count,
           sum(price_brl) as merchandise_brl, sum(freight_brl) as freight_brl
    from {{ ref('fct_order_items') }}
    group by order_id
),
orders as (
    select order_id, eligible_item_count, merchandise_brl, freight_brl, item_coverage_complete
    from {{ ref('fct_order_performance') }}
)
select coalesce(orders.order_id, item_totals.order_id) as order_id,
       orders.eligible_item_count as order_eligible_items,
       coalesce(item_totals.eligible_item_count, 0) as observed_eligible_items,
       orders.merchandise_brl as order_merchandise_brl,
       item_totals.merchandise_brl as observed_merchandise_brl,
       orders.freight_brl as order_freight_brl,
       item_totals.freight_brl as observed_freight_brl,
       orders.item_coverage_complete
from orders
full outer join item_totals using (order_id)
where orders.order_id is null
   or orders.eligible_item_count is distinct from coalesce(item_totals.eligible_item_count, 0)
   or orders.merchandise_brl is distinct from item_totals.merchandise_brl
   or orders.freight_brl is distinct from item_totals.freight_brl
   or (orders.item_coverage_complete and item_totals.order_id is null)
