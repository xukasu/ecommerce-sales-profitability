with reporting_window as (
    select date '2017-01-01' as window_start_date, date '2018-09-01' as window_end_date
), customer_purchases as (
    select
        orders.customer_unique_id,
        count(*) as eligible_purchases,
        max(orders.purchase_date) as last_purchase_date,
        sum(orders.merchandise_brl) as observed_merchandise_brl,
        case
            when bool_and(orders.item_coverage_complete) then sum(orders.merchandise_brl)
        end as complete_merchandise_brl
    from {{ ref('fct_order_performance') }} as orders
    cross join reporting_window as period
    where orders.order_status = 'delivered'
        and orders.customer_unique_id is not null
        and orders.purchase_date >= period.window_start_date
        and orders.purchase_date < period.window_end_date
    group by orders.customer_unique_id
)
select
    purchases.customer_unique_id,
    purchases.eligible_purchases,
    purchases.last_purchase_date,
    period.window_end_date - purchases.last_purchase_date as recency_days,
    purchases.observed_merchandise_brl,
    purchases.complete_merchandise_brl,
    period.window_start_date,
    period.window_end_date
from customer_purchases as purchases
cross join reporting_window as period
