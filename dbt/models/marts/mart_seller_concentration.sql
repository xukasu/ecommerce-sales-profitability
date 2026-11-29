with reporting_window as (
    select date '2017-01-01' as window_start_date, date '2018-09-01' as window_end_date
), seller_totals as (
    select
        items.seller_id,
        sum(items.price_brl) as merchandise_brl
    from {{ ref('fct_order_items') }} as items
    cross join reporting_window as period
    where items.purchase_date >= period.window_start_date
        and items.purchase_date < period.window_end_date
    group by items.seller_id
), ranked_sellers as (
    select
        seller_id,
        merchandise_brl,
        row_number() over seller_order as seller_rank,
        sum(merchandise_brl) over seller_order as cumulative_merchandise_brl,
        sum(merchandise_brl) over () as total_merchandise_brl
    from seller_totals
    window seller_order as (
        order by merchandise_brl desc, seller_id collate "C"
        rows between unbounded preceding and current row
    )
)
select
    sellers.seller_id,
    sellers.merchandise_brl,
    sellers.seller_rank,
    sellers.cumulative_merchandise_brl,
    100.0 * sellers.cumulative_merchandise_brl / nullif(sellers.total_merchandise_brl, 0)
        as cumulative_merchandise_share_pct,
    period.window_start_date,
    period.window_end_date
from ranked_sellers as sellers
cross join reporting_window as period
