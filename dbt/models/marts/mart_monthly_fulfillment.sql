with outcomes as (
    select
        date_trunc('month', purchase_date::timestamp)::date as month_start,
        order_status = 'delivered' as is_delivered,
        late_delivery,
        delivery_days,
        order_average_review_score::double precision as review_score,
        delivery_days is not null and order_average_review_score is not null as is_complete_pair
    from {{ ref('fct_order_performance') }}
    where purchase_date is not null
), monthly as (
    select
        month_start,
        count(*) filter (where is_delivered) as delivered_orders,
        count(late_delivery) as punctuality_eligible_orders,
        count(*) filter (where late_delivery) as late_orders,
        count(delivery_days) as usable_durations,
        percentile_cont(0.9) within group (order by delivery_days) as p90_delivery_days,
        count(review_score) filter (where is_delivered) as reviewed_orders,
        count(*) filter (where is_complete_pair) as paired_duration_review_orders,
        min(delivery_days) filter (where is_complete_pair) as paired_min_days,
        max(delivery_days) filter (where is_complete_pair) as paired_max_days,
        min(review_score) filter (where is_complete_pair) as paired_min_score,
        max(review_score) filter (where is_complete_pair) as paired_max_score,
        corr(delivery_days, review_score) filter (where is_complete_pair) as paired_pearson
    from outcomes
    group by month_start
)
select
    month_start,
    delivered_orders,
    punctuality_eligible_orders,
    late_orders,
    100.0 * late_orders / nullif(punctuality_eligible_orders, 0) as late_rate_pct,
    usable_durations,
    p90_delivery_days,
    reviewed_orders,
    100.0 * reviewed_orders / nullif(delivered_orders, 0) as review_coverage_pct,
    paired_duration_review_orders,
    case
        when paired_duration_review_orders >= 3
            and paired_min_days <> paired_max_days
            and paired_min_score <> paired_max_score
        then paired_pearson
    end as duration_review_pearson
from monthly
