select
    order_id,
    purchase_date,
    customer_unique_id,
    customer_state,
    order_status,
    eligible_item_count,
    merchandise_brl,
    freight_brl,
    payment_event_count,
    payment_brl,
    order_average_review_score,
    review_identity_issue,
    delivery_days,
    late_delivery,
    item_coverage_complete
from {{ source('reporting', 'order_performance') }}
