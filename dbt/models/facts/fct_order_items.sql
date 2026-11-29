select
    order_id,
    order_item_id,
    product_id,
    seller_id,
    purchase_date,
    customer_unique_id,
    customer_state,
    order_status,
    reporting_category,
    price_brl,
    freight_brl
from {{ source('reporting', 'order_items') }}
