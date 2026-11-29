select items.order_id, items.order_item_id
from {{ ref('fct_order_items') }} as items
left join {{ ref('fct_order_performance') }} as orders using (order_id)
where orders.order_id is null
   or row(items.purchase_date, items.customer_unique_id, items.customer_state, items.order_status)
      is distinct from row(orders.purchase_date, orders.customer_unique_id, orders.customer_state, orders.order_status)
