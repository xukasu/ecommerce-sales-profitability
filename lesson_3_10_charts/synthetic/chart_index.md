# Lesson 3.10 visualization report

Synthetic teaching fixtures

The three-month calendar fixture is separate from the undated item fixture.

- [Monthly merchandise](01_monthly_merchandise.png). Month grain. Recorded merchandise (BRL) and month-over-month growth (%). Gaps indicate unavailable observations or comparisons.
- [Category merchandise](02_category_merchandise.png). Category grain. Recorded merchandise (BRL) for every category, including the unknown group when present.
- [Item price histogram](03_item_price_histogram.png). Item grain. Recorded price (BRL) versus count. Bin edges and exact counts appear in the CSV.
- [Delivery by punctuality](04_delivery_by_punctuality.png). Delivered order grain. Duration in days. Group labels include the number of usable durations and delivered orders.
- [Duration review](05_duration_review.png). Order grain. Duration in days and order-average review. 5 complete pairs. Dense displays aggregate marks into bins without dropping pairs.
- [Order correlation](06_order_correlation.png). Order grain. Pearson coefficient from −1 to +1, with complete-pair counts. Gray cells are unavailable.
- [Seller pareto](07_seller_pareto.png). Seller grain. Cumulative percent of recorded merchandise, after sorting sellers by value. Amounts are not measured profit.
- [Rfm features](08_rfm_features.png). Customer grain. Complete monetary feature in BRL, log1p feature, and discrete observed purchase counts. A one-purchase history does not establish churn.

## Delivery coverage

| Group | Usable durations | Delivered orders |
|---|---:|---:|
| On time | 2 | 2 |
| Late | 3 | 3 |
| Unknown | 0 | 1 |

The correlation describes an association in complete pairs. Delivery outcomes and causes require additional evidence.
