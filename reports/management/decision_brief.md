# Olist marketplace management decision brief

**January 2017–August 2018 purchase window**

Approve a targeted fulfillment diagnostic in Rio de Janeiro and São Paulo before setting peak-period capacity plans. November 2017 combined the highest recorded merchandise in the reporting window with a sharp deterioration in delivery performance. March 2018 recorded less merchandise than November while its late rate and delivery time were higher. Include order volumes, handoff times, and delivery promises in the diagnostic. [Monthly commercial results](../eda/commercial_monthly.csv) · [Monthly fulfillment](../eda/fulfillment_monthly.csv)

## Marketplace performance

The window contains **R$13,541,712.78** in recorded merchandise across **112,279 eligible items**. Of **96,203 deliveries** with a usable punctuality comparison, **6,531 were late (6.79%)**. Across delivered orders with usable durations, the 90th-percentile delivery time was **23.06 days**. [Warehouse reconciliation](../warehouse/focused_reconciliation.csv) · [Delivery duration and punctuality definitions](../../warehouse/migrations/002_create_reporting_views.sql)

| Purchase month | Recorded merchandise | Eligible items | Late / eligible deliveries | Late rate | 90th-percentile delivery time |
| --- | ---: | ---: | ---: | ---: | ---: |
| October 2017 | R$664,219.43 | 5,322 | 187 / 4,478 | 4.18% | 20.09 days |
| November 2017 | R$1,010,271.37 | 8,665 | 904 / 7,288 | 12.40% | 27.21 days |
| March 2018 | R$983,213.44 | 8,217 | 1,328 / 7,003 | 18.96% | 32.19 days |

October to November added **R$346,051.94** in recorded merchandise. Holding October’s average item value fixed, the higher item count contributed **R$417,227.65**. Applying November’s lower average item value to November’s volume offset **R$71,175.71**. Product mix can affect that average. The observed late rate rose **8.23 percentage points** using unrounded rates. Across 16 states with at least 30 eligible deliveries in each month, it rose **8.39 percentage points** when October’s state shares were held fixed. This comparison covered 96.34% of October and 97.17% of November eligible deliveries. [Commercial volume and value breakdown](../eda/findings.md#commercial-change) · [State-mix sensitivity](../eda/state_mix_sensitivity.csv)

## Decisions and follow-up

| Proposed decision | Proposed owner | Evidence for the next decision |
| --- | --- | --- |
| Start the fulfillment diagnostic with Rio de Janeiro and São Paulo, the two largest contributors at October’s state weights. | Fulfillment Operations | Compare purchase-to-handoff and handoff-to-delivery times and original delivery promises by destination, seller group, and purchase week. Pair the late rate with actual delivery duration and eligibility counts. Use single-seller orders or matched parcel records for seller-level comparisons. [State contributions](../eda/state_mix.csv) |
| Review peak capacity with high-contribution sellers and identify alternatives where capacity is concentrated. | Commercial and Seller Operations | Ranked by merchandise, the first 541 of 3,068 sellers reached 80%. The top 614 contributed 82.63%. Check exposure by seller and category alongside volume, delivery eligibility, and available alternatives before changing seller terms or inventory commitments. [Seller concentration results](../eda/summary.json) · [Ranked seller contributions](../visualizations/olist/seller_pareto_data.csv) |
| Measure repeat purchases over equal follow-up periods before approving customer campaign spend. | CRM and Analytics | In the fixed window, 2,789 of 93,104 identified customers with an eligible delivered purchase purchased at least twice (**3.00%**). Compare 90-day second-purchase rates from the first observed eligible purchase using customers with a full 90 days of follow-up, and document available history before cohort entry. [Customer purchase frequency](../eda/customer_frequency.csv) |
| Assemble and reconcile cost and refund inputs for contribution-margin scenarios. | Finance and Data Engineering | Agree on the margin definition, then reconcile fees, refunds, product costs or seller payouts as appropriate, and actual fulfillment expense to the appropriate transaction grain. Recorded merchandise and freight charges provide the observed commercial inputs. [Warehouse metric contracts](../../warehouse/metric_contracts.csv) |

At the next review, use the interval breakdown to decide whether to pilot a change to seller handoff, carrier capacity, or delivery estimates. Review current operating data before changing live commitments. The historical extract contains 20 observed months in this window, and independent calendar coverage is unconfirmed. The state adjustment accounts for destination-state mix. Changes in seller mix, routes, and delivery-promise policy remain open questions. [Coverage and sensitivity notes](../eda/findings.md#customer-state-sensitivity)
