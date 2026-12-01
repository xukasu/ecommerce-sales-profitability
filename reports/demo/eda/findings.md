# Olist exploratory analysis

Purchase window: **2017-01-01 to 2018-09-01**, end excluded. Customer snapshot: **2018-09-01**, excluded.

The analysis covers **112,279 eligible items** and **R$13,541,712.78 in recorded merchandise**. There are 20 observed commercial months and 0 verified comparable months. Source coverage has not been independently confirmed.

## Commercial change

Recorded merchandise changed by **R$346,051.94** from 2017-10 to 2017-11. The item-count component was R$417,227.65; the average-item-value component was −R$71,175.71. The calculation changes item count first and allocates the interaction to average item value. A change in average item value can reflect product mix.

Largest recorded category increases in the comparison:

- bed_bath_table: R$43,214.54
- health_beauty: R$37,204.68
- furniture_decor: R$32,996.46

**541 of 3,068 sellers** reached 80% of recorded merchandise. The top 20% of sellers contributed 82.63%. This measures observed contribution; it does not measure profitability or seller risk on its own.

## Fulfillment and customer reviews

| Purchase month | Recorded merchandise | Late / eligible deliveries | Late rate | P90 duration |
| --- | ---: | ---: | ---: | ---: |
| 2017-10 | R$664,219.43 | 187 / 4,478 | 4.18% | 20.09 days |
| 2017-11 | R$1,010,271.37 | 904 / 7,288 | 12.40% | 27.21 days |
| 2018-03 | R$983,213.44 | 1,328 / 7,003 | 18.96% | 32.19 days |

The all-state observed late-rate change was **+8.23 percentage points**, calculated from the unrounded rates.
The reference month had a higher late rate at lower recorded merchandise than the comparison month. Investigate fulfillment by state, seller group, and handoff before assigning a cause.

Across the full window, 6,531 of 96,203 eligible deliveries were late (6.79%). Of 96,211 delivered orders, 96,203 had usable durations and 95,568 had usable reviews. The intersection contains **95,560 orders**; Pearson r is -0.3346 and Spearman rho is -0.2347. These are descriptive associations among orders with both measurements.

## Customer-state sensitivity

The primary comparison retains **16 known states** with at least 30 eligible deliveries in each month. This covers 96.34% of baseline and 97.17% of comparison eligibility, including unknown states in the coverage denominators.

In those states the observed change was **+8.03 pp**. Holding state shares at baseline weights gives **+8.39 pp**; the state-mix component is **-0.37 pp**. The standardized comparison late rate is 12.50%. The decomposition applies to the same supported states in both periods. Displayed components are rounded independently. The comparison adjusts for customer state; seller mix, changes within states, estimated-date policy, and other factors remain unadjusted.

Largest positive contributions to the within-state change at baseline weights: RJ (+2.90 pp), SP (+1.49 pp).

| Minimum eligible orders per state per month | States retained | Baseline coverage | Comparison coverage | Change at baseline state mix |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 23 | 99.69% | 99.71% | 8.68 pp |
| 30 | 16 | 96.34% | 97.17% | 8.39 pp |
| 100 | 9 | 87.07% | 88.61% | 8.02 pp |

Read the estimated change alongside the retained coverage at each threshold.

## Customer behavior

**2,789 of 93,104 eligible customers** made at least two observed purchases (3.00%). The denominator is customers with a known identity and an eligible delivered purchase before the snapshot. Longer follow-up is needed to estimate churn or lifetime value.

## Decision and follow-up

Compare handoff timing and estimated-date practices within the supported states. If the late rate increased, check whether the change is concentrated in particular seller groups or kinds of orders. Use recorded merchandise and freight as observed measures; a profitability assessment requires external cost and fee inputs.

## Supporting files

- [metric_catalog.csv](metric_catalog.csv)
- [commercial_monthly.csv](commercial_monthly.csv)
- [category_summary.csv](category_summary.csv)
- [category_change.csv](category_change.csv)
- [fulfillment_monthly.csv](fulfillment_monthly.csv)
- [fulfillment_by_state.csv](fulfillment_by_state.csv)
- [state_mix.csv](state_mix.csv)
- [state_mix_sensitivity.csv](state_mix_sensitivity.csv)
- [customer_frequency.csv](customer_frequency.csv)
- [summary.json](summary.json)
