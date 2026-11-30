# Marketplace contribution-margin scenarios

The model covers 20 observed purchase months from 2017-01 through 2018-08. The source records BRL 13,541,712.78 in merchandise, BRL 2,244,490.79 in freight charges, 99,092 source orders, and 96,211 delivered orders. Calendar coverage remains unconfirmed.

All modeled amounts use illustrative inputs. The contribution margin divides modeled contribution by modeled marketplace commission revenue.

| Scenario | Commission revenue | Direct variable costs | Contribution | Contribution margin | Negative months |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adverse | BRL 1,245,837.60 | BRL 1,287,987.72 | BRL -42,150.12 | -3.38% | 17 |
| Baseline | BRL 1,560,005.32 | BRL 907,976.10 | BRL 652,029.22 | 41.80% | 0 |
| Favorable | BRL 1,990,631.77 | BRL 601,018.46 | BRL 1,389,613.31 | 69.81% | 0 |

## Sensitivity around the baseline

Each row changes one assumption to the lowest and highest configured values. The other assumptions stay at baseline. The deltas show the change in modeled contribution in BRL.

| Assumption | Delta at low input | Delta at high input | Largest absolute change |
| --- | ---: | ---: | ---: |
| Commission rate | -260,000.89 | +390,001.32 | 390,001.32 |
| Subsidy per delivered order | +192,422.00 | -192,422.00 | 192,422.00 |
| Payment processing rate | +94,717.24 | -157,862.02 | 157,862.02 |
| Merchandise refund rate | +32,500.10 | -65,000.24 | 65,000.24 |
| Support cost per source order | +19,818.40 | -29,727.60 | 29,727.60 |

**Commission rate** has the largest modeled effect over the tested range. The sensitivity rows use the same baseline. The scenario totals reflect the combined inputs.

The scope includes modeled commission revenue, processing expense, fulfillment subsidies, and support costs. The merchandise refund assumption reduces commission revenue. Fixed expenses and taxes fall outside the model scope.

[Assumptions and formulas](README.md) · [Scenario totals](summary.csv) · [Monthly results](monthly.csv) · [Sensitivity detail](sensitivity.csv)
