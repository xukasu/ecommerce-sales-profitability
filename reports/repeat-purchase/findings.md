# 90-day repeat-purchase evaluation

The evaluation predicts a later recorded purchase within 90 calendar days of a customer’s first observed purchase. The cohorts use purchase dates and durable customer IDs from the Olist warehouse.

| Cohort | Eligible first-purchase dates | Customers | Repeat customers | Repeat rate |
| --- | --- | ---: | ---: | ---: |
| Train | 2017-04-01 to 2017-11-30 | 32,659 | 463 | 1.42% |
| Test | 2018-03-01 to 2018-06-02 | 20,506 | 268 | 1.31% |

The source contains **96,090** observed customers before 2018-09-01 exclusive. The cohort rules excluded customers before the training start, during the gap between splits, with insufficient follow-up, or with multiple first-day orders. [Exclusion counts](validation.json)

Training outcomes mature before the first test purchase date. The feature set uses purchase weekday, purchase month, and the destination state recorded for the first order.

## Held-out comparison

| Model | Average precision | Brier score | Top-decile precision | Top-decile recall | Top-decile lift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training-rate baseline | 0.01307 | 0.012900 | 1.31% | 10.00% | 1.00× |
| Logistic regression | 0.01351 | 0.012904 | 1.47% | 11.22% | 1.12× |

The review budget was **2,051** customers. The evaluation assigns expected credit across tied scores at the cutoff.

Logistic regression changed average precision by **+0.044 percentage points** compared with the baseline.

The 95% paired bootstrap interval was **-0.077 to +0.247 percentage points** across 300 resamples. The interval includes zero, so the ranking comparison is inconclusive.

The outcome measures purchases visible in this extract. First observed purchases and the 90-day observation window are defined by the recorded data available for Olist.

[Method and reproduction](README.md) · [Cohorts](cohorts.csv) · [Evaluation metrics](metrics.csv) · [Validation summary](validation.json)
