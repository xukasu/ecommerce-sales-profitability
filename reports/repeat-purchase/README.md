# 90-day repeat-purchase evaluation

This pipeline evaluates whether first-order calendar information and the destination state help rank customers by their chance of making another recorded Olist purchase within 90 calendar days. It runs against the verified PostgreSQL analytics view and publishes aggregate reports. [Held-out findings](findings.md) · [dbt model guide](../../dbt/README.md#models)

## Cohort and outcome

Each customer’s index date is their earliest dated purchase in the available warehouse history before September 1, 2018. Purchases across all recorded statuses contribute to the index and outcome. A repeat is the next recorded purchase on a later calendar date, from day 1 through day 90 inclusive. Customers with multiple orders on their first date are excluded from modeling so the index order has a single source record.

| Cohort | Inclusive index start | Exclusive index end |
| --- | --- | --- |
| Train | 2017-04-01 | 2017-12-01 |
| Held-out test | 2018-03-01 | 2018-06-03 |

The data source ends on 2018-09-01 exclusive for this evaluation. The last eligible test index is 2018-06-02, which leaves 90 calendar days inside the source window. A customer enters one split at most. The training window closes early enough for its last possible 90-day outcome to mature before the first test index. The audit reports customers excluded for dates before training, during the gap, with insufficient follow-up, or with ambiguous first-day orders. [Validation summary](validation.json)

The earliest purchase is first observed in this extract. Earlier purchases and purchases outside the Olist data remain outside the outcome. Calendar coverage remains unconfirmed.

## Modeling and scoring

The baseline assigns the training repeat rate to each held-out customer. Logistic regression uses the first order’s weekday, a cyclical month encoding, and the destination state recorded for that order. Categorical values are learned from training data. The pipeline uses the same held-out customers to score both approaches after training. [Logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) · [Data leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

- Average precision measures ranking of the repeat class. A constant baseline has average precision equal to the held-out prevalence.
- Brier score measures the mean squared probability error. Smaller values indicate lower error.
- Top-decile precision and recall use a review capacity of 10% of the test cohort, rounded up to a whole customer. The scorer uses expected credit for tied scores at the cutoff. Lift divides precision by the test prevalence.
- The paired bootstrap resamples held-out customers with the model fit held fixed. Its 95% interval measures sampling variation in the average-precision difference within this test cohort. The comparison covers one held-out period. [Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) · [Brier score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)

## Reproduce the evaluation

Use the Python 3.13 environment from the customer segmentation stage and the same external warehouse connection JSON. Set the connection file variable before running the read-only query. [Segmentation environment](../segmentation/README.md#reproduce-the-reports) · [Warehouse credentials](../../assistant/README.md#postgresql)

```powershell
$mlPython = '.\analysis\.venv\Scripts\python.exe'
$env:OLIST_ASSISTANT_CONNECTION_FILE = '<absolute path to your warehouse connection JSON>'
& $mlPython analysis/repeat_purchase_prediction.py
& $mlPython -m unittest discover -s analysis -p test_repeat_purchase.py -v
```

The CLI accepts `--connection-file` for an explicit configuration path and `--output-dir` for a separate report destination. The checked-in reports contain cohort counts and aggregate metrics.

| Report | Contents |
| --- | --- |
| [Findings](findings.md) | Held-out metrics and interpretation. |
| [Cohorts](cohorts.csv) | Date boundaries, label dates, and observed outcome counts. |
| [Metrics](metrics.csv) | Baseline and logistic regression scores. Rates and probabilities use a 0–1 scale. |
| [Validation summary](validation.json) | Exclusion counts, evaluation readiness, and bootstrap results. |
