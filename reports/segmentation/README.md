# Customer segmentation

The pipeline profiles customers from delivered Olist purchases using recency, frequency, and recorded merchandise. It fits a scikit-learn K-means model on the reference window, then applies the same model to the latest window. The two periods support a retrospective check of segment movement. [Results](findings.md) · [K-means documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)

## Population and windows

| Cohort | Inclusive start | Exclusive end |
| --- | --- | --- |
| Reference | 2017-04-01 | 2018-04-01 |
| Latest | 2017-09-01 | 2018-09-01 |

The input query uses `analytics.fct_order_performance` in one read-only, repeatable-read transaction. A customer needs a known durable ID and at least one delivered purchase in the window. Recency is the number of days from the most recent eligible purchase to the exclusive window end. Frequency is the count of eligible purchases. Merchandise is the sum of observed item value across eligible purchases. Customers with incomplete merchandise coverage are counted separately. [dbt model guide](../../dbt/README.md#models)

As a source check, the complete-window extraction from 2017-01-01 through 2018-09-01 exclusive matched the published RFM mart for all 93,104 customer rows on identity, recency, purchase count, and complete merchandise value.

## Model selection and validation

1. Apply `log1p` to the three fields. Standardize the transformed recency and merchandise values with the reference cohort. Keep the transformed purchase count at its original scale because repeat purchases are uncommon.
2. Fit candidates with two through five clusters, using reference customers only. Use a deterministic sample of up to 1,200 customers for the silhouette comparison. Choose the highest score among candidates whose smallest reference segment contains at least 5% of customers. When that comparison set is empty, use the highest-scoring valid candidate and record the size result. [Silhouette score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
3. Refit with a second random seed and compare both assignments on the reference cohort. Apply the reference scaler and selected centroids to the latest cohort. Segment IDs follow ascending reference-center recency.
4. Among customers scored in both windows, compare exact label agreement, expected agreement from segment shares, and the adjusted Rand index. The transition CSV records the count and row share for each pair of segments. An adjusted Rand index near zero indicates chance-level alignment. [Adjusted Rand index](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html)

The two cohorts overlap in time. The same purchase can contribute to both windows. Delivery status and item coverage come from the completed historical extract, so purchase-date cutoffs support retrospective comparisons. A prediction study would require features and outcomes based on what was known at each decision time. Recorded merchandise measures observed item value and follows the warehouse metric contract. [Metric contracts](../../warehouse/metric_contracts.csv)

## Reproduce the reports

From the repository root, create a Python 3.13 environment and point the CLI to your external read-only warehouse connection file. The CLI accepts the JSON used by the assistant. [Warehouse connection setup](../../assistant/README.md#postgresql)

```powershell
py -3.13 -m venv '.\analysis\.venv'
$segmentPython = '.\analysis\.venv\Scripts\python.exe'
& $segmentPython -m pip install -r analysis/requirements-segmentation.txt
$env:OLIST_ASSISTANT_CONNECTION_FILE = '<absolute path to your warehouse connection JSON>'
& $segmentPython analysis/customer_segmentation.py
& $segmentPython -m unittest discover -s analysis -p test_customer_segmentation.py -v
```

Use `--connection-file` to select a different external configuration or `--output-dir` to reproduce the aggregate outputs in a separate folder. The customer-level CSV is saved locally in `data/processed/segmentation/customer_segments.csv`. The published reports contain aggregate results.

| Report | Contents |
| --- | --- |
| [Findings](findings.md) | Latest segment profiles, movement between windows, and management interpretation. |
| [Profiles](profiles.csv) | Segment summaries for both cohorts. |
| [Model selection](model_selection.csv) | Candidate scores, repeat-seed agreement, and segment sizes. |
| [Transitions](transitions.csv) | Assignment transitions for scored customers shared by the two windows. |
| [Validation summary](validation.json) | Cohort counts, exclusions, and assignment agreement. |
