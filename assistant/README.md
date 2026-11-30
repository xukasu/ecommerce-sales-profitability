# Olist analytics assistant

Ask business questions about the historical Olist marketplace snapshot. The assistant uses LangChain and OpenAI to answer from the metric contracts and the management decision brief. For recorded merchandise and the late delivery rate, it can also look up exact results for one purchase month in PostgreSQL. [Metric contracts](../warehouse/metric_contracts.csv) · [Management decision brief](../reports/management/decision_brief.md)

## What it answers

| Question | Evidence |
| --- | --- |
| How is the late delivery rate defined? | The metric contract describes the eligible delivery population, the numerator, and how the rate is calculated. |
| Where does management recommend starting the fulfillment diagnostic? | The decision brief recommends starting with Rio de Janeiro and São Paulo and explains the follow-up. |
| What were recorded merchandise and the late delivery rate for November 2017? | The dbt monthly commercial and fulfillment views return the amounts and eligibility counts for that purchase month. |
| What was actual net profit in November 2017? | The project identifies the missing financial inputs, including costs, marketplace fees, refunds, and operating expenses. Actual net profit is unavailable from the snapshot. |

Document answers cite metric IDs or brief sections. Live figures cite the queried dbt views. The live lookup covers a single purchase month, such as November 2017 or `2017-11`, for the full eligible population of each metric. The historical snapshot contains observed purchase months, and independent calendar coverage remains unconfirmed. [dbt model guide](../dbt/README.md) · [Snapshot coverage and findings](../reports/eda/findings.md)

## Set up

From the repository root, create a dedicated Python 3.13 environment and install the assistant's dependencies.

```powershell
py -3.13 -m venv assistant/.venv
$assistantPython = '.\assistant\.venv\Scripts\python.exe'
& $assistantPython -m pip install -r assistant/requirements.txt
```

On Linux or macOS, use `python3.13 -m venv assistant/.venv` and run the `-m` commands in this guide with `assistant/.venv/bin/python`.

### PostgreSQL

Load and reconcile the Olist snapshot and run the Airflow workflow or the documented dbt build before connecting the assistant. Use the published views in the `analytics` schema. [Warehouse setup](../warehouse/README.md) · [Airflow workflow](../orchestration/README.md) · [dbt build](../dbt/README.md)

After setting up the existing `olist_bi_reader` role, provision a dedicated login as a PostgreSQL administrator. The example assumes the database is named `olist_analytics`. Use your PostgreSQL administrator's normal process to set the login password.

```sql
CREATE ROLE olist_assistant LOGIN;
GRANT olist_bi_reader TO olist_assistant WITH INHERIT TRUE;
ALTER ROLE olist_assistant IN DATABASE olist_analytics SET default_transaction_read_only = on;
```

Save a connection JSON outside the repository. Set the endpoint to the PostgreSQL instance that serves the dbt views and use the absolute path to the private PostgreSQL password file for `passfile`. Store the password in that file. On Windows, use forward slashes in the JSON path or escape each backslash.

```json
{
  "host": "127.0.0.1",
  "port": 5432,
  "dbname": "olist_analytics",
  "user": "olist_assistant",
  "passfile": "<absolute path to the private PostgreSQL password file>"
}
```

Set the file location in the terminal running the assistant.

```powershell
$env:OLIST_ASSISTANT_CONNECTION_FILE = '<absolute path to the connection JSON>'
```

The assistant uses parameterized queries against two dbt views in a read-only transaction. The database login requires read access to those views through the BI reader role. [PostgreSQL credential setup](../warehouse/README.md#load-and-reconcile)

### OpenAI

Supply `OPENAI_API_KEY` through your environment for document questions. On an interactive terminal, `--prompt-for-key` uses a hidden prompt. The first document question sends the metric contracts and management brief to the OpenAI embeddings API. Document answers use the question and retrieved excerpts. Warehouse-only queries run locally without an OpenAI key.

## Run

Start an interactive session or supply a question on the command line. Press Enter on an empty line to end the session, or repeat `--question` to ask several questions in one invocation.

```powershell
& $assistantPython -m assistant
& $assistantPython -m assistant --question 'What were recorded merchandise and the late delivery rate in November 2017?'
& $assistantPython -m assistant --prompt-for-key --question 'How is the late delivery rate defined?'
```

On Windows, the launcher accepts the path to your Python executable. With `-FromClipboard`, it prompts you to copy your API key and press Enter, then supplies the key to Python through its environment. Use `-Question` for one question or `-Evaluate` for the full live evaluation. With neither switch, it starts an interactive session. The commands below apply the script policy for the launched PowerShell process.

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\assistant\run.ps1 -Python $assistantPython -FromClipboard
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\assistant\run.ps1 -Python $assistantPython -Question 'What were recorded merchandise and the late delivery rate in November 2017?'
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\assistant\run.ps1 -Python $assistantPython -FromClipboard -Evaluate
```

For November 2017, the verified commercial result was **BRL 1,010,271.37**, from `analytics.mart_monthly_commercial`. The late delivery rate was **12.40%**, or **904 of 7,288** eligible deliveries, from `analytics.mart_monthly_fulfillment`. November refers to the month the orders were purchased. [Published November checkpoint](../reports/management/decision_brief.md#marketplace-performance)

## Evaluate

```powershell
& $assistantPython -m unittest discover -s assistant/tests -v
& $assistantPython -m assistant.evaluate --warehouse-only
& $assistantPython -m assistant.evaluate
```

- The offline suite exercises question routing, source handling, and response behavior using test inputs.
- The warehouse-only evaluation queries the configured PostgreSQL instance and checks the November 2017 figures, both fulfillment counts, and the view references. It requires the connection file and runs without an OpenAI key.
- The full evaluation adds billable OpenAI calls and requires an API key. It checks the metric definition and its citation, the management recommendation and its citation, and the explanation that actual net profit is unavailable. It also checks the same live warehouse results.

When evaluating a snapshot built by Airflow, record the warehouse batch and source fingerprint from `build_complete.json` alongside the results. [Airflow readiness receipt](../orchestration/README.md#run-and-inspect)

### Local verification

| Check | Result |
| --- | --- |
| Offline suite | 10 tests passed. |
| Live PostgreSQL evaluation | The November 2017 warehouse case passed. |
| Full live evaluation | All four cases passed in the project owner's local run. |

The current warehouse matches the saved Airflow readiness receipt for batch `2` and source fingerprint `olist-sha256:67e09a9737718ebc5ad94e24c751a65cbe10da95958e2ba9fb60d1dfb27872d3`.
