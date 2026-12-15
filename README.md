# FinSQL
App link- https://finsql.streamlit.app/

FinSQL is a local MVP for turning natural-language questions about financial transactions into reviewable SQLite `SELECT` queries, running those queries through a restricted read-only path, and presenting the returned rows in a small Streamlit analytics dashboard.

**All included transaction records are synthetic.** The database is generated locally with a fixed random seed and is not real account data.

## Run it

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Set OPENAI_API_KEY in .env
streamlit run app.py
```

The app creates `data/transactions.db` on first launch with 800 reproducible synthetic transactions. Without an OpenAI key, the app still opens and its SQL Inspector and reference benchmark work; natural-language generation and the LLM benchmark show a clear setup message. OpenAI is the default provider and uses the Responses API with `gpt-5.4-mini`. To use the retained Gemini adapter instead, set `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, and optionally `GEMINI_MODEL`.

## Architecture

- `app.py`: Streamlit dashboard, state, result table, Plotly chart and status/error displays.
- `finsql/database.py`: reproducible synthetic data, schema discovery, read-only SQLite execution with a progress timeout, allowed-table authorizer and row cap.
- `finsql/llm.py`: provider interface plus OpenAI and Gemini REST adapters. Add another provider by implementing `SQLProvider`.
- `finsql/sql_safety.py`: SQLGlot parsing and single-SELECT/table allow-list validation.
- `finsql/benchmark.py`: ten expected queries, result assertions, reference checks and optional real provider evaluation.
- `tests/`: SQL safety and benchmark assertion checks.

## Safety and benchmark interpretation

Every generated or inspected query is parsed before display/execution. Only one `SELECT` over `transactions` is accepted. Queries run in SQLite read-only mode, receive a SQLite progress-handler time limit, and cannot read other tables through the SQLite authorizer. Results above 1,000 rows are rejected. The selected provider's API key is read from the environment or `.env` and sent only to that provider for generation requests.

**Reference checks are not LLM accuracy.** They execute the predefined expected SQL and report whether the database, SQL validator and expected result assertions work. The LLM benchmark sends all ten natural-language cases to the selected provider and reports SQL validity, SQL execution success, assertion-based execution accuracy and measured latency separately. A row can execute successfully while still failing its result assertion. Scores appear only after a run.

## Known limitations

- The synthetic dataset is small, fixed and not representative of every financial use case.
- Assertions check broad expected properties, not full equivalence of arbitrary query results. Execution accuracy is therefore a benchmark-specific assertion pass rate.
- The app does not connect to bank accounts, persist user questions, or provide financial advice.
- OpenAI or Gemini model availability, API quotas and network access depend on the configured account. API output is untrusted and always passes through local validation.
- SQLite progress handling limits VM work but is not a hard wall-clock guarantee for every blocking operation; result rows are capped at 1,000.
