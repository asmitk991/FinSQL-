"""FinSQL Streamlit application."""
from __future__ import annotations
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from finsql.benchmark import CASES, run_llm_benchmark, run_reference_benchmark
from finsql.database import get_schema, query_read_only, seed_database
from finsql.llm import LLMError, MissingAPIKeyError, get_provider, provider_key_name, provider_label
from finsql.sql_safety import validate_sql

ROOT = Path(__file__).parent
DB_PATH = ROOT / "data" / "transactions.db"
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="FinSQL | Financial Intelligence", page_icon="◈", layout="wide")
st.markdown("""
<style>
:root { --ink:#18251f; --muted:#69746e; --line:#e2e7e2; --paper:#f6f7f4; --card:#fff; --green:#25634b; --green-dark:#194c38; --green-pale:#eaf2ec; }
.stApp { background:var(--paper); color:var(--ink); }
.block-container { padding:1.25rem 2rem 3rem; max-width:1320px; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#fbfcfa; border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.2rem; }
h1,h2,h3 { color:var(--ink); letter-spacing:-.035em; }
h1 { font-size:2.25rem !important; font-weight:650 !important; }
h2 { font-size:1.55rem !important; font-weight:620 !important; }
h3 { font-size:1.15rem !important; font-weight:620 !important; }
p, .stCaption { color:var(--muted); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color:#59655e !important; opacity:1 !important; }
.brandbar { display:flex; align-items:center; gap:.7rem; padding:.2rem 0 1rem; border-bottom:1px solid var(--line); margin-bottom:1.35rem; }
.brandmark { display:grid; place-items:center; width:2.05rem; height:2.05rem; border-radius:8px; color:#fff; background:var(--green); font:700 1.05rem/1 sans-serif; letter-spacing:-.06em; }
.brandname { color:var(--ink); font-size:1.02rem; font-weight:700; letter-spacing:-.025em; }
.brandmeta { color:var(--muted); font-size:.84rem; border-left:1px solid var(--line); margin-left:.15rem; padding-left:.85rem; }
.status-pill { color:#56665c; background:#edf1ed; border:1px solid #e0e6e0; border-radius:99px; padding:.3rem .58rem; font-size:.67rem; font-weight:650; letter-spacing:.055em; margin-left:.5rem; }
.eyebrow { color:var(--green); font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin:0 0 .35rem; }
.intro-copy { color:var(--muted); margin-top:-.55rem; margin-bottom:1.25rem; max-width:780px; }
.data-note { border:1px solid #e4e8dd; border-radius:9px; background:#f1f3ec; padding:.75rem .9rem; color:#56614d; font-size:.86rem; margin:.2rem 0 1.2rem; }
.section-kicker { color:#778078; font-size:.72rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; margin-bottom:.35rem; }
[data-testid="stMetric"] { border:1px solid var(--line); border-radius:10px; background:var(--card); padding:.9rem 1rem; box-shadow:0 1px 2px #15281b08; }
[data-testid="stMetricLabel"] { color:var(--muted); font-size:.78rem; }
[data-testid="stMetricValue"] { color:var(--ink); font-size:1.5rem; font-weight:650; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--line) !important; border-radius:12px !important; background:var(--card); }
[data-testid="stForm"] { border:1px solid var(--line); border-radius:12px; background:var(--card); padding:1.1rem 1.2rem 1rem; }
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button, [data-testid="stBaseButton-primary"] { background:var(--green); color:#fff !important; -webkit-text-fill-color:#fff !important; opacity:1 !important; border:1px solid var(--green); border-radius:8px; font-weight:600; }
.stButton > button[kind="primary"] *, [data-testid="stFormSubmitButton"] button *, [data-testid="stBaseButton-primary"] * { color:#fff !important; -webkit-text-fill-color:#fff !important; opacity:1 !important; }
.stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button:hover, [data-testid="stBaseButton-primary"]:hover { background:var(--green-dark); border-color:var(--green-dark); }
[data-testid="stBaseButton-secondary"] { background:#fff !important; color:#203a2d !important; border:1px solid #aab9ad !important; opacity:1 !important; font-weight:600 !important; }
[data-testid="stBaseButton-secondary"] * { color:#203a2d !important; -webkit-text-fill-color:#203a2d !important; opacity:1 !important; }
[data-testid="stBaseButton-secondary"]:hover { background:#edf3ee !important; border-color:#648270 !important; }
[data-testid="stBaseButton-primary"]:disabled, [data-testid="stBaseButton-secondary"]:disabled { opacity:1 !important; }
[data-testid="stBaseButton-primary"]:disabled { background:#dce8df !important; border-color:#c6d7ca !important; color:#365541 !important; -webkit-text-fill-color:#365541 !important; }
[data-testid="stBaseButton-primary"]:disabled * { color:#365541 !important; -webkit-text-fill-color:#365541 !important; }
.stButton > button { border-radius:8px; }
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div { border-radius:8px !important; }
.stTabs [data-baseweb="tab-list"] { gap:1.5rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { color:#68736d; font-weight:550; padding:.7rem .15rem; }
.stTabs [aria-selected="true"] { color:var(--green) !important; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--green); }
[data-testid="stCode"] { border:1px solid var(--line); border-radius:9px; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:9px; overflow:hidden; }
div[data-testid="stAlert"] { border-radius:9px; }
.sidebar-label { color:#778078; font-size:.69rem; font-weight:700; letter-spacing:.11em; text-transform:uppercase; }
@media (max-width: 800px) { .block-container { padding:1rem 1rem 2rem; } .brandmeta { display:none; } h1 { font-size:1.8rem !important; } [data-testid="stHorizontalBlock"] { flex-direction:column !important; align-items:stretch !important; gap:.8rem !important; } [data-testid="column"] { width:100% !important; flex:1 1 100% !important; min-width:100% !important; } }
</style>
<div class="brandbar"><div class="brandmark">F</div><div class="brandname">FinSQL</div><div class="brandmeta">Transaction intelligence</div><div class="status-pill">LOCAL · SYNTHETIC DATA</div></div>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_database() -> str:
    return str(seed_database(DB_PATH, rows=800, seed=20250308))

try:
    db_path = initialize_database()
    overview = query_read_only(db_path, "SELECT COUNT(*) AS transactions, COUNT(DISTINCT merchant) AS merchants, COUNT(DISTINCT category) AS categories, MIN(transaction_date) AS first_date, MAX(transaction_date) AS last_date FROM transactions").iloc[0]
except Exception as exc:
    st.error(f"Could not initialize the local database: {exc}")
    st.stop()

def scroll_to_results(anchor_id: str) -> None:
    """Scroll the Streamlit document to a known, local results anchor."""
    if anchor_id not in {"finsql-query-results", "finsql-inspector-results"}:
        return
    st.html(
        f"""<div id="{anchor_id}" style="scroll-margin-top:1.5rem"></div>
        <script>
        (() => {{
          const moveToResults = () => {{
            const target = document.getElementById("{anchor_id}");
            if (target) target.scrollIntoView({{behavior: "smooth", block: "start"}});
          }};
          requestAnimationFrame(() => requestAnimationFrame(moveToResults));
          setTimeout(moveToResults, 250);
        }})();
        </script>""",
        unsafe_allow_javascript=True,
    )

with st.sidebar:
    st.markdown('<div class="sidebar-label">Workspace</div>', unsafe_allow_html=True)
    st.markdown("### Transaction data")
    st.caption(f"{int(overview['transactions']):,} generated records · local SQLite")
    st.caption(f"{overview['first_date']} — {overview['last_date']}")
    st.divider()
    with st.expander("View database schema"):
        st.code(get_schema(db_path), language="text")
    st.markdown('<div class="sidebar-label">Query guardrails</div>', unsafe_allow_html=True)
    st.caption("Single SELECT statements only. Reads are limited to the transactions table and run through a read-only connection.")

ask_tab, inspect_tab, bench_tab = st.tabs(["Ask FinSQL", "SQL Inspector", "Benchmark"])

with ask_tab:
    st.markdown('<div class="eyebrow">Explore your data</div>', unsafe_allow_html=True)
    st.title("Ask a question. Get a query you can inspect.")
    st.markdown('<div class="intro-copy">Turn a plain-language question into a safe SQL query, then review the returned rows and chart.</div>', unsafe_allow_html=True)
    st.markdown('<div class="data-note"><strong>Demo data</strong> &nbsp;These reproducible transactions are synthetic; no real account information is connected.</div>', unsafe_allow_html=True)
    st.caption(f"{int(overview['transactions']):,} transactions · {int(overview['merchants']):,} merchants · {int(overview['categories']):,} categories · 2024–2025")
    examples = [c.question for c in CASES[:6]] + ["Compare debit spending by month in 2025.", "What are my 10 largest transactions?"]
    st.markdown('<div class="section-kicker">New query</div>', unsafe_allow_html=True)
    selected = st.selectbox("Start from an example", ["Write my own…"] + examples, label_visibility="visible")
    if selected != "Write my own…":
        st.session_state["question"] = selected
    with st.form("ask_form"):
        question = st.text_area("Your question", key="question", height=105, placeholder="e.g. How much did I spend on dining in 2025?", label_visibility="visible")
        submitted = st.form_submit_button("Generate SQL", type="primary", width="stretch")
    if submitted:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner(f"Asking {provider_label()} to translate your question…"):
                try:
                    provider = get_provider()
                    generated = provider.generate_sql(question, get_schema(db_path))
                    st.session_state["generated_sql"] = generated
                    st.session_state["generated_question"] = question
                    st.session_state.pop("query_result", None)
                    st.session_state.pop("query_error", None)
                except MissingAPIKeyError as exc:
                    st.session_state.pop("generated_sql", None)
                    st.error(str(exc) + " See `.env.example` and the README setup instructions.")
                except LLMError as exc:
                    st.session_state.pop("generated_sql", None)
                    st.error(str(exc))
    generated = st.session_state.get("generated_sql")
    if generated:
        st.divider()
        sql_col, action_col = st.columns([1.5, 1], vertical_alignment="bottom")
        with sql_col:
            st.markdown('<div class="section-kicker">Review before execution</div>', unsafe_allow_html=True)
            st.markdown("### Generated SQL")
        with action_col:
            if st.button("Validate & run query", type="primary", key="execute_query", width="stretch"):
                try:
                    with st.spinner("Checking SQL and reading the database…"):
                        safe_sql = validate_sql(generated)
                        result = query_read_only(db_path, safe_sql)
                    st.session_state["query_result"] = result
                    st.session_state["query_error"] = None
                    st.session_state["validated_sql"] = safe_sql
                except Exception as exc:
                    st.session_state["query_result"] = None
                    st.session_state["query_error"] = str(exc)
        with st.container(border=True):
            st.caption(f"Question · {st.session_state.get('generated_question', '')}")
            st.code(generated, language="sql")
        if st.session_state.get("query_error"):
            scroll_to_results("finsql-query-results")
            st.error(f"Query not executed: {st.session_state['query_error']}")
        result = st.session_state.get("query_result")
        if isinstance(result, pd.DataFrame):
            scroll_to_results("finsql-query-results")
            st.divider()
            st.markdown('<div class="section-kicker">Query output</div>', unsafe_allow_html=True)
            st.markdown("### Results")
            result_col, chart_col = st.columns([1.2, 1], gap="large")
            with result_col:
                with st.container(border=True):
                    st.markdown(f"**Read complete** &nbsp; · &nbsp; {len(result):,} row(s)")
                    if result.empty:
                        st.caption("No rows matched this query.")
                    else:
                        st.dataframe(result, width="stretch", hide_index=True)
            with chart_col:
                with st.container(border=True):
                    st.markdown("**Result summary**")
                    if result.empty:
                        st.caption("No returned values to summarize.")
                    else:
                        st.caption(f"{len(result):,} rows · {', '.join(map(str, result.columns))}")
                        numeric = result.select_dtypes(include="number").columns.tolist()
                        if len(result) == 1 and numeric:
                            for col in numeric:
                                if pd.notna(result.iloc[0][col]):
                                    st.metric(str(col).replace("_", " ").title(), f"{result.iloc[0][col]:,.2f}")
            categorical = [c for c in result.columns if result[c].dtype == "object" and result[c].nunique() <= 40]
            numeric = result.select_dtypes(include="number").columns.tolist()
            if len(result) > 1 and categorical and numeric:
                st.markdown("#### Visualize returned rows")
                chart_options = st.columns([1, 1, 2])
                xcol = chart_options[0].selectbox("Category", categorical, key="chart_x")
                ycol = chart_options[1].selectbox("Measure", numeric, key="chart_y")
                chart_data = result.copy()
                try:
                    fig = px.bar(chart_data, x=xcol, y=ycol, title=f"{ycol} by {xcol}", color_discrete_sequence=["#087e78"])
                    fig.update_layout(margin=dict(l=12,r=12,t=42,b=12), plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font_color="#34423a", title_font_size=15, showlegend=False)
                    st.plotly_chart(fig, width="stretch")
                except Exception as exc:
                    st.caption(f"Could not chart these result columns: {exc}")
    else:
        st.caption(f"To generate a query, configure `{provider_key_name()}` in `.env`. Generated SQL is shown for review before it runs.")

with inspect_tab:
    st.markdown('<div class="eyebrow">Query workbench</div>', unsafe_allow_html=True)
    st.title("SQL Inspector")
    st.markdown('<div class="intro-copy">Paste or refine a query. FinSQL validates it before reading from the local database.</div>', unsafe_allow_html=True)
    editor_col, rules_col = st.columns([1.6, 1], gap="large")
    with editor_col:
        inspector_sql = st.text_area("SQL query", value=st.session_state.get("generated_sql", "SELECT category, ROUND(SUM(amount), 2) AS total_spend FROM transactions WHERE transaction_type = 'debit' GROUP BY category ORDER BY total_spend DESC"), height=220)
        inspect_run = st.button("Validate & run", key="inspect_execute", type="primary")
    with rules_col:
        with st.container(border=True):
            st.markdown("#### Allowed query shape")
            st.markdown("`SELECT` only\n\nOne statement\n\n`transactions` table only")
            st.caption("Read-only SQLite · 3 second execution limit · maximum 1,000 rows")
            st.markdown("#### Available columns")
            st.code(get_schema(db_path), language="text")
    if inspect_run:
        try:
            safe_sql = validate_sql(inspector_sql)
            result = query_read_only(db_path, safe_sql)
            st.session_state["inspector_result"] = result
            st.session_state["inspector_error"] = None
            st.session_state["inspector_sql_safe"] = safe_sql
        except Exception as exc:
            st.session_state["inspector_result"] = None
            st.session_state["inspector_error"] = str(exc)
    if st.session_state.get("inspector_error"):
        scroll_to_results("finsql-inspector-results")
        st.error(st.session_state["inspector_error"])
    if isinstance(st.session_state.get("inspector_result"), pd.DataFrame):
        scroll_to_results("finsql-inspector-results")
        st.divider()
        st.markdown(f"**Query complete** &nbsp; · &nbsp; {len(st.session_state['inspector_result']):,} row(s)")
        with st.expander("Validated SQL"):
            st.code(st.session_state.get("inspector_sql_safe", ""), language="sql")
        st.dataframe(st.session_state["inspector_result"], width="stretch", hide_index=True)

with bench_tab:
    st.markdown('<div class="eyebrow">Evaluation</div>', unsafe_allow_html=True)
    st.title("Benchmark")
    st.markdown('<div class="intro-copy">Ten financial questions compare generated SQL with expected result checks. Run a provider evaluation or the fast deterministic reference suite.</div>', unsafe_allow_html=True)
    st.caption("Execution accuracy is the share of returned results that pass each case assertion. Query success only means the SQL ran. Reference results are not model accuracy.")
    run_col, ref_col = st.columns([1, 1])
    run_llm = run_col.button(f"Run {provider_label()} evaluation", type="primary", width="stretch")
    run_reference = ref_col.button("Run reference checks", width="stretch")
    if run_reference:
        with st.spinner("Running reference SQL checks…"):
            frame, metrics = run_reference_benchmark(db_path)
        st.session_state["benchmark_frame"] = frame
        st.session_state["benchmark_metrics"] = metrics
        st.session_state["benchmark_mode"] = "Reference query checks (not LLM accuracy)"
    if run_llm:
        try:
            provider = get_provider()
            with st.spinner(f"Running 10 {provider_label()} prompts…"): frame, metrics = run_llm_benchmark(db_path, provider)
            st.session_state["benchmark_frame"] = frame
            st.session_state["benchmark_metrics"] = metrics
            st.session_state["benchmark_mode"] = f"Measured {provider_label()} evaluation"
        except MissingAPIKeyError as exc:
            st.error(str(exc) + f" Configure {provider_key_name()} to run model evaluation.")
        except LLMError as exc:
            st.error(str(exc))
    if st.session_state.get("benchmark_frame") is not None:
        m = st.session_state["benchmark_metrics"]
        st.divider()
        st.markdown(f'<div class="section-kicker">Latest run · {st.session_state["benchmark_mode"]}</div>', unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Execution accuracy", f"{m['execution_accuracy']:.0%}")
        c2.metric("Valid SQL rate", f"{m['valid_sql_rate']:.0%}")
        c3.metric("Query success rate", f"{m['query_success_rate']:.0%}")
        c4.metric("Mean latency", f"{m['avg_latency_ms']:.1f} ms")
        st.dataframe(st.session_state["benchmark_frame"], width="stretch", hide_index=True)
    else:
        with st.container(border=True):
            st.markdown("#### No benchmark run yet")
            st.caption(f"Run reference checks without an API key, or configure `{provider_key_name()}` to measure generated SQL.")
