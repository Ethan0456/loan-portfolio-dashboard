import json
import duckdb
from pathlib import Path
from tools.config_loader import get_config
from tools.llm_client import build_client
from tools.metric_artifacts import (
    build_interaction_context,
    list_metric_artifacts,
    load_metric_view,
)
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage


async def ask_interaction_agent(
    user_query: str, session_path: Path, config_name: str
) -> str:
    cfg = get_config(config_name)
    client = build_client(cfg, agent="Interaction")

    # Read Contexts
    metrics_json = "{}"
    metrics_file = session_path / "portfolio_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r") as f:
            metrics_json = f.read()

    schema_json = "{}"
    schema_file = session_path / "schema_mapping.json"
    if schema_file.exists():
        with open(schema_file, "r") as f:
            schema_json = f.read()

    artifact_context_json = json.dumps(build_interaction_context(session_path), indent=2)

    # DuckDB Tool
    db_path = session_path / "portfolio.duckdb"
    con = duckdb.connect(str(db_path), read_only=True)
    tables = con.execute("SHOW TABLES").fetchall()
    print("Available tables:", tables)
    tables = [t[0] for t in tables]
    con.close()

    def execute_duckdb_sql(query: str) -> str:
        """Executes a SELECT SQL query on the portfolio.duckdb database and returns the result."""
        print(f"Executing DuckDB SQL Query: {query}")
        try:
            # Prevent dangerous or invalid SQL
            normalized = query.lower().strip()
            if "from duckdb" in normalized:
                return (
                    "Error: Invalid table reference 'duckdb'. "
                    "Use actual table names from the database."
                )

            con = duckdb.connect(str(db_path), read_only=True)
            df = con.execute(query).df()
            con.close()
            return df.to_csv(index=False)

        except Exception as e:
            return f"Error executing SQL: {e}"

    def list_available_metric_artifacts() -> str:
        """List available metric artifacts and periods/cohorts for this session."""
        try:
            return json.dumps(list_metric_artifacts(session_path), indent=2)
        except Exception as e:
            return f"Error loading artifact index: {e}"

    def load_metric_artifact_view(
        metric_id: str,
        granularity: str | None = None,
        selected_period: str | None = None,
        window_type: str | None = None,
        averaging_window_months: int = 1,
    ) -> str:
        """
        Load a deterministic metric view from precomputed artifacts.

        metric_id: one of m1..m9
        granularity: use for m3 ('monthly' or 'quarterly')
        selected_period: month/quarter like '2026-03'
        window_type: for m5..m8 ('monthly', 'quarterly', 'n_month_avg')
        averaging_window_months: for n_month_avg views
        """
        try:
            payload = load_metric_view(
                session_path,
                metric_id,
                granularity=granularity,
                selected_period=selected_period,
                window_type=window_type,
                averaging_window_months=averaging_window_months,
            )
            return json.dumps(payload, indent=2)
        except Exception as e:
            return f"Error loading metric artifact view: {e}"

    system_msg = f"""You are a helpful Loan Portfolio Q&A Assistant.
You have access to:
1. precomputed metric artifacts via `list_available_metric_artifacts` and `load_metric_artifact_view`
2. the duckdb database via `execute_duckdb_sql` for deeper investigation

Prefer the artifact tools first for questions about Metrics 1 to 9, because those artifacts match what the dashboard renders.
Use DuckDB SQL mainly for deep dives not already covered by the metric artifacts.

Following tables are available in the database:
Tables: {tables}

You also have the following context:
Schema Mapping: {schema_json}
Portfolio Metrics: {metrics_json}
Recent Metric Artifact Context: {artifact_context_json}

Answer the user's question accurately.
If the question is about a metric view, periods, cohorts, or values shown on the dashboard, use the artifact tools first.
If you use a tool, you will see the output and then you must provide the final answer.
NEVER query a table named 'duckdb'."""

    agent = AssistantAgent(
        name="InteractionAgent",
        model_client=client,
        system_message=system_msg,
        tools=[list_available_metric_artifacts, load_metric_artifact_view, execute_duckdb_sql],
        reflect_on_tool_use=False,
    )

    response = await agent.on_messages(
        [TextMessage(content=user_query, source="user")], None
    )
    return response.chat_message.content
