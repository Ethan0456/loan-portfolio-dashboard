import json
import duckdb
from pathlib import Path
from tools.config_loader import get_config
from tools.llm_client import build_client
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

    # DuckDB Tool
    db_path = session_path / "portfolio.duckdb"
    con = duckdb.connect(str(db_path), read_only=True)
    tables = con.execute("SHOW TABLES").fetchall()
    print("Available tables:", tables)
    tables = [t[0] for t in tables]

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

    system_msg = f"""You are a helpful Loan Portfolio Q&A Assistant.
You have access to the duckdb database via the `execute_duckdb_sql` tool.
The database contains cleaned loan data.

Following tables are available in the database:
Tables: {tables}

You also have the following context:
Schema Mapping: {schema_json}
Portfolio Metrics: {metrics_json}

Answer the user's question accurately. Use the `execute_duckdb_sql` tool if you need to run queries on the duckdb database to answer deep dive questions.
If you use the tool, you will see the output and then you must provide the final answer.
NEVER query a table named 'duckdb'."""

    agent = AssistantAgent(
        name="InteractionAgent",
        model_client=client,
        system_message=system_msg,
        tools=[execute_duckdb_sql],
        reflect_on_tool_use=False,
    )

    response = await agent.on_messages(
        [TextMessage(content=user_query, source="user")], None
    )
    return response.chat_message.content
