"""
agents/data_validation_agent.py  –  Data Validation AutoGen agent.

Provides a factory function that builds an AutoGen AssistantAgent
responsible for executing deterministic data quality checks on DuckDB tables.
"""

from __future__ import annotations

import json
from typing import Literal

import duckdb
from autogen_agentchat.agents import AssistantAgent

from tools.config_loader import LLMConfig
from tools.llm_client import build_client
from tools.validator import run_validation
from tools.csv_reader import load_and_register


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_data_validation_agent(
    cfg: LLMConfig, 
    con: duckdb.DuckDBPyConnection
) -> AssistantAgent:
    """
    Build and return the Data Validation AssistantAgent.

    Parameters
    ----------
    cfg : LLMConfig
        A fully-resolved config from tools/config_loader.get_config().
    con : duckdb.DuckDBPyConnection
        The shared DuckDB connection containing the ingested tables.

    Returns
    -------
    autogen_agentchat.agents.AssistantAgent
    """
    model_client = build_client(cfg, agent="DataValidation")

    system_message = (
        "You are the Data Validation Agent.\n"
        "Your role is to run the data validation tool on the mapped CSV files.\n"
        "When requested, you must call the `validate_data` tool with the original `file_paths` and the `mapping` JSON provided by the SchemaDiscoveryAgent.\n"
        "The tool will automatically load the data into DuckDB using the mapping and validate it.\n"
        "Return the validation report JSON exactly as output by the tool.\n"
        "If the validation fails (passed=false), highlight the blocking errors clearly.\n"
        "If it succeeds, summarize the total active loans and the snapshot dates available."
    )

    agent = AssistantAgent(
        name="DataValidationAgent",
        model_client=model_client,
        system_message=system_message,
        tools=[_make_validate_data_tool(con)],
        reflect_on_tool_use=False,
    )
    return agent


# ---------------------------------------------------------------------------
# Tool: validate_data
# ---------------------------------------------------------------------------

def _make_validate_data_tool(con: duckdb.DuckDBPyConnection):
    """
    Returns the `validate_data` callable registered as a tool on the agent.
    """

    def validate_data(file_paths: list[str] | str, mapping: dict[str, str] | str, derivations: list[dict] | str = "") -> str:
        """
        Run data validation on the provided CSV files using the given mapping.

        Args:
            file_paths: A list of absolute paths to the CSV files. Must be a list of strings.
            mapping: A dictionary mapping original column names to canonical field names.
            derivations: A list of dictionaries representing FieldDerivation objects.

        Returns:
            JSON string containing the validation report.
        """
        if isinstance(file_paths, str):
            import ast
            try:
                file_paths = ast.literal_eval(file_paths)
            except Exception:
                import json
                try:
                    file_paths = json.loads(file_paths)
                except Exception:
                    pass
        
        if isinstance(mapping, str):
            import ast
            try:
                mapping = ast.literal_eval(mapping)
            except Exception:
                import json
                try:
                    mapping = json.loads(mapping)
                except Exception:
                    pass

        if isinstance(derivations, str) and derivations.strip():
            import ast
            try:
                derivations = ast.literal_eval(derivations)
            except Exception:
                import json
                try:
                    derivations = json.loads(derivations)
                except Exception:
                    pass
        
        if not isinstance(derivations, list):
            derivations = []

        table_registry = load_and_register(file_paths, mapping, con, derivations=derivations)
        report = run_validation(con, table_registry)
        return json.dumps(report.to_dict(), indent=2)

    return validate_data
