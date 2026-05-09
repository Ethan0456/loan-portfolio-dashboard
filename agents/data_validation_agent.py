"""
agents/data_validation_agent.py  –  Data Validation AutoGen agent.

Provides a factory function that builds an AutoGen AssistantAgent
responsible for executing deterministic data quality checks on DuckDB tables.

The agent:
  1. Receives the DuckDB connection and table registry.
  2. Calls the `validate_data` tool, which runs tools/validator.run_validation().
  3. Returns the ValidationReport JSON.
"""

from __future__ import annotations

import json
from typing import Literal

import duckdb
from autogen_agentchat.agents import AssistantAgent

from tools.config_loader import LLMConfig
from tools.llm_client import build_client
from tools.validator import run_validation, DatasetType


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_data_validation_agent(
    cfg: LLMConfig, 
    con: duckdb.DuckDBPyConnection
) -> AssistantAgent:
    """
    Build and return the Data Validation AssistantAgent.

    The agent is wired with a single `validate_data` tool that runs the
    deterministic validation logic and returns a JSON result.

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
        "Your role is to run the data validation tool on the ingested DuckDB tables.\n"
        "When requested, you must call the `validate_data` tool with the provided table registry.\n"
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

def detect_dataset_type(table_registry: dict[str, str]) -> DatasetType:
    """
    Heuristic: medium dataset has 5 files (Borrowers, Collateral, Loan_Facilities,
    Payment_Schedule, Collections); large dataset has 3 (borrowers, loans, transactions).
    """
    stems = [s.lower() for s in table_registry.keys()]
    if any("collateral" in s for s in stems) or any("facilit" in s for s in stems):
        return "medium"
    if any("transaction" in s for s in stems) and len(stems) <= 3:
        return "large"
    return "unknown"


def _make_validate_data_tool(con: duckdb.DuckDBPyConnection):
    """
    Returns the `validate_data` callable registered as a tool on the agent.
    """

    def validate_data(table_registry: dict[str, str], dataset_type: str = "unknown") -> str:
        """
        Run data validation on the registered DuckDB tables.

        Args:
            table_registry: A dictionary mapping file stems to DuckDB table names.
                            Example: {"01_Borrowers": "raw_01_Borrowers"}
            dataset_type: The dataset type ("medium", "large", or "unknown").

        Returns:
            JSON string containing the validation report.
        """
        # Validate dataset_type literal
        if dataset_type not in ["medium", "large", "unknown"]:
            dataset_type = "unknown"
            
        if dataset_type == "unknown":
            dataset_type = detect_dataset_type(table_registry)
            
        report = run_validation(con, table_registry, dataset_type)
        return json.dumps(report.to_dict(), indent=2)

    return validate_data
