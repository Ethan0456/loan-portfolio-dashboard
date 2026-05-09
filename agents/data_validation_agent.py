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
        "When requested, you must call the `validate_data` tool with the original `file_paths`.\n"
        "The tool will automatically load the mapping results from `results/schema_mapping.json` (or a custom file you specify), "
        "load the data into DuckDB using the mapping, and validate it.\n"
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

    def validate_data(file_paths: list[str] | str, schema_mapping_file: str = "results/schema_mapping.json") -> str:
        """
        Run data validation on the provided CSV files using the given mapping file.

        Args:
            file_paths: A list of absolute paths to the CSV files. Must be a list of strings.
            schema_mapping_file: Path to the JSON file containing the schema mapping. Defaults to 'results/schema_mapping.json'.

        Returns:
            JSON string containing the validation report.
        """
        import ast
        import json
        from pathlib import Path

        if isinstance(file_paths, str):
            try:
                file_paths = ast.literal_eval(file_paths)
            except Exception:
                try:
                    file_paths = json.loads(file_paths)
                except Exception:
                    pass

        if not isinstance(file_paths, list):
            if isinstance(file_paths, str):
                file_paths = [file_paths]
            else:
                return json.dumps({"error": f"file_paths must be a list of strings, got {type(file_paths)}"})

        cleaned_paths = [str(Path(str(p).strip("[]'\" \n"))) for p in file_paths]
        
        mapping_path = Path(schema_mapping_file)
        if not mapping_path.exists():
            return json.dumps({"error": f"Mapping file not found: {schema_mapping_file}"})
            
        with open(mapping_path, "r") as f:
            mapping_data = json.load(f)
            
        mapping = mapping_data.get("mapping", {})
        derivations = mapping_data.get("derivations", [])

        table_registry = load_and_register(cleaned_paths, mapping, con, derivations=derivations)
        report = run_validation(con, table_registry)
        return json.dumps(report.to_dict(), indent=2)

    return validate_data
