"""
main.py – The Entry Point for Parse.ai Loan Portfolio Analytics.

Accepts CSV files via command line, instantiates all agents,
sets up the DuckDB connection, and starts the Orchestrator loop.
"""

import argparse
import asyncio
import json
import duckdb
from pathlib import Path

from tools.config_loader import get_config
from tools.console import CustomConsole

from agents.schema_discovery_agent import build_schema_discovery_agent
from agents.data_validation_agent import build_data_validation_agent
from agents.metric_computation_agent import build_metric_computation_agent
from agents.visualization_agent import build_visualization_agent
from agents.orchestrator import build_orchestrator

async def main():
    parser = argparse.ArgumentParser(description="Parse.ai Agentic Pipeline")
    parser.add_argument("files", nargs="+", help="Paths to raw CSV files")
    parser.add_argument("--config", default="openai-gpt-4o", help="LLM config key")
    
    args = parser.parse_args()
    
    # Make sure all paths are absolute
    file_paths = [str(Path(p).absolute()) for p in args.files]

    # Load configuration
    cfg = get_config(args.config)
    
    # Create the central in-memory DuckDB connection
    con = duckdb.connect()

    # Instantiate all the specific sub-agents
    print("Building agents...")
    schema_agent = build_schema_discovery_agent(cfg)
    validation_agent = build_data_validation_agent(cfg, con)
    metric_agent = build_metric_computation_agent(cfg, con)
    viz_agent = build_visualization_agent(cfg)

    # Instantiate the patched MagenticOne orchestrator
    print("Building orchestrator...")
    orchestrator = build_orchestrator(cfg, [
        schema_agent,
        validation_agent,
        metric_agent,
        viz_agent
    ])

    task_prompt = (
        f"Please analyze the following raw loan portfolio data files:\n"
        f"{json.dumps(file_paths, indent=2)}\n\n"
        "Go through the complete pipeline: Map the schema, validate the data, "
        "compute the portfolio metrics, and visualize the final results."
    )

    print("Starting Agent Loop...\n")
    try:
        # Run the stream through our CustomConsole for rich terminal UI
        await CustomConsole(
            orchestrator.run_stream(task=task_prompt),
            output_stats=True
        )
    finally:
        con.close()

if __name__ == "__main__":
    asyncio.run(main())
