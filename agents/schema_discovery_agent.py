"""
agents/schema_discovery_agent.py  –  Schema Discovery AutoGen agent.

Provides a factory function that builds an AutoGen AssistantAgent
responsible for mapping raw CSV columns to canonical field names.

The agent:
  1. Receives a list of CSV file paths (from the Orchestrator or directly).
  2. Calls the `discover_schema` tool, which runs the full LLM mapping loop
     via tools/schema_mapper.run_mapping_loop().
  3. Returns the mapping result as a JSON string.

The LLM client is built via tools/llm_client.build_client so that provider
selection, API keys, and token tracking are all handled in one place.

Usage
-----
    import asyncio
    from tools.config_loader import get_config
    from agents.schema_discovery_agent import build_schema_discovery_agent

    cfg   = get_config("openai-gpt-4o")
    agent = build_schema_discovery_agent(cfg)

    # Run standalone (no orchestrator):
    from autogen_agentchat.ui import Console
    from autogen_agentchat.teams import MagenticOneGroupChat  # or any team
    ...

    # Or run directly:
    result_json = await agent.run(
        task='{"file_paths": ["data/loan_tape.csv"]}'
    )
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent

from tools.config_loader import LLMConfig
from tools.llm_client import build_client
from tools.schema_mapper import run_mapping_loop


# ---------------------------------------------------------------------------
# System prompt  (loaded from prompts/schema_discovery.txt)
# ---------------------------------------------------------------------------

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_SYSTEM_PROMPT_TEMPLATE = (_PROMPTS_DIR / "schema_discovery.txt").read_text()


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_schema_discovery_agent(cfg: LLMConfig) -> AssistantAgent:
    """
    Build and return the Schema Discovery AssistantAgent.

    The agent is wired with a single `discover_schema` tool that runs the
    full LLM mapping loop and returns a JSON result.  The agent's own LLM
    client (used for routing / orchestration messages) is also built from
    the same config so everything goes through tools/llm_client.

    Parameters
    ----------
    cfg : LLMConfig
        A fully-resolved config from tools/config_loader.get_config()
        or list_configs().

    Returns
    -------
    autogen_agentchat.agents.AssistantAgent
    """
    # Build the tracked AutoGen client used for the agent's own messages
    model_client = build_client(cfg, agent="SchemaDiscovery")

    # Build the canonical-fields block for the system prompt
    from tools.schema_mapper import _canonical_fields_block, _build_system_prompt
    system_message = _build_system_prompt()

    agent = AssistantAgent(
        name="SchemaDiscoveryAgent",
        model_client=model_client,
        system_message=system_message,
        tools=[_make_discover_schema_tool(cfg)],
        reflect_on_tool_use=False,  # return tool output directly, no extra LLM pass
    )
    return agent


# ---------------------------------------------------------------------------
# Tool: discover_schema
# ---------------------------------------------------------------------------

def _make_discover_schema_tool(cfg: LLMConfig):
    """
    Returns the `discover_schema` callable registered as a tool on the agent.

    The tool itself is synchronous (AutoGen will run it in a thread executor
    when used with an async event loop).  Internally it calls asyncio.run()
    so that run_mapping_loop (which is async) can be invoked from sync code.
    """

    def discover_schema(file_paths: list[str] | str, output_file: str = "results/schema_mapping.json") -> str:
        """
        Map CSV columns to canonical field names.

        Args:
            file_paths: Absolute paths to the uploaded CSV files. Must be a list of strings.
            output_file: Path to save the schema mapping JSON results. Defaults to 'results/schema_mapping.json'.

        Returns:
            JSON string with keys: mapping, missing_required, notes,
            success, attempts, along with a message indicating where results were stored.
        """
        import ast  # safe to import here, json is imported at module level

        if isinstance(file_paths, str):
            try:
                file_paths = ast.literal_eval(file_paths)
            except Exception:
                try:
                    file_paths = json.loads(file_paths)
                except Exception:
                    return json.dumps({"error": "file_paths must be a valid JSON array of strings"})
            
        if not isinstance(file_paths, list):
            # Maybe the LLM passed a single string instead of a list
            if isinstance(file_paths, str):
                file_paths = [file_paths]
            else:
                return json.dumps({"error": f"file_paths must be a list of strings, got {type(file_paths)}"})

        # Clean file paths (LLM sometimes includes brackets or quotes in the string)
        cleaned_paths = [Path(str(p).strip("[]'\" \n")) for p in file_paths]

        result = asyncio.run(
            run_mapping_loop(
                file_paths=cleaned_paths,
                cfg=cfg,
            )
        )

        out_json = json.dumps(
            {
                "mapping": result.flat_mapping(),
                "derivations": [d.to_dict() for d in result.derivations] if result.derivations else [],
                "missing_required": result.missing_required,
                "notes": result.notes,
                "success": result.success,
                "attempts": result.attempts,
            },
            indent=2,
        )

        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_json)

        return f"Results saved to {output_file}\n\n{out_json}"

    return discover_schema
