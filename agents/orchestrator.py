"""
agents/orchestrator.py – Main workflow Orchestrator using MagenticOneGroupChat.

This module patches the internal prompts of the MagenticOne orchestrator to
enforce our specific data pipeline strategy:
1. Schema Discovery
2. Data Validation
3. Metric Computation
4. Visualization

It also handles the edge cases (e.g., re-running Schema Discovery if validation fails).
"""

from __future__ import annotations

import autogen_agentchat.teams._group_chat._magentic_one._magentic_one_orchestrator as m1_orch
from autogen_agentchat.teams import MagenticOneGroupChat
from autogen_agentchat.base import ChatAgent

from tools.config_loader import LLMConfig
from tools.llm_client import build_client


# ---------------------------------------------------------------------------
# Custom Prompts for Orchestrator Patching
# ---------------------------------------------------------------------------

CUSTOM_PROGRESS_LEDGER_PROMPT = """
Recall we are working on the following request:

{task}

And we have assembled the following team:

{team}

This team is designed to execute a specific workflow for Loan Portfolio Analytics:
1. SchemaDiscoveryAgent: Maps raw CSV files to canonical inputs.
2. DataValidationAgent: Validates the mapped inputs.
3. MetricComputationAgent: Computes portfolio metrics from validated inputs.
4. VisualizationAgent: Generates UI or plots after metrics are successfully computed.

[CRITICAL RULE]
The VERY FIRST agent you call MUST be the SchemaDiscoveryAgent. You cannot validate data or compute metrics without a mapped schema! Do NOT call DataValidationAgent or MetricComputationAgent until SchemaDiscoveryAgent has successfully completed its mapping.

[HAPPY FLOW]
- Step 1: Call SchemaDiscoveryAgent to map the data and save the mapping to results/schema_mapping.json.
- Step 2: Once mapping is successful, call DataValidationAgent to validate the mapped data.
- Step 3: Once validation passes without blocking errors, call MetricComputationAgent to compute metrics.
- Step 4: Once metrics are calculated, call VisualizationAgent.

[EDGE CASES / RE-ROUTING]
- If SchemaDiscoveryAgent fails, inspect the output to find out the error and call SchemaDiscoveryAgent again with appropriate directions to solve it.
- If DataValidationAgent raises validation concerns (passed=false), DO NOT proceed to metrics. Instead, call SchemaDiscoveryAgent to correct any issues with the transformations or mapping and save a new schema mapping file. Pass it the specific validation errors.
- If MetricComputationAgent outputs outlierish or illogical metric values, figure out the issue and call SchemaDiscoveryAgent or DataValidationAgent accordingly to fix the underlying data issue.

To make progress on the request, please answer the following questions, including necessary reasoning:

    - Is the request fully satisfied? (True if complete, or False if the original request has yet to be SUCCESSFULLY and FULLY addressed)
    - Are we in a loop where we are repeating the same requests and / or getting the same responses as before? Loops can span multiple turns, and can include repeated actions like scrolling up or down more than a handful of times.
    - Are we making forward progress? (True if just starting, or recent messages are adding value. False if recent messages show evidence of being stuck in a loop or if there is evidence of significant barriers to success such as the inability to read from a required file)
    - Who should speak next? (select from: {names})
    - What instruction or question would you give this team member? (Phrase as if speaking directly to them, and include any specific information they may need)

Please output an answer in pure JSON format according to the following schema. The JSON object must be parsable as-is. DO NOT OUTPUT ANYTHING OTHER THAN JSON, AND DO NOT DEVIATE FROM THIS SCHEMA:

    {{
       "is_request_satisfied": {{
            "reason": string,
            "answer": boolean
        }},
        "is_in_loop": {{
            "reason": string,
            "answer": boolean
        }},
        "is_progress_being_made": {{
            "reason": string,
            "answer": boolean
        }},
        "next_speaker": {{
            "reason": string,
            "answer": string (select from: {names})
        }},
        "instruction_or_question": {{
            "reason": string,
            "answer": string
        }}
    }}
"""

CUSTOM_TASK_LEDGER_PLAN_PROMPT = """Fantastic. To address this request we have assembled the following team:

{team}

Based on the team composition, and known and unknown facts, please devise a short bullet-point plan for addressing the original request. 
Remember the STRICT sequential flow you must follow:
Step 1: SchemaDiscoveryAgent maps data and saves to results/schema_mapping.json. (This MUST be the first step!)
Step 2: DataValidationAgent validates mapped data.
Step 3: MetricComputationAgent computes metrics.
Step 4: VisualizationAgent visualizes the results.

You MUST handle edge cases by re-routing backward if an agent encounters errors (e.g., call SchemaDiscoveryAgent if DataValidationAgent fails).
"""

def _apply_magenticone_patches():
    """Monkey-patch the internal prompts of the MagenticOneOrchestrator."""
    m1_orch.ORCHESTRATOR_PROGRESS_LEDGER_PROMPT = CUSTOM_PROGRESS_LEDGER_PROMPT
    m1_orch.ORCHESTRATOR_TASK_LEDGER_PLAN_PROMPT = CUSTOM_TASK_LEDGER_PLAN_PROMPT


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_orchestrator(
    cfg: LLMConfig,
    agents: list[ChatAgent]
) -> MagenticOneGroupChat:
    """
    Build and return the patched MagenticOneGroupChat orchestrator.

    Parameters
    ----------
    cfg : LLMConfig
        A fully-resolved config from tools/config_loader.get_config().
    agents : list[ChatAgent]
        The list of agents (SchemaDiscovery, DataValidation, MetricComputation, Visualization)
        to manage.

    Returns
    -------
    MagenticOneGroupChat
    """
    # Apply patches before creating the team
    _apply_magenticone_patches()

    # The orchestrator itself needs an LLM client to parse progress and plan
    model_client = build_client(cfg, agent="Orchestrator")

    # Build the group chat team
    team = MagenticOneGroupChat(
        participants=agents,
        model_client=model_client,
        max_turns=30,  # Allow enough turns for edge case routing
    )
    
    return team
