"""
agents/visualization_agent.py – Visualization AutoGen agent.

Provides a factory function that builds an AutoGen AssistantAgent
responsible for generating visual outputs or UI code based on the computed metrics.
Currently, this is a stub that represents the final step in the pipeline.
"""

from __future__ import annotations

from autogen_agentchat.agents import AssistantAgent

from tools.config_loader import LLMConfig
from tools.llm_client import build_client


def build_visualization_agent(cfg: LLMConfig) -> AssistantAgent:
    """
    Build and return the Visualization AssistantAgent.

    Parameters
    ----------
    cfg : LLMConfig
        A fully-resolved config from tools/config_loader.get_config().

    Returns
    -------
    autogen_agentchat.agents.AssistantAgent
    """
    model_client = build_client(cfg, agent="Visualization")

    system_message = (
        "You are the Visualization Agent.\n"
        "Your role is to receive the final computed metrics from the MetricComputationAgent "
        "and generate the necessary configuration, UI mockups, or confirmation that the data "
        "is ready for display on the dashboard.\n"
        "Acknowledge the metrics received and output a success summary."
    )

    agent = AssistantAgent(
        name="VisualizationAgent",
        model_client=model_client,
        system_message=system_message,
        reflect_on_tool_use=False,
    )
    return agent
