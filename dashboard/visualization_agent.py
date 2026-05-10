import json
from tools.config_loader import get_config
from tools.llm_client import build_client
from autogen_core.models import SystemMessage, UserMessage

async def generate_executive_summary(metrics_json: str, config_name: str) -> str:
    cfg = get_config(config_name)
    client = build_client(cfg, agent="Visualization")
    messages = [
        SystemMessage(content="You are a senior credit risk analyst. Provide a concise, signal-dense executive summary (2-3 short paragraphs max) of the provided loan portfolio metrics. Highlight the size, health, and major risk factors. Format using markdown."),
        UserMessage(content=f"Here are the computed metrics:\n\n{metrics_json}", source="user")
    ]
    response = await client.create(messages)
    return response.content
