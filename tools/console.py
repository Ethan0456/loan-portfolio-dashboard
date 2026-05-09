import asyncio
import time
from typing import AsyncGenerator, Optional, TypeVar, cast
import json

from autogen_agentchat.base import Response, TaskResult
from autogen_agentchat.messages import (
    BaseAgentEvent,
    BaseChatMessage,
    ModelClientStreamingChunkEvent,
    MultiModalMessage,
    UserInputRequestedEvent,
    ToolCallExecutionEvent,
    ToolCallRequestEvent,
)

T = TypeVar("T", bound=TaskResult | Response)

# ANSI Colors
COLORS = {
    "Orchestrator": "\033[95m", # Magenta
    "SchemaDiscoveryAgent": "\033[94m", # Blue
    "DataValidationAgent": "\033[93m", # Yellow
    "MetricComputationAgent": "\033[92m", # Green
    "VisualizationAgent": "\033[96m", # Cyan
    "Tool": "\033[90m", # Dark Gray
    "System": "\033[1m", # Bold
    "Reset": "\033[0m"
}

def color_text(text: str, role: str) -> str:
    color = COLORS.get(role, COLORS["System"])
    return f"{color}{text}{COLORS['Reset']}"

async def aprint(output: str, end: str = "\n", flush: bool = False) -> None:
    await asyncio.to_thread(print, output, end=end, flush=flush)

async def CustomConsole(
    stream: AsyncGenerator[BaseAgentEvent | BaseChatMessage | T, None],
    *,
    output_stats: bool = False,
) -> T:
    """
    Custom console renderer for Parse.ai agent flow.
    Adds color coding and hides excessive JSON verbosity where needed.
    """
    start_time = time.time()
    last_processed: Optional[T] = None
    streaming_chunks: list[str] = []

    async for message in stream:
        if isinstance(message, TaskResult):
            duration = time.time() - start_time
            if output_stats:
                output = (
                    f"\n{color_text('========== WORKFLOW COMPLETE ==========', 'System')}\n"
                    f"Finish reason: {message.stop_reason}\n"
                    f"Duration: {duration:.2f} seconds\n"
                    f"{color_text('=======================================', 'System')}\n"
                )
                await aprint(output, end="", flush=True)
            last_processed = message  # type: ignore

        elif isinstance(message, Response):
            # Final response
            content = message.chat_message.to_text()
            output = f"\n{color_text(f'--- FINAL RESPONSE ({message.chat_message.source}) ---', message.chat_message.source)}\n{content}\n"
            await aprint(output, end="", flush=True)
            last_processed = message  # type: ignore

        elif isinstance(message, UserInputRequestedEvent):
            pass # ignore in this headless run

        elif isinstance(message, ToolCallRequestEvent):
            await aprint(color_text(f"  [Tool Call] {message.source} requested tools...", "Tool"), flush=True)

        elif isinstance(message, ToolCallExecutionEvent):
            await aprint(color_text(f"  [Tool Output] {message.source} finished execution.", "Tool"), flush=True)

        else:
            message = cast(BaseAgentEvent | BaseChatMessage, message)
            
            if not streaming_chunks:
                header = f"\n{color_text(f'[{message.source}]', message.source)}"
                await aprint(header, end=" ", flush=True)

            if isinstance(message, ModelClientStreamingChunkEvent):
                await aprint(message.content, end="", flush=True)
                streaming_chunks.append(message.content)
            else:
                if streaming_chunks:
                    streaming_chunks.clear()
                    await aprint("", end="\n", flush=True)
                else:
                    # format JSON beautifully if it's JSON
                    text = message.to_text()
                    try:
                        parsed = json.loads(text)
                        text = json.dumps(parsed, indent=2)
                    except Exception:
                        pass
                    await aprint(text, end="\n", flush=True)

    if last_processed is None:
        raise ValueError("No TaskResult or Response was processed.")

    return last_processed
