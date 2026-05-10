import asyncio
import json
import duckdb
from pathlib import Path

from tools.config_loader import get_config
from agents.schema_discovery_agent import build_schema_discovery_agent
from agents.data_validation_agent import build_data_validation_agent
from agents.metric_computation_agent import build_metric_computation_agent
from agents.orchestrator import build_orchestrator

from autogen_agentchat.messages import TextMessage
from tools.logger import get_logger
logger = get_logger("BackendService")

async def run_pipeline_stream(file_paths, config_name, db_path):
    cfg = get_config(config_name)
    
    # Connect to duckdb
    con = duckdb.connect(str(db_path))
    
    # Build agents
    schema_agent = build_schema_discovery_agent(cfg)
    validation_agent = build_data_validation_agent(cfg, con)
    metric_agent = build_metric_computation_agent(cfg, con)
    
    # Build orchestrator
    orchestrator = build_orchestrator(cfg, [
        schema_agent,
        validation_agent,
        metric_agent
    ])
    
    task_prompt = (
        f"Please analyze the following raw loan portfolio data files:\n"
        f"{json.dumps(file_paths, indent=2)}\n\n"
        "Go through the pipeline: Map the schema, validate the data, "
        "and compute the portfolio metrics. Save metrics to disk."
    )
    
    logger.info("Starting Backend Processing Pipeline", extra={
        "files": file_paths,
        "config_name": config_name
    })

    try:
        async for msg in orchestrator.run_stream(task=task_prompt):
            source = getattr(msg, "source", "System")
            msg_type = msg.__class__.__name__
            content = getattr(msg, "content", None)
            
            logger.info(f"Agent Event Yielded: {source} ({msg_type})", extra={
                "source": source,
                "msg_type": msg_type,
                "payload": str(msg.model_dump()) if hasattr(msg, 'model_dump') else str(msg)
            })
            
            # Send status updates based on active agent
            if source == "SchemaDiscoveryAgent":
                yield {"type": "status", "stage": "Stage 1: SchemaDiscoveryAgent is mapping fields..."}
            elif source == "DataValidationAgent":
                yield {"type": "status", "stage": "Stage 2: DataValidationAgent is validating data..."}
            elif source == "MetricComputationAgent":
                yield {"type": "status", "stage": "Stage 3: MetricComputationAgent is generating metrics..."}
            elif source == "Orchestrator":
                yield {"type": "status", "stage": "⚙️ Orchestrator is planning the next step..."}
            
            # Send message logs
            if "ToolCallMessage" in msg_type or msg_type == "ToolCallRequestEvent":
                calls = []
                if isinstance(content, list):
                    for c in content:
                        if hasattr(c, "name"):
                            calls.append(c.name)
                        elif isinstance(c, dict) and "name" in c:
                            calls.append(c["name"])
                content_str = f"Executing tools: {', '.join(calls)}" if calls else str(content)
                yield {"type": "log", "content": f"[{source} - Tool Call]\n{content_str}\n\n"}
            elif "ToolCallResultMessage" in msg_type or msg_type == "ToolCallExecutionEvent":
                yield {"type": "log", "content": f"[{source} - Tool Result]\nTool execution completed.\n\n"}
            elif "TextMessage" in msg_type or msg_type == "TextMessage":
                content_str = str(content) if content is not None else ""
                yield {"type": "log", "content": f"[{source}]\n{content_str}\n\n"}
            else:
                yield {"type": "log", "content": f"[{source} - {msg_type}]\n{str(content)}\n\n"}
                
        logger.info("Pipeline Execution Completed Successfully")
        yield {"type": "done", "success": True}
    except Exception as e:
        logger.error(f"Pipeline Execution Failed: {str(e)}", exc_info=True)
        yield {"type": "log", "content": f"\nERROR: {str(e)}\n"}
        yield {"type": "done", "success": False}
    finally:
        con.close()
