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

async def run_pipeline_stream(file_paths, config_name, status_container, log_placeholder, db_path):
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
    
    full_log = ""
    
    try:
        async for msg in orchestrator.run_stream(task=task_prompt):
            # Format message
            if hasattr(msg, "source"):
                source = msg.source
            else:
                source = "System"
                
            if isinstance(msg, TextMessage):
                header = f"[{source}]"
                content = getattr(msg, "content", "")
                full_log += f"{header}\n{content}\n\n"
                
                # Update status container based on source
                if source == "SchemaDiscoveryAgent":
                    status_container.info("🔄 Stage 1: SchemaDiscoveryAgent is mapping fields...")
                elif source == "DataValidationAgent":
                    status_container.info("🔄 Stage 2: DataValidationAgent is validating data...")
                elif source == "MetricComputationAgent":
                    status_container.info("🔄 Stage 3: MetricComputationAgent is generating metrics...")
                elif source == "Orchestrator":
                    status_container.info("⚙️ Orchestrator is planning the next step...")
                    
            elif getattr(msg, "__class__", None) and "ToolCallMessage" in msg.__class__.__name__:
                full_log += f"[{source} - Tool Call]\nExecuting tools...\n\n"
            elif getattr(msg, "__class__", None) and "ToolCallResultMessage" in msg.__class__.__name__:
                full_log += f"[{source} - Tool Result]\nTool execution completed.\n\n"
            else:
                # TaskResult or other
                pass
                
            # Keep log string size manageable in Streamlit UI
            log_placeholder.code(full_log[-4000:], language="text")
            
        return full_log, True
    except Exception as e:
        full_log += f"\nERROR: {str(e)}\n"
        log_placeholder.code(full_log[-4000:], language="text")
        return full_log, False
    finally:
        con.close()
