import streamlit as st
import subprocess
import os
import sys
from pathlib import Path
import json
import time

st.set_page_config(page_title="Parse.ai Loan Analytics", layout="wide")

st.title("Parse.ai Loan Portfolio Analytics Dashboard")

# Ensure dashboard directory exists from where we might run
root_dir = Path(__file__).parent.parent.absolute()
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

# 1. Config selection
configs_dir = root_dir / "configs"
if configs_dir.exists():
    available_configs = [f.stem for f in configs_dir.glob("*.yaml")]
else:
    available_configs = ["openai-gpt-4o"]

selected_config = st.sidebar.selectbox(
    "Select Model Configuration", 
    available_configs, 
    index=available_configs.index("openai-gpt-4o") if "openai-gpt-4o" in available_configs else 0
)

# Dataset selection
st.sidebar.subheader("Data Ingestion")
dataset_option = st.sidebar.radio("Choose Dataset", ["Upload Custom Files", "Medium Dataset (Demo)", "Large Dataset (Demo)"])

files_to_process = []

if dataset_option == "Upload Custom Files":
    uploaded_files = st.sidebar.file_uploader("Upload Raw Loan Tape CSVs", accept_multiple_files=True, type=['csv'])
    if uploaded_files:
        upload_dir = root_dir / "results" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        for uf in uploaded_files:
            file_path = upload_dir / uf.name
            with open(file_path, "wb") as f:
                f.write(uf.getbuffer())
            files_to_process.append(str(file_path))
elif dataset_option == "Medium Dataset (Demo)":
    files_to_process = [str(p.absolute()) for p in (root_dir / "data" / "medium_dataset").glob("*.csv")]
else:
    files_to_process = [str(p.absolute()) for p in (root_dir / "data" / "large_dataset").glob("*.csv")]

st.sidebar.markdown("---")
generate_btn = st.sidebar.button("🚀 Generate Loan Portfolio", disabled=not files_to_process, use_container_width=True)

# Main UI layout setup for future tabs
tab_metrics, tab_chat, tab_backend, tab_tokens = st.tabs([
    "📊 Portfolio Metrics", 
    "💬 AI Interaction", 
    "🤖 Backend Trajectory", 
    "💰 Token Usage"
])

with tab_metrics:
    status_container = st.empty()
    summary_container = st.container()
    metrics_container = st.container()

with tab_backend:
    st.subheader("MagenticOne Orchestrator Logs")
    log_expander = st.empty()

# 2. Triggering Backend Processing
if generate_btn:
    status_container.info("⏳ Starting Backend Processing Pipeline...")
    
    # Run the pipeline as a subprocess to capture output
    cmd = [sys.executable, str(root_dir / "main.py"), "--config", selected_config] + files_to_process
    
    # Create an empty placeholder for logs
    full_log = ""
    with log_expander.container():
        log_placeholder = st.code("", language="text")
    
    process = subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT, 
        text=True, 
        bufsize=1,
        cwd=str(root_dir)
    )
    
    # Read output line by line to update UI in real-time
    for line in iter(process.stdout.readline, ''):
        full_log += line
        
        # Real-time stage indicators
        if "[SchemaDiscoveryAgent]" in line and "requested tools" in line:
            status_container.info("🔄 Stage 1: Discovering Schema and Mapping Fields...")
        elif "DataValidationAgent" in line and "requested tools" in line:
            status_container.info("🔄 Stage 2: Joining Tables and Validating Data...")
        elif "MetricComputationAgent" in line and "requested tools" in line:
            status_container.info("🔄 Stage 3: Generating Portfolio Metrics...")
            
        # Update detailed logs (show last 3000 chars to avoid memory issues in Streamlit)
        log_placeholder.code(full_log[-3000:], language="text")
        
    process.stdout.close()
    return_code = process.wait()
    
    if return_code == 0:
        status_container.success("✅ Backend Pipeline Completed Successfully! Metrics saved to disk.")
        st.session_state["pipeline_run"] = True
    else:
        status_container.error("❌ Pipeline Failed. Check the Backend Trajectory tab for details.")

with tab_tokens:
    st.subheader("LLM Token Usage")
    usage_path = root_dir / "logs" / "llm_usage.jsonl"
    if usage_path.exists():
        import pandas as pd
        
        usage_data = []
        with open(usage_path, "r") as f:
            for line in f:
                if line.strip():
                    usage_data.append(json.loads(line))
        
        if usage_data:
            df_usage = pd.DataFrame(usage_data)

            total_prompt = df_usage["prompt_tokens"].sum() if "prompt_tokens" in df_usage.columns else 0
            total_comp = df_usage["completion_tokens"].sum() if "completion_tokens" in df_usage.columns else 0
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Prompt Tokens", f"{total_prompt:,}")
            col2.metric("Total Completion Tokens", f"{total_comp:,}")
            col3.metric("Total Tokens", f"{total_prompt + total_comp:,}")

            st.space(size=10)
            st.markdown("### Usage Table")
            # Reorder columns for readability if they exist
            cols = ["timestamp", "agent", "model", "prompt_tokens", "completion_tokens"]
            cols = [c for c in cols if c in df_usage.columns] + [c for c in df_usage.columns if c not in cols]
            df_usage = df_usage[cols]
            st.dataframe(df_usage, use_container_width=True)
    else:
        st.info("No token usage logs found yet.")

# Helper function for async LLM calls
async def generate_executive_summary(metrics_json, config_name):
    from tools.config_loader import get_config
    from tools.llm_client import build_client
    from autogen_core.models import SystemMessage, UserMessage
    
    cfg = get_config(config_name)
    client = build_client(cfg, agent="Visualization")
    messages = [
        SystemMessage(content="You are a senior credit risk analyst. Provide a concise, signal-dense executive summary (2-3 short paragraphs max) of the provided loan portfolio metrics. Highlight the size, health, and major risk factors. Format using markdown."),
        UserMessage(content=f"Here are the computed metrics:\n\n{metrics_json}", source="user")
    ]
    response = await client.create(messages)
    return response.content

# Setup structure for step 3, 4, 5...
if st.session_state.get("pipeline_run", False) or Path("results/portfolio_metrics.json").exists():
    metrics_path = Path("results/portfolio_metrics.json")
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
            
        with summary_container:
            st.markdown("### 📊 Executive Summary")
            with st.spinner("Generating insights..."):
                try:
                    import asyncio
                    summary = asyncio.run(generate_executive_summary(json.dumps(metrics, indent=2), selected_config))
                    st.markdown(summary)
                except Exception as e:
                    st.error(f"Could not generate summary: {e}")
            
        with metrics_container:
            st.markdown("---")
            st.markdown("### Portfolio Metrics")
            
            import pandas as pd
            
            # --- M1: Portfolio Snapshot ---
            m1 = metrics.get("m1", {})
            m2 = metrics.get("m2", {})
            
            st.subheader("M1: Portfolio Snapshot")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Outstanding", f"${m1.get('principal_outstanding_cr', 0):,.2f}")
            col2.metric("Active Loans", f"{m1.get('n_active_loans', 0):,}")
            col3.metric("WAVG Interest Rate", f"{m1.get('weighted_avg_interest_rate_pct', 0)}%")
            
            # Calculate NPL Ratio from M2 for KPI
            m2_pos = m2.get("pos_cr", [])
            npl_ratio = (m2_pos[-1] / sum(m2_pos) * 100) if m2_pos and sum(m2_pos) > 0 else 0
            col4.metric("NPL Ratio (>90 DPD)", f"{npl_ratio:.2f}%")
            
            st.markdown("---")
            
            # --- M2 and M3 ---
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.subheader("M2: Portfolio by DPD Bucket")
                if m2 and "buckets" in m2 and "pos_cr" in m2:
                    df_m2 = pd.DataFrame({"DPD Bucket": m2["buckets"], "Outstanding Balance": m2["pos_cr"]})
                    st.bar_chart(data=df_m2, x="DPD Bucket", y="Outstanding Balance")
                    
            with col_b:
                st.subheader("M3: Collection Efficiency (Monthly)")
                m3 = metrics.get("m3_monthly", {})
                if m3 and "periods" in m3 and "efficiency_rate_pct" in m3:
                    df_m3 = pd.DataFrame({"Month": m3["periods"], "Efficiency %": m3["efficiency_rate_pct"]})
                    st.line_chart(data=df_m3, x="Month", y="Efficiency %")
            
            st.markdown("---")
            
            # --- M4 and M9 ---
            col_c, col_d = st.columns(2)
            
            with col_c:
                st.subheader("M4: Collection Efficiency by DPD")
                m4 = metrics.get("m4_latest", {})
                if m4 and "buckets" in m4 and "efficiency_rate_pct" in m4:
                    df_m4 = pd.DataFrame({"DPD Bucket": m4["buckets"], "Efficiency %": m4["efficiency_rate_pct"]})
                    st.bar_chart(data=df_m4, x="DPD Bucket", y="Efficiency %")
                    
            with col_d:
                st.subheader("M9: Repayment Cohorts (Target Curve)")
                m9 = metrics.get("m9", {})
                if m9 and "target_curve" in m9:
                    df_m9 = pd.DataFrame({"MOB": m9.get("mob_axis", []), "Repayment %": m9["target_curve"]})
                    st.line_chart(data=df_m9, x="MOB", y="Repayment %")
                        
            st.markdown("---")
            
            # --- M5, M6, M7, M8: Transition Matrices ---
            st.subheader("Roll Rate Transition Matrices")
            tm_tabs = st.tabs(["M5: POS (Value)", "M6: POS (%)", "M7: Loan Count", "M8: Loan Count (%)"])
            
            for tab, m_key in zip(tm_tabs, ["m5", "m6", "m7", "m8"]):
                with tab:
                    m_data = metrics.get(m_key, {})
                    if m_data and "matrix" in m_data:
                        df_matrix = pd.DataFrame(m_data["matrix"], columns=m_data["buckets"], index=m_data["buckets"])
                        st.dataframe(df_matrix.style.format("{:.2f}"))
                    else:
                        st.write("No data available.")
