from PIL import ExifTags
import streamlit as st
import subprocess
import os
import sys
from pathlib import Path

# Add root dir to sys path so local modules like tools and dashboard can be imported
root_dir = Path(__file__).parent.parent.absolute()
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import json
import time
import shutil
from datetime import datetime
import asyncio

from tools.logger import get_logger

logger = get_logger(name="StreamlitUI")

st.set_page_config(page_title="Parse.ai Loan Analytics", layout="wide")
st.title("Parse.ai Loan Portfolio Analytics Dashboard")

from dashboard.visualization_agent import generate_executive_summary

sessions_dir = root_dir / "sessions"
sessions_dir.mkdir(parents=True, exist_ok=True)

if "current_session" not in st.session_state:
    st.session_state["current_session"] = "new"

st.sidebar.header("Sessions")
if st.sidebar.button("➕ Start New Session", use_container_width=True):
    st.session_state["current_session"] = "new"
    st.rerun()

session_folders = sorted([d.name for d in sessions_dir.iterdir() if d.is_dir()], reverse=True)
session_options = ["Current (New)"] + session_folders

current_index = 0
if st.session_state["current_session"] in session_folders:
    current_index = session_folders.index(st.session_state["current_session"]) + 1

selected_session_label = st.sidebar.selectbox("Past Sessions", session_options, index=current_index)
selected_session = "new" if selected_session_label == "Current (New)" else selected_session_label

if st.session_state["current_session"] != selected_session:
    st.session_state["current_session"] = selected_session
    st.rerun()

is_new = st.session_state["current_session"] == "new"
session_path = sessions_dir / st.session_state["current_session"] if not is_new else None

st.sidebar.markdown("---")

# 1. Inputs (New Session) or Cached Inputs (Past Session)
files_to_process = []
selected_config = "openai-gpt-4o"

if is_new:
    st.sidebar.subheader("New Analysis Setup")
    configs_dir = root_dir / "configs"
    available_configs = [f.stem for f in configs_dir.glob("*.yaml")] if configs_dir.exists() else ["openai-gpt-4o"]
    selected_config = st.sidebar.selectbox("Select Model Configuration", available_configs)
    
    dataset_option = st.sidebar.radio("Choose Dataset", ["Upload Custom Files", "Medium Dataset (Demo)", "Large Dataset (Demo)"])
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

    generate_btn = st.sidebar.button("🚀 Generate Loan Portfolio", disabled=not files_to_process, use_container_width=True)
else:
    st.sidebar.subheader("Cached Analysis")
    config_file = session_path / "config.json"
    if config_file.exists():
        with open(config_file, "r") as f:
            cfg_data = json.load(f)
            selected_config = cfg_data.get("config", "unknown")
    st.sidebar.info(f"Model: {selected_config}")
    
    data_dir = session_path / "data"
    if data_dir.exists():
        cached_files = [f.name for f in data_dir.glob("*.csv")]
        st.sidebar.write(f"**Data:** {len(cached_files)} files")
        
    st.sidebar.button("🚀 Generate Loan Portfolio", disabled=True, use_container_width=True)
    generate_btn = False

# Layout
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
    if is_new:
        st.subheader("MagenticOne Orchestrator Logs")
        log_expander = st.empty()

# 2. Execution Logic
if generate_btn and is_new:
    status_container.info("⏳ Starting Backend Processing Pipeline...")
    
    # Setup session directory
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_session_path = sessions_dir / session_id
    data_path = new_session_path / "data"
    data_path.mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(new_session_path / "config.json", "w") as f:
        json.dump({"config": selected_config}, f)
        
    # Copy files
    session_files_to_process = []
    for fp in files_to_process:
        dest = data_path / Path(fp).name
        shutil.copy(fp, dest)
        session_files_to_process.append(str(dest))
        
    # Clear old results/logs
    old_results = root_dir / "results"
    old_logs = root_dir / "logs"
    if old_results.exists():
        shutil.rmtree(old_results)
    if (old_logs / "llm_usage.jsonl").exists():
        (old_logs / "llm_usage.jsonl").unlink(missing_ok=True)
    
    # Run pipeline
    import threading
    import queue
    from dashboard.backend_service import run_pipeline_stream
    
    with log_expander.container():
        log_placeholder = st.empty()
        
    db_path = root_dir / "results" / "portfolio.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    def run_pipeline_in_thread(files, cfg_name, db, q):
        async def _run():
            async for event in run_pipeline_stream(files, cfg_name, db):
                q.put(event)
            q.put({"type": "finished"})
            
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_run())
        finally:
            loop.close()

    q = queue.Queue()
    thread = threading.Thread(target=run_pipeline_in_thread, args=(session_files_to_process, selected_config, db_path, q))
    thread.start()
    
    full_log = ""
    success = False
    
    while True:
        try:
            event = q.get(timeout=0.1)
            if event["type"] == "status":
                status_container.info(f"🔄 {event['stage']}")
            elif event["type"] == "log":
                full_log += event["content"]
                log_placeholder.code(full_log[-4000:], language="text")
            elif event["type"] == "done":
                success = event["success"]
            elif event["type"] == "finished":
                break
        except queue.Empty:
            if not thread.is_alive():
                # process remaining
                while not q.empty():
                    event = q.get()
                    if event["type"] == "status":
                        status_container.info(f"🔄 {event['stage']}")
                    elif event["type"] == "log":
                        full_log += event["content"]
                        log_placeholder.code(full_log[-4000:], language="text")
                    elif event["type"] == "done":
                        success = event["success"]
                break
            time.sleep(0.01)
            
    # ALWAYS save trajectory and logs, even if the pipeline failed partway through
    with open(new_session_path / "trajectory.txt", "w") as f:
        f.write(full_log)
        
    if old_results.exists():
        for filename in ["portfolio_metrics.json", "portfolio.duckdb", "schema_mapping.json"]:
            if (old_results / filename).exists():
                shutil.copy(old_results / filename, new_session_path / filename)
                
    if (old_logs / "llm_usage.jsonl").exists():
        shutil.copy(old_logs / "llm_usage.jsonl", new_session_path / "llm_usage.jsonl")

    if success:
        status_container.success("✅ Backend Pipeline Completed Successfully! Metrics saved to session.")
        st.session_state["current_session"] = session_id
        st.rerun()
    else:
        status_container.error("❌ Pipeline Failed. Check the Backend Trajectory tab for details.")
        # Switch session so the user can inspect the failed trajectory
        st.session_state["current_session"] = session_id
        st.rerun()

# 3. Display Logic for Active Session
if not is_new and session_path.exists():
    metrics_file = session_path / "portfolio_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r") as f:
            metrics = json.load(f)
            
        with summary_container:
            st.markdown("### 📊 Executive Summary")
            summary_file = session_path / "summary.md"
            if summary_file.exists():
                with open(summary_file, "r") as f:
                    st.markdown(f.read())
            else:
                with st.spinner("Generating insights..."):
                    try:
                        summary = asyncio.run(generate_executive_summary(json.dumps(metrics, indent=2), selected_config))
                        with open(summary_file, "w") as f:
                            f.write(summary)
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
            
            m2_pos = m2.get("pos_cr", [])
            npl_ratio = (m2_pos[-1] / sum(m2_pos) * 100) if m2_pos and sum(m2_pos) > 0 else 0
            col4.metric("NPL Ratio (>90 DPD)", f"{npl_ratio:.2f}%")
            
            st.markdown("---")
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

    with tab_tokens:
        st.subheader("LLM Token Usage")
        usage_path = session_path / "llm_usage.jsonl"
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
                cols = ["timestamp", "agent", "model", "prompt_tokens", "completion_tokens"]
                cols = [c for c in cols if c in df_usage.columns] + [c for c in df_usage.columns if c not in cols]
                df_usage = df_usage[cols]
                st.dataframe(df_usage, use_container_width=True)
        else:
            st.info("No token usage logs found for this session.")

    with tab_backend:
        st.subheader("MagenticOne Orchestrator Logs")
        traj_path = session_path / "trajectory.txt"
        if traj_path.exists():
            with open(traj_path, "r") as f:
                st.code(f.read(), language="text")
        else:
            st.info("No trajectory logs found for this session.")
            
    with tab_chat:
        st.subheader("Interactive AI Chat")
        from dashboard.interaction_agent import ask_interaction_agent
        
        chat_file = session_path / "chat.json"
        if "chat_history" not in st.session_state:
            if chat_file.exists():
                with open(chat_file, "r") as f:
                    st.session_state["chat_history"] = json.load(f)
            else:
                st.session_state["chat_history"] = []
                
        messages_container = st.container(height=600)
        
        with messages_container:
            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                
        user_input = st.chat_input("Ask a question about the portfolio data...")
        if user_input:
            st.session_state["chat_history"].append({"role": "user", "content": user_input})
            
            with messages_container:
                with st.chat_message("user"):
                    st.markdown(user_input)
                    
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            reply = asyncio.run(ask_interaction_agent(user_input, session_path, selected_config))
                            st.markdown(reply)
                            st.session_state["chat_history"].append({"role": "assistant", "content": reply})
                            
                            with open(chat_file, "w") as f:
                                json.dump(st.session_state["chat_history"], f, indent=2)
                        except Exception as e:
                            st.error(f"Error communicating with agent: {e}")
