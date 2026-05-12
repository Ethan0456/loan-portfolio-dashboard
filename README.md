# Loan Portfolio Analytics Platform

This project is a multi-agent pipeline for automated analytics on loan portfolio data. It leverages LLM-powered agents to map, validate, and compute metrics from raw CSV files, with a Streamlit dashboard for interactive exploration and visualization.

![System Architecture](system-design.png)

## Overview

The system consists of two main components:

- **Backend Pipeline**: A multi-agent orchestration pipeline that processes raw loan data through schema mapping, validation, and metric computation.
- **Streamlit Dashboard**: A user-facing dashboard for uploading data, configuring models, interacting with agents, and visualizing results.

## Architecture

### Backend Pipeline

- **MagenticOne Orchestrator**: Controls the flow between agents, ensuring schema mapping, validation, and metric computation are performed in order. Handles retries and error correction.
- **Schema Discovery Agent**: Uses LLMs to map raw CSV columns to canonical schema fields.
- **Data Validation Agent**: Validates mapped data for referential integrity, completeness, and consistency using DuckDB.
- **Metric Computation Agent**: Computes portfolio metrics from validated data and stores results as JSON and Parquet artifacts.
- **Visualization Agent**: (Optional) Generates visualizations after metrics are computed.

### Streamlit Dashboard

- **Tabs**:
	- Portfolio Metrics: View computed metrics and visualizations.
	- AI Interaction: Chat with the agent about schema, metrics, and data.
	- Backend Trajectory: Inspect the multi-agent pipeline’s execution.
	- Token Usage: Monitor LLM API usage and costs.
- **Session Info**: Each analysis session is saved with its data, config, and results for easy retrieval and comparison.

## Initialization & Usage

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (for fast virtual environment and dependency management)

### Setup

```bash
uv venv
source .venv/bin/activate
uv sync
```

### Running the App

To launch the dashboard UI:
```bash
streamlit run dashboard/app.py
```
- Upload your CSV files or use demo datasets.
- Select a model configuration (e.g., `gemma4-31b` for best schema mapping).
- Click "Generate Loan Portfolio" to start a new analysis session.
- Explore metrics, chat with the agent, and review backend execution.

## Data & Results

- **Input**: Raw loan portfolio CSV files (custom or provided demo datasets).
- **Intermediate**: Mapped schema (`results/schema_mapping.json`), validation reports.
- **Output**: Portfolio metrics as JSON and Parquet files for fast rendering and reuse.

## Extensibility

- Add new LLM configs in the `configs/` directory.
- Extend agents in the `agents/` folder for custom logic.
- Add new visualizations in `dashboard/ui_components/`.

## Project Structure

- `main.py` – CLI entry point for the backend pipeline.
- `dashboard/` – Streamlit app and UI components.
- `agents/` – All agent definitions and orchestration logic.
- `canonical/` – Canonical schema and metric definitions.
- `configs/` – LLM and pipeline configuration files.
- `results/` – Output metrics, artifacts, and session data.
- `data/` – Demo datasets for testing.

## License

MIT License
