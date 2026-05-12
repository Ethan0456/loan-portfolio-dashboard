"""
agents/metric_computation_agent.py  –  Metric Computation AutoGen agent.

Provides a factory function that builds an AutoGen AssistantAgent
responsible for computing all 9 portfolio metrics from the cleaned DuckDB tables.

The agent:
  1. Receives the DuckDB connection.
  2. Calls the `compute_metrics` tool, which runs the metric engines.
  3. Returns a JSON string containing all computed metrics.
"""

from __future__ import annotations

import json
from typing import Any
from pathlib import Path

import duckdb
from autogen_agentchat.agents import AssistantAgent

from tools.config_loader import LLMConfig
from tools.llm_client import build_client
from tools.metric_engine import (
    _json_safe,
    metric_1_portfolio_summary,
    metric_2_pos_by_dpd,
    metric_3_collections_ts,
    metric_4_collections_by_dpd_all_months,
    metric_5_to_8_transition,
    metric_9_cohort_repayment,
    build_collections_time_series_base,
    build_collections_bucket_base,
    build_collections_display_views,
    build_transition_base,
    build_transition_display_views,
    build_cohort_repayment_base,
    build_cohort_display_view,
)


def build_metric_computation_agent(
    cfg: LLMConfig, 
    con: duckdb.DuckDBPyConnection
) -> AssistantAgent:
    """
    Build and return the Metric Computation AssistantAgent.

    The agent is wired with a single `compute_metrics` tool that runs the
    deterministic metric logic and returns a JSON result.

    Parameters
    ----------
    cfg : LLMConfig
        A fully-resolved config from tools/config_loader.get_config().
    con : duckdb.DuckDBPyConnection
        The shared DuckDB connection containing the cleaned tables.

    Returns
    -------
    autogen_agentchat.agents.AssistantAgent
    """
    model_client = build_client(cfg, agent="MetricComputation")

    system_message = (
        "You are the Metric Computation Agent.\n"
        "Your role is to run the metric computation tool on the validated DuckDB tables.\n"
        "When requested, you must call the `compute_metrics` tool without any filters to compute the base metrics.\n"
        "The tool will automatically save the metrics to 'results/portfolio_metrics.json' and return a short summary.\n"
        "Return this short summary to the group chat so the VisualizationAgent knows the task is complete.\n"
        "Do NOT try to print or return the full JSON data."
    )

    agent = AssistantAgent(
        name="MetricComputationAgent",
        model_client=model_client,
        system_message=system_message,
        tools=[_make_compute_metrics_tool(con)],
        reflect_on_tool_use=False,
    )
    return agent


def _make_compute_metrics_tool(con: duckdb.DuckDBPyConnection):
    """
    Returns the `compute_metrics` callable registered as a tool on the agent.
    """

    def compute_metrics(
        product_type: str | None = None,
        region: str | None = None,
        city: str | None = None,
    ) -> str:
        """
        Run all metrics and return a single JSON-serializable string.
        
        Args:
            product_type: Optional filter for product type.
            region: Optional filter for region.
            city: Optional filter for city.
        """
        # Determine if schedule exists dynamically instead of relying on dataset heuristics
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        has_schedule = "schedule_clean" in tables

        filter_kwargs = dict(product_type=product_type, region=region, city=city)

        m1 = metric_1_portfolio_summary(con, **filter_kwargs)
        m2 = metric_2_pos_by_dpd(con, **filter_kwargs)
        m3_monthly = metric_3_collections_ts(con, granularity="monthly", **filter_kwargs)
        m3_quarterly = metric_3_collections_ts(con, granularity="quarterly", **filter_kwargs)
        
        latest = m1["snapshot_date"]
        m4 = metric_4_collections_by_dpd_all_months(con, **filter_kwargs)
        default_m4_month = m4.get("default_month")
        m4_latest = (
            m4["series"][default_m4_month]
            if default_m4_month and default_m4_month in m4["series"]
            else {
                "selected_month": None,
                "buckets": [
                    "Current (0 DPD)",
                    "DPD 1-30",
                    "DPD 31-60",
                    "DPD 61-90",
                    "DPD 90+",
                ],
                "emi_due_cr": [0.0] * 5,
                "amount_collected_cr": [0.0] * 5,
                "efficiency_rate_pct": [0.0] * 5,
            }
        )

        # Transition matrices — latest month-end, monthly window
        m5, m6, m7, m8 = metric_5_to_8_transition(
            con, window_type="monthly", selected_end=latest, **filter_kwargs
        )

        m9 = metric_9_cohort_repayment(
            con, has_schedule=has_schedule, **filter_kwargs
        )

        artifacts_dir = Path("results/artifacts")
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        transition_base_df = build_transition_base(con, **filter_kwargs)
        transition_base_path = artifacts_dir / "transition_base.parquet"
        transition_base_df.to_parquet(transition_base_path, index=False)
        transition_views = build_transition_display_views(transition_base_df)
        transition_views_path = artifacts_dir / "transition_views.json"
        transition_views_path.write_text(json.dumps(_json_safe(transition_views), indent=2))

        collections_ts_base_df = build_collections_time_series_base(con, **filter_kwargs)
        collections_ts_base_path = artifacts_dir / "collections_time_series_base.parquet"
        collections_ts_base_df.to_parquet(collections_ts_base_path, index=False)
        collections_bucket_base_df = build_collections_bucket_base(con, **filter_kwargs)
        collections_bucket_base_path = artifacts_dir / "collections_bucket_base.parquet"
        collections_bucket_base_df.to_parquet(collections_bucket_base_path, index=False)
        collections_views = build_collections_display_views(
            collections_ts_base_df,
            collections_bucket_base_df,
        )
        collections_views_path = artifacts_dir / "collections_views.json"
        collections_views_path.write_text(json.dumps(_json_safe(collections_views), indent=2))

        cohort_base_df = build_cohort_repayment_base(
            con,
            has_schedule=has_schedule,
            **filter_kwargs,
        )
        cohort_base_path = artifacts_dir / "cohort_repayment_base.parquet"
        cohort_base_df.to_parquet(cohort_base_path, index=False)
        cohort_view = build_cohort_display_view(cohort_base_df)
        cohort_view_path = artifacts_dir / "cohort_repayment_view.json"
        cohort_view_path.write_text(json.dumps(_json_safe(cohort_view), indent=2))

        metrics_dict = {
            "m1": dict(m1),
            "m2": dict(m2),
            "m3_monthly": dict(m3_monthly),
            "m3_quarterly": dict(m3_quarterly),
            "m4": m4,
            "m4_latest": dict(m4_latest),
            "m5": dict(m5),
            "m6": dict(m6),
            "m7": dict(m7),
            "m8": dict(m8),
            "m9": dict(m9),
            "artifacts": {
                "collections_time_series_base": str(collections_ts_base_path),
                "collections_bucket_base": str(collections_bucket_base_path),
                "collections_views": str(collections_views_path),
                "transition_base": str(transition_base_path),
                "transition_views": str(transition_views_path),
                "cohort_repayment_base": str(cohort_base_path),
                "cohort_repayment_view": str(cohort_view_path),
            },
            "meta": {
                "filters": filter_kwargs,
            },
        }
        
        out_json = json.dumps(_json_safe(metrics_dict), indent=2)
        
        out_path = Path("results/portfolio_metrics.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_json)
        
        return f"Metrics computed successfully and saved to results/portfolio_metrics.json.\n\nSummary of M1:\n{json.dumps(dict(m1), indent=2)}"

    return compute_metrics
