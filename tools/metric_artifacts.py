from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from tools.metric_engine import (
    collections_time_series_from_base,
    metric_4_from_base,
    transition_matrices_from_base,
    cohort_repayment_from_base,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def load_portfolio_metrics(session_path: Path) -> dict[str, Any]:
    return _read_json(session_path / "portfolio_metrics.json")


def load_schema_mapping(session_path: Path) -> dict[str, Any]:
    return _read_json(session_path / "schema_mapping.json")


def resolve_artifact_path(
    session_path: Path,
    manifest_path: str | None,
    default_filename: str,
) -> Path | None:
    session_candidate = session_path / "artifacts" / default_filename
    if session_candidate.exists():
        return session_candidate

    if manifest_path:
        candidate = Path(manifest_path)
        if candidate.is_absolute() and candidate.exists():
            return candidate
        repo_root = Path(__file__).resolve().parents[1]
        repo_candidate = repo_root / candidate
        if repo_candidate.exists():
            return repo_candidate

    return None


def build_interaction_context(session_path: Path) -> dict[str, Any]:
    metrics = load_portfolio_metrics(session_path)
    artifacts = metrics.get("artifacts", {})

    collections_views = _read_json(
        resolve_artifact_path(session_path, artifacts.get("collections_views"), "collections_views.json")
        or Path("__missing__")
    )
    transition_views = _read_json(
        resolve_artifact_path(session_path, artifacts.get("transition_views"), "transition_views.json")
        or Path("__missing__")
    )
    cohort_view = _read_json(
        resolve_artifact_path(session_path, artifacts.get("cohort_repayment_view"), "cohort_repayment_view.json")
        or Path("__missing__")
    )

    return {
        "m1": metrics.get("m1", {}),
        "m2": metrics.get("m2", {}),
        "recent_m3": {
            "monthly_tail": {
                key: value[-3:] if isinstance(value, list) else value
                for key, value in collections_views.get("m3_monthly", {}).items()
            },
            "quarterly_tail": {
                key: value[-3:] if isinstance(value, list) else value
                for key, value in collections_views.get("m3_quarterly", {}).items()
            },
        },
        "recent_m4": collections_views.get("m4", {}),
        "recent_transition_views": transition_views,
        "recent_m9": {
            "cohorts": cohort_view.get("cohorts", [])[-6:],
            "mob_axis_tail": cohort_view.get("mob_axis", [])[-6:],
            "has_target_curve": cohort_view.get("has_target_curve", False),
        },
        "artifact_manifest": artifacts,
    }


def list_metric_artifacts(session_path: Path) -> dict[str, Any]:
    metrics = load_portfolio_metrics(session_path)
    artifacts = metrics.get("artifacts", {})

    collections_views = _read_json(
        resolve_artifact_path(session_path, artifacts.get("collections_views"), "collections_views.json")
        or Path("__missing__")
    )
    transition_views = _read_json(
        resolve_artifact_path(session_path, artifacts.get("transition_views"), "transition_views.json")
        or Path("__missing__")
    )
    cohort_view = _read_json(
        resolve_artifact_path(session_path, artifacts.get("cohort_repayment_view"), "cohort_repayment_view.json")
        or Path("__missing__")
    )

    return {
        "artifacts": artifacts,
        "available_views": {
            "m3": {
                "monthly_periods": collections_views.get("m3_monthly", {}).get("periods", []),
                "quarterly_periods": collections_views.get("m3_quarterly", {}).get("periods", []),
            },
            "m4": {
                "available_months": collections_views.get("m4", {}).get("available_months", []),
                "recent_months": list(collections_views.get("m4", {}).get("recent_views", {}).keys()),
            },
            "m5_m8": {
                "monthly_periods": transition_views.get("available_monthly_periods", []),
                "quarterly_periods": transition_views.get("available_quarterly_periods", []),
                "recent_monthly": list(transition_views.get("recent_views", {}).get("monthly", {}).keys()),
                "recent_quarterly": list(transition_views.get("recent_views", {}).get("quarterly", {}).keys()),
                "recent_n_month_avg": list(transition_views.get("recent_views", {}).get("n_month_avg", {}).keys()),
            },
            "m9": {
                "cohorts": cohort_view.get("cohorts", []),
                "mob_axis": cohort_view.get("mob_axis", []),
                "has_target_curve": cohort_view.get("has_target_curve", False),
            },
        },
    }


def load_metric_view(
    session_path: Path,
    metric_id: str,
    *,
    granularity: str | None = None,
    selected_period: str | None = None,
    window_type: str | None = None,
    averaging_window_months: int = 1,
) -> dict[str, Any]:
    metrics = load_portfolio_metrics(session_path)
    artifacts = metrics.get("artifacts", {})

    if metric_id == "m3":
        collections_views_path = resolve_artifact_path(
            session_path,
            artifacts.get("collections_views"),
            "collections_views.json",
        )
        views = _read_json(collections_views_path or Path("__missing__"))
        if granularity == "quarterly":
            return views.get("m3_quarterly", {})
        return views.get("m3_monthly", {})

    if metric_id == "m4":
        collections_views_path = resolve_artifact_path(
            session_path,
            artifacts.get("collections_views"),
            "collections_views.json",
        )
        views = _read_json(collections_views_path or Path("__missing__"))
        recent = views.get("m4", {}).get("recent_views", {})
        if selected_period and selected_period in recent:
            return recent[selected_period]

        cache_path = (
            session_path / "artifacts" / "collections_views" / f"metric4__{selected_period}.json"
            if selected_period else None
        )
        if cache_path and cache_path.exists():
            return _read_json(cache_path)

        base_path = resolve_artifact_path(
            session_path,
            artifacts.get("collections_bucket_base"),
            "collections_bucket_base.parquet",
        )
        if base_path and selected_period:
            base_df = pd.read_parquet(base_path)
            return metric_4_from_base(base_df, selected_month=selected_period)
        return {}

    if metric_id in {"m5", "m6", "m7", "m8"}:
        transition_views_path = resolve_artifact_path(
            session_path,
            artifacts.get("transition_views"),
            "transition_views.json",
        )
        views = _read_json(transition_views_path or Path("__missing__"))
        key = metric_id
        recent_views = views.get("recent_views", {})
        if window_type == "quarterly" and selected_period in recent_views.get("quarterly", {}):
            return recent_views["quarterly"][selected_period].get(key, {})
        if window_type == "n_month_avg":
            avg_key = f"{averaging_window_months}_{selected_period}"
            if avg_key in recent_views.get("n_month_avg", {}):
                return recent_views["n_month_avg"][avg_key].get(key, {})
        if selected_period in recent_views.get("monthly", {}):
            return recent_views["monthly"][selected_period].get(key, {})

        if selected_period and window_type:
            cache_name = (
                f"{window_type}__{averaging_window_months}__{selected_period}.json"
                if window_type == "n_month_avg"
                else f"{window_type}__{selected_period}.json"
            )
            cache_path = session_path / "artifacts" / "transition_views" / cache_name
            if cache_path.exists():
                return _read_json(cache_path).get(key, {})

        base_path = resolve_artifact_path(
            session_path,
            artifacts.get("transition_base"),
            "transition_base.parquet",
        )
        if base_path and selected_period and window_type:
            base_df = pd.read_parquet(base_path)
            m5, m6, m7, m8 = transition_matrices_from_base(
                base_df,
                window_type=window_type,
                selected_end=selected_period,
                averaging_window_months=averaging_window_months,
            )
            return {
                "m5": m5,
                "m6": m6,
                "m7": m7,
                "m8": m8,
            }.get(metric_id, {})
        return {}

    if metric_id == "m9":
        view_path = resolve_artifact_path(
            session_path,
            artifacts.get("cohort_repayment_view"),
            "cohort_repayment_view.json",
        )
        view = _read_json(view_path or Path("__missing__"))
        if view.get("cohorts"):
            return view
        base_path = resolve_artifact_path(
            session_path,
            artifacts.get("cohort_repayment_base"),
            "cohort_repayment_base.parquet",
        )
        if base_path:
            base_df = pd.read_parquet(base_path)
            return cohort_repayment_from_base(base_df)
        return {}

    if metric_id in {"m1", "m2"}:
        return metrics.get(metric_id, {})

    return {}
