"""
Metric Engine — pure deterministic functions for all 17 metrics.

All functions accept a DuckDB connection (with loans_clean, collections_clean,
schedule_clean tables registered) plus optional filter kwargs
(product_type, region, city) and return typed dicts from canonical/metrics.py.

Units: INR Crore = INR / 1e7
"""

from __future__ import annotations

import duckdb
import pandas as pd
from typing import Optional

from canonical.model import DPD_BUCKET_ORDER
from canonical.metrics import (
    PortfolioSummary,
    POSByDPDBucket,
    CollectionsTimeSeries,
    CollectionsByDPDBucket,
    TransitionMatrix,
    CohortRepaymentRate,
)

_CR = 1e7   # INR → Crore divisor


def _json_safe(value):
    """Recursively convert pandas/numpy scalars into plain Python JSON-safe values."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:
            pass
    return value


# ---------------------------------------------------------------------------
# Filter helper
# ---------------------------------------------------------------------------

def _filter_clause(
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
    table_alias: str = "",
) -> str:
    """Build a SQL WHERE clause fragment for the optional global filters."""
    prefix = f"{table_alias}." if table_alias else ""
    parts = []
    if product_type:
        parts.append(f"{prefix}product_type = '{product_type}'")
    if region:
        parts.append(f"{prefix}region = '{region}'")
    if city:
        parts.append(f"{prefix}city = '{city}'")
    return ("AND " + " AND ".join(parts)) if parts else ""


def _latest_snapshot(con: duckdb.DuckDBPyConnection) -> str:
    return con.execute(
        "SELECT MAX(snapshot_date)::DATE::VARCHAR FROM loans_clean"
    ).fetchone()[0]


def _prior_snapshot(con: duckdb.DuckDBPyConnection, latest: str) -> str | None:
    row = con.execute(
        "SELECT MAX(snapshot_date)::DATE::VARCHAR FROM loans_clean "
        f"WHERE snapshot_date::DATE < '{latest}'::DATE"
    ).fetchone()
    return row[0] if row else None


def _table_columns(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
) -> set[str]:
    try:
        return {
            row[0]
            for row in con.execute(f"DESCRIBE {table_name}").fetchall()
        }
    except Exception:
        return set()


def _normalize_period_key(label: str | None) -> str | None:
    if not label:
        return None
    label = str(label).strip()
    if len(label) == 7 and label[4] == "-":
        return label
    parsed = pd.to_datetime(label, errors="coerce")
    if pd.isna(parsed):
        return label
    return parsed.strftime("%Y-%m")


def _canonical_bucket_case(
    *,
    dpd_expr: str | None = None,
    bucket_expr: str | None = None,
) -> str:
    bucket_fallback = "NULL"
    if bucket_expr:
        bucket_upper = f"UPPER(TRIM(CAST({bucket_expr} AS VARCHAR)))"
        bucket_fallback = f"""
            CASE
                WHEN {bucket_upper} LIKE '%CURRENT%' OR {bucket_upper} IN ('0', '0 DPD') THEN 'Current (0 DPD)'
                WHEN {bucket_upper} LIKE '%01-30%' OR {bucket_upper} LIKE '%1-30%' THEN 'DPD 1-30'
                WHEN {bucket_upper} LIKE '%31-60%' THEN 'DPD 31-60'
                WHEN {bucket_upper} LIKE '%61-90%' THEN 'DPD 61-90'
                WHEN {bucket_upper} LIKE '%90+%' OR {bucket_upper} LIKE '%91-180%' OR {bucket_upper} LIKE '%181+%' THEN 'DPD 90+'
                ELSE NULL
            END
        """

    if dpd_expr:
        return f"""
            CASE
                WHEN {dpd_expr} IS NULL THEN COALESCE({bucket_fallback}, 'Current (0 DPD)')
                WHEN {dpd_expr} <= 0 THEN 'Current (0 DPD)'
                WHEN {dpd_expr} <= 30 THEN 'DPD 1-30'
                WHEN {dpd_expr} <= 60 THEN 'DPD 31-60'
                WHEN {dpd_expr} <= 90 THEN 'DPD 61-90'
                ELSE 'DPD 90+'
            END
        """
    return f"COALESCE({bucket_fallback}, 'Current (0 DPD)')"


def _month_panel_source(
    con: duckdb.DuckDBPyConnection,
) -> str | None:
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "schedule_clean" in tables:
        columns = _table_columns(con, "schedule_clean")
        if {"loan_id", "due_date", "principal_outstanding", "dpd"}.issubset(columns):
            return "schedule_clean"

    if "collections_clean" in tables:
        columns = _table_columns(con, "collections_clean")
        if {"loan_id", "snapshot_date", "principal_outstanding", "dpd"}.issubset(columns):
            return "collections_clean"

    return None


def _month_panel_period_expr(table_alias: str, table_name: str) -> str:
    if table_name == "schedule_clean":
        return f"STRFTIME(DATE_TRUNC('month', {table_alias}.due_date), '%Y-%m')"
    return f"CAST({table_alias}.snapshot_date AS VARCHAR)"


def _month_panel_bucket_expr(table_alias: str) -> str:
    return _canonical_bucket_case(
        dpd_expr=f"{table_alias}.dpd",
        bucket_expr=f"{table_alias}.dpd_bucket",
    )


def _ordered_history_periods(con: duckdb.DuckDBPyConnection) -> list[str]:
    table_name = _month_panel_source(con)
    if not table_name:
        return []
    period_expr = _month_panel_period_expr("t", table_name)
    rows = con.execute(
        f"""
        SELECT DISTINCT {period_expr} AS period_key
        FROM {table_name} t
        WHERE {period_expr} IS NOT NULL
        ORDER BY 1
        """
    ).fetchall()
    return [row[0] for row in rows if row[0]]


def _quarter_end_period_key(period_key: str) -> str | None:
    normalized = _normalize_period_key(period_key)
    if not normalized:
        return None
    month_period = pd.Period(normalized, freq="M")
    return month_period.asfreq("Q").asfreq("M", how="end").strftime("%Y-%m")


def _previous_quarter_end_period_key(period_key: str) -> str | None:
    normalized = _normalize_period_key(period_key)
    if not normalized:
        return None
    month_period = pd.Period(normalized, freq="M")
    prev_quarter = month_period.asfreq("Q") - 1
    return prev_quarter.asfreq("M", how="end").strftime("%Y-%m")


# ---------------------------------------------------------------------------
# Metric 1 — Portfolio Summary (5 KPIs + MoM deltas)
# ---------------------------------------------------------------------------

def metric_1_portfolio_summary(
    con: duckdb.DuckDBPyConnection,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> PortfolioSummary:
    latest = _latest_snapshot(con)
    filt = _filter_clause(product_type, region, city)

    def _kpis(snap: str) -> dict:
        sql = f"""
            SELECT
                SUM(principal_outstanding)  / {_CR}   AS pos_cr,
                SUM(interest_outstanding)   / {_CR}   AS interest_cr,
                COUNT(DISTINCT loan_id)                AS n_loans,
                SUM(annual_interest_rate * principal_outstanding)
                    / NULLIF(SUM(principal_outstanding), 0)  AS warate,
                SUM(remaining_tenor_months * principal_outstanding)
                    / NULLIF(SUM(principal_outstanding), 0)  AS watenor
            FROM loans_clean
            WHERE is_active_loan = TRUE
              AND snapshot_date::DATE = '{snap}'::DATE
              {filt}
        """
        row = con.execute(sql).fetchone()
        return {
            "pos_cr":      round(row[0] or 0, 2),
            "interest_cr": round(row[1] or 0, 2),
            "n_loans":     int(row[2] or 0),
            "warate":      round(row[3] or 0, 2),
            "watenor":     round(row[4] or 0, 1),
        }

    cur = _kpis(latest)
    prior_snap = _prior_snapshot(con, latest)
    prv = _kpis(prior_snap) if prior_snap else None

    def _delta_abs(key): return round(cur[key] - prv[key], 2) if prv else None
    def _delta_pct(key): return round((cur[key] - prv[key]) / prv[key] * 100, 1) if prv and prv[key] else None

    return PortfolioSummary(
        snapshot_date=latest,
        principal_outstanding_cr=cur["pos_cr"],
        interest_outstanding_cr=cur["interest_cr"],
        n_active_loans=cur["n_loans"],
        weighted_avg_interest_rate_pct=cur["warate"],
        weighted_avg_tenor_months=cur["watenor"],
        pos_mom_abs=_delta_abs("pos_cr"),
        pos_mom_pct=_delta_pct("pos_cr"),
        interest_os_mom_abs=_delta_abs("interest_cr"),
        interest_os_mom_pct=_delta_pct("interest_cr"),
        n_loans_mom_abs=(cur["n_loans"] - prv["n_loans"]) if prv else None,
        n_loans_mom_pct=_delta_pct("n_loans"),
        warate_mom_abs=_delta_abs("warate"),
        watenor_mom_abs=_delta_abs("watenor"),
    )


# ---------------------------------------------------------------------------
# Metric 2 — POS by DPD Bucket
# ---------------------------------------------------------------------------

def metric_2_pos_by_dpd(
    con: duckdb.DuckDBPyConnection,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> POSByDPDBucket:
    latest = _latest_snapshot(con)
    filt = _filter_clause(product_type, region, city)

    sql = f"""
        SELECT dpd_bucket, SUM(principal_outstanding) / {_CR} AS pos_cr
        FROM loans_clean
        WHERE is_active_loan = TRUE AND snapshot_date::DATE = '{latest}'::DATE {filt}
        GROUP BY dpd_bucket
    """
    df = con.execute(sql).df()
    bucket_map = dict(zip(df["dpd_bucket"], df["pos_cr"]))
    pos_cr = [round(bucket_map.get(b, 0.0), 2) for b in DPD_BUCKET_ORDER]
    total = sum(pos_cr) or 1
    pos_pct = [round(v / total * 100, 2) for v in pos_cr]

    return POSByDPDBucket(
        snapshot_date=latest,
        buckets=DPD_BUCKET_ORDER,
        pos_cr=pos_cr,
        pos_pct=pos_pct,
    )


# ---------------------------------------------------------------------------
# Metric 3 — Collections Efficiency Time Series
# ---------------------------------------------------------------------------

def metric_3_collections_ts(
    con: duckdb.DuckDBPyConnection,
    granularity: str = "monthly",   # "monthly" | "quarterly"
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> CollectionsTimeSeries:
    loan_filt = _filter_clause(product_type, region, city, table_alias="l")

    # Check which tables are available
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    has_schedule = "schedule_clean" in tables
    schedule_columns = _table_columns(con, "schedule_clean") if has_schedule else set()
    has_collections = "collections_clean" in tables
    collection_columns = _table_columns(con, "collections_clean") if has_collections else set()

    if granularity == "quarterly":
        period_expr = "DATE_TRUNC('quarter', due_date)::VARCHAR"
        coll_period_expr = "DATE_TRUNC('quarter', CAST(actual_payment_date AS DATE))::VARCHAR"
    else:
        period_expr = "DATE_TRUNC('month', due_date)::VARCHAR"
        coll_period_expr = "DATE_TRUNC('month', CAST(actual_payment_date AS DATE))::VARCHAR"

    # EMI due by period
    emi_df = pd.DataFrame(columns=["period", "emi_due_cr"])
    if has_schedule and {"due_date", "emi_due", "loan_id"}.issubset(schedule_columns):
        sql_emi = f"""
            WITH loan_master AS (
                SELECT loan_id, MAX(product_type) AS product_type, MAX(region) AS region, MAX(city) AS city, MAX(CAST(is_active_loan AS INT)) AS is_active
                FROM loans_clean
                GROUP BY loan_id
            )
            SELECT {period_expr} AS period,
                   SUM(s.emi_due) / {_CR} AS emi_due_cr
            FROM schedule_clean s
            JOIN loan_master l ON s.loan_id = l.loan_id
            WHERE l.is_active = 1 {loan_filt}
              AND s.due_date IS NOT NULL
            GROUP BY 1 ORDER BY 1
        """
        emi_df = con.execute(sql_emi).df()

    # Amount collected by period
    coll_df = pd.DataFrame(columns=["period", "amount_collected_cr"])
    collection_source_table = None
    collection_source_columns: set[str] = set()
    if {"actual_payment_date", "loan_id"}.issubset(schedule_columns):
        collection_source_table = "schedule_clean"
        collection_source_columns = schedule_columns
    elif has_collections and {"actual_payment_date", "loan_id"}.issubset(collection_columns):
        collection_source_table = "collections_clean"
        collection_source_columns = collection_columns

    if collection_source_table:
        if {"principal_collected", "interest_collected"}.issubset(collection_source_columns):
            collected_expr = "COALESCE(c.principal_collected, 0) + COALESCE(c.interest_collected, 0)"
        elif "amount_collected" in collection_source_columns:
            collected_expr = "COALESCE(c.amount_collected, 0)"
        else:
            collected_expr = None

    if collection_source_table and collected_expr:
        sql_coll = f"""
            WITH loan_master AS (
                SELECT loan_id, MAX(product_type) AS product_type, MAX(region) AS region, MAX(city) AS city, MAX(CAST(is_active_loan AS INT)) AS is_active
                FROM loans_clean
                GROUP BY loan_id
            )
            SELECT {coll_period_expr} AS period,
                   SUM({collected_expr}) / {_CR} AS amount_collected_cr
            FROM {collection_source_table} c
            JOIN loan_master l ON c.loan_id = l.loan_id
            WHERE l.is_active = 1 {loan_filt}
              AND c.actual_payment_date IS NOT NULL
            GROUP BY 1 ORDER BY 1
        """
        coll_df = con.execute(sql_coll).df()

    # Merge on period
    merged = pd.merge(emi_df, coll_df, on="period", how="outer").fillna(0).sort_values("period")
    merged["efficiency_pct"] = (
        merged["amount_collected_cr"] / merged["emi_due_cr"].replace(0, float("nan")) * 100
    ).round(1).fillna(0)

    return CollectionsTimeSeries(
        periods=merged["period"].tolist(),
        emi_due_cr=merged["emi_due_cr"].round(2).tolist(),
        amount_collected_cr=merged["amount_collected_cr"].round(2).tolist(),
        efficiency_rate_pct=merged["efficiency_pct"].tolist(),
        granularity=granularity,
    )


# ---------------------------------------------------------------------------
# Metric 4 — Collections Efficiency by DPD Bucket
# ---------------------------------------------------------------------------

def metric_4_collections_by_dpd(
    con: duckdb.DuckDBPyConnection,
    selected_month: str,            # e.g. "2023-04"
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> CollectionsByDPDBucket:
    selected_month = _normalize_period_key(selected_month) or selected_month
    periods = _ordered_history_periods(con)
    if selected_month not in periods:
        return CollectionsByDPDBucket(
            selected_month=selected_month,
            buckets=DPD_BUCKET_ORDER,
            emi_due_cr=[0.0] * 5,
            amount_collected_cr=[0.0] * 5,
            efficiency_rate_pct=[0.0] * 5,
        )

    selected_index = periods.index(selected_month)
    prior_month = periods[selected_index - 1] if selected_index > 0 else None

    loan_filt = _filter_clause(product_type, region, city, table_alias="l")
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    has_schedule = "schedule_clean" in tables
    schedule_columns = _table_columns(con, "schedule_clean") if has_schedule else set()

    if (
        not prior_month
        or not has_schedule
        or not {"loan_id", "due_date", "emi_due", "dpd", "principal_outstanding"}.issubset(schedule_columns)
    ):
        return CollectionsByDPDBucket(
            selected_month=selected_month,
            buckets=DPD_BUCKET_ORDER,
            emi_due_cr=[0.0] * 5,
            amount_collected_cr=[0.0] * 5,
            efficiency_rate_pct=[0.0] * 5,
        )

    has_principal_collected = "principal_collected" in schedule_columns
    has_interest_collected = "interest_collected" in schedule_columns
    has_amount_collected = "amount_collected" in schedule_columns
    if has_principal_collected or has_interest_collected:
        principal_expr = (
            "COALESCE(s.principal_collected, 0)"
            if has_principal_collected
            else "0"
        )
        interest_expr = (
            "COALESCE(s.interest_collected, 0)"
            if has_interest_collected
            else "0"
        )
        collected_sum_expr = f"{principal_expr} + {interest_expr}"
    elif has_amount_collected:
        collected_sum_expr = "COALESCE(s.amount_collected, 0)"
    else:
        return CollectionsByDPDBucket(
            selected_month=selected_month,
            buckets=DPD_BUCKET_ORDER,
            emi_due_cr=[0.0] * 5,
            amount_collected_cr=[0.0] * 5,
            efficiency_rate_pct=[0.0] * 5,
        )

    start_bucket_expr = _canonical_bucket_case(dpd_expr="s_prev.dpd", bucket_expr="s_prev.dpd_bucket")

    sql = f"""
        WITH loan_master AS (
            SELECT
                loan_id,
                MAX(product_type) AS product_type,
                MAX(region) AS region,
                MAX(city) AS city
            FROM loans_clean
            GROUP BY loan_id
        ),
        starting_bucket AS (
            SELECT
                s_prev.loan_id,
                {start_bucket_expr} AS start_bucket
            FROM schedule_clean s_prev
            WHERE STRFTIME(DATE_TRUNC('month', s_prev.due_date), '%Y-%m') = '{prior_month}'
        ),
        current_month AS (
            SELECT
                s.loan_id,
                SUM(COALESCE(s.emi_due, 0)) AS emi_due,
                SUM(
                    CASE
                        WHEN s.actual_payment_date IS NOT NULL
                         AND STRFTIME(DATE_TRUNC('month', CAST(s.actual_payment_date AS DATE)), '%Y-%m') = '{selected_month}'
                        THEN {collected_sum_expr}
                        ELSE 0
                    END
                ) AS collected
            FROM schedule_clean s
            WHERE STRFTIME(DATE_TRUNC('month', s.due_date), '%Y-%m') = '{selected_month}'
            GROUP BY s.loan_id
        )
        SELECT
               sb.start_bucket,
               SUM(COALESCE(cm.emi_due, 0)) AS total_emi,
               SUM(COALESCE(cm.collected, 0)) AS total_collected
        FROM starting_bucket sb
        JOIN loan_master l ON sb.loan_id = l.loan_id
        LEFT JOIN current_month cm ON sb.loan_id = cm.loan_id
        WHERE 1=1 {loan_filt}
        GROUP BY sb.start_bucket
    """
    df = con.execute(sql).df()
    emi_map = {}
    collected_map = {}
    bucket_map = {}
    for _, row in df.iterrows():
        total_emi = float(row["total_emi"] or 0.0)
        total_collected = float(row["total_collected"] or 0.0)
        eff = (total_collected / total_emi * 100) if total_emi > 0 else 0.0
        emi_map[row["start_bucket"]] = round(total_emi / _CR, 2)
        collected_map[row["start_bucket"]] = round(total_collected / _CR, 2)
        bucket_map[row["start_bucket"]] = round(eff, 1)

    return CollectionsByDPDBucket(
        selected_month=selected_month,
        buckets=DPD_BUCKET_ORDER,
        emi_due_cr=[emi_map.get(b, 0.0) for b in DPD_BUCKET_ORDER],
        amount_collected_cr=[collected_map.get(b, 0.0) for b in DPD_BUCKET_ORDER],
        efficiency_rate_pct=[bucket_map.get(b, 0.0) for b in DPD_BUCKET_ORDER],
    )


def metric_4_collections_by_dpd_all_months(
    con: duckdb.DuckDBPyConnection,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> dict:
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "schedule_clean" not in tables:
        return {
            "available_months": [],
            "default_month": None,
            "series": {},
        }

    schedule_columns = _table_columns(con, "schedule_clean")
    if (
        not {"loan_id", "due_date", "emi_due", "dpd", "principal_outstanding"}.issubset(schedule_columns)
    ):
        return {
            "available_months": [],
            "default_month": None,
            "series": {},
        }

    ordered_months = _ordered_history_periods(con)
    candidate_months = ordered_months[1:]
    series = {}
    available_months = []
    for month in candidate_months:
        metric = dict(
            metric_4_collections_by_dpd(
                con,
                selected_month=month,
                product_type=product_type,
                region=region,
                city=city,
            )
        )
        if sum(metric.get("emi_due_cr", [])) > 0:
            available_months.append(month)
            series[month] = metric

    return {
        "available_months": available_months,
        "default_month": available_months[-1] if available_months else None,
        "series": series,
    }


def build_collections_time_series_base(
    con: duckdb.DuckDBPyConnection,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> pd.DataFrame:
    monthly = dict(
        metric_3_collections_ts(
            con,
            granularity="monthly",
            product_type=product_type,
            region=region,
            city=city,
        )
    )
    periods = monthly.get("periods", [])
    if not periods:
        return pd.DataFrame(
            columns=[
                "period",
                "emi_due_cr",
                "amount_collected_cr",
                "efficiency_rate_pct",
            ]
        )

    return pd.DataFrame(
        {
            "period": periods,
            "emi_due_cr": monthly.get("emi_due_cr", []),
            "amount_collected_cr": monthly.get("amount_collected_cr", []),
            "efficiency_rate_pct": monthly.get("efficiency_rate_pct", []),
        }
    )


def collections_time_series_from_base(
    collections_ts_base_df: pd.DataFrame,
    *,
    granularity: str,
) -> dict:
    if collections_ts_base_df.empty:
        return dict(
            CollectionsTimeSeries(
                periods=[],
                emi_due_cr=[],
                amount_collected_cr=[],
                efficiency_rate_pct=[],
                granularity=granularity,
            )
        )

    base_df = collections_ts_base_df.copy()
    base_df["period"] = pd.to_datetime(base_df["period"], errors="coerce")
    base_df = base_df.dropna(subset=["period"]).copy()
    if base_df.empty:
        return dict(
            CollectionsTimeSeries(
                periods=[],
                emi_due_cr=[],
                amount_collected_cr=[],
                efficiency_rate_pct=[],
                granularity=granularity,
            )
        )

    if granularity == "quarterly":
        base_df["group_period"] = base_df["period"].dt.to_period("Q").astype(str)
    else:
        base_df["group_period"] = base_df["period"].dt.strftime("%Y-%m")

    grouped = (
        base_df.groupby("group_period", as_index=False)[["emi_due_cr", "amount_collected_cr"]]
        .sum()
        .sort_values("group_period")
    )
    grouped["efficiency_rate_pct"] = (
        grouped["amount_collected_cr"]
        / grouped["emi_due_cr"].replace(0, float("nan"))
        * 100
    ).round(1).fillna(0.0)
    grouped["emi_due_cr"] = grouped["emi_due_cr"].round(2)
    grouped["amount_collected_cr"] = grouped["amount_collected_cr"].round(2)

    return dict(
        CollectionsTimeSeries(
            periods=grouped["group_period"].tolist(),
            emi_due_cr=grouped["emi_due_cr"].tolist(),
            amount_collected_cr=grouped["amount_collected_cr"].tolist(),
            efficiency_rate_pct=grouped["efficiency_rate_pct"].tolist(),
            granularity=granularity,
        )
    )


def build_collections_bucket_base(
    con: duckdb.DuckDBPyConnection,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> pd.DataFrame:
    all_months = metric_4_collections_by_dpd_all_months(
        con,
        product_type=product_type,
        region=region,
        city=city,
    )
    rows: list[dict] = []
    for month, payload in all_months.get("series", {}).items():
        buckets = payload.get("buckets", DPD_BUCKET_ORDER)
        for bucket, emi_due, collected, efficiency in zip(
            buckets,
            payload.get("emi_due_cr", []),
            payload.get("amount_collected_cr", []),
            payload.get("efficiency_rate_pct", []),
        ):
            rows.append(
                {
                    "selected_month": month,
                    "start_bucket": bucket,
                    "emi_due_cr": float(emi_due or 0.0),
                    "amount_collected_cr": float(collected or 0.0),
                    "efficiency_rate_pct": float(efficiency or 0.0),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "selected_month",
                "start_bucket",
                "emi_due_cr",
                "amount_collected_cr",
                "efficiency_rate_pct",
            ]
        )
    return pd.DataFrame(rows)


def metric_4_from_base(
    collections_bucket_base_df: pd.DataFrame,
    *,
    selected_month: str,
) -> dict:
    selected_month = _normalize_period_key(selected_month) or selected_month
    if collections_bucket_base_df.empty:
        return dict(
            CollectionsByDPDBucket(
                selected_month=selected_month,
                buckets=DPD_BUCKET_ORDER,
                emi_due_cr=[0.0] * 5,
                amount_collected_cr=[0.0] * 5,
                efficiency_rate_pct=[0.0] * 5,
            )
        )

    month_df = collections_bucket_base_df[
        collections_bucket_base_df["selected_month"].astype(str) == selected_month
    ].copy()
    if month_df.empty:
        return dict(
            CollectionsByDPDBucket(
                selected_month=selected_month,
                buckets=DPD_BUCKET_ORDER,
                emi_due_cr=[0.0] * 5,
                amount_collected_cr=[0.0] * 5,
                efficiency_rate_pct=[0.0] * 5,
            )
        )

    month_df = month_df.set_index("start_bucket")
    return dict(
        CollectionsByDPDBucket(
            selected_month=selected_month,
            buckets=DPD_BUCKET_ORDER,
            emi_due_cr=[
                round(float(month_df.loc[b, "emi_due_cr"]), 2) if b in month_df.index else 0.0
                for b in DPD_BUCKET_ORDER
            ],
            amount_collected_cr=[
                round(float(month_df.loc[b, "amount_collected_cr"]), 2) if b in month_df.index else 0.0
                for b in DPD_BUCKET_ORDER
            ],
            efficiency_rate_pct=[
                round(float(month_df.loc[b, "efficiency_rate_pct"]), 1) if b in month_df.index else 0.0
                for b in DPD_BUCKET_ORDER
            ],
        )
    )


def build_collections_display_views(
    collections_ts_base_df: pd.DataFrame,
    collections_bucket_base_df: pd.DataFrame,
    recent_months: int = 3,
) -> dict:
    available_months = (
        sorted(collections_bucket_base_df["selected_month"].astype(str).unique().tolist())
        if not collections_bucket_base_df.empty
        else []
    )
    recent_views = {
        month: metric_4_from_base(collections_bucket_base_df, selected_month=month)
        for month in available_months[-recent_months:]
    }
    return {
        "m3_monthly": collections_time_series_from_base(collections_ts_base_df, granularity="monthly"),
        "m3_quarterly": collections_time_series_from_base(collections_ts_base_df, granularity="quarterly"),
        "m4": {
            "available_months": available_months,
            "default_month": available_months[-1] if available_months else None,
            "recent_views": recent_views,
        },
    }


# ---------------------------------------------------------------------------
# Transition Matrix helpers (shared by M5–M8)
# ---------------------------------------------------------------------------

def _build_transition_df(
    con: duckdb.DuckDBPyConnection,
    start_snap: str,
    end_snap: str,
    filter_clause: str = "",
) -> pd.DataFrame:
    """Return a DataFrame with (loan_id, start_bucket, end_bucket, start_pos)."""
    history_table = _month_panel_source(con)
    if history_table:
        start_period_expr = _month_panel_period_expr("s", history_table)
        end_period_expr = _month_panel_period_expr("e", history_table)
        start_bucket_expr = _month_panel_bucket_expr("s")
        end_bucket_expr = _month_panel_bucket_expr("e")
        sql = f"""
            WITH loan_master AS (
                SELECT
                    loan_id,
                    MAX(product_type) AS product_type,
                    MAX(region) AS region,
                    MAX(city) AS city
                FROM loans_clean
                GROUP BY loan_id
            )
            SELECT
                s.loan_id AS loan_id,
                l.product_type,
                l.region,
                l.city,
                {start_bucket_expr} AS start_bucket,
                {end_bucket_expr} AS end_bucket,
                s.principal_outstanding AS start_pos
            FROM {history_table} s
            JOIN {history_table} e
              ON s.loan_id = e.loan_id
            JOIN loan_master l
              ON s.loan_id = l.loan_id
            WHERE {start_period_expr} = '{start_snap}'
              AND {end_period_expr} = '{end_snap}'
              AND COALESCE(s.principal_outstanding, 0) > 0
              {filter_clause}
        """
        return con.execute(sql).df()

    sql = f"""
        SELECT
            s.loan_id,
            s.product_type,
            s.region,
            s.city,
            s.dpd_bucket      AS start_bucket,
            e.dpd_bucket      AS end_bucket,
            s.principal_outstanding AS start_pos
        FROM loans_clean s
        JOIN loans_clean e ON s.loan_id = e.loan_id
        WHERE s.snapshot_date::DATE = '{start_snap}'::DATE
          AND e.snapshot_date::DATE = '{end_snap}'::DATE
          AND s.is_active_loan = TRUE
          {filter_clause}
    """
    return con.execute(sql).df()


def _pivot_matrix(
    df: pd.DataFrame,
    value_col: str,
    agg: str = "sum",
) -> pd.DataFrame:
    """Pivot transition df to 5×5; fill missing buckets with 0."""
    if df.empty:
        zero = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)
        return zero
    piv = df.pivot_table(
        index="start_bucket", columns="end_bucket",
        values=value_col, aggfunc=agg, fill_value=0,
    )
    # Ensure all 5 buckets present
    piv = piv.reindex(index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER, fill_value=0)
    return piv


def _matrix_to_result(
    piv: pd.DataFrame,
    start_label: str,
    end_label: str,
    matrix_type: str,
    window_type: str,
    averaging_window_months: int | None = None,
) -> TransitionMatrix:
    matrix = [[round(float(v), 2) for v in row] for row in piv.values]
    row_totals = [round(float(sum(row)), 2) for row in piv.values]
    col_totals = [round(float(piv[b].sum()), 2) for b in DPD_BUCKET_ORDER]
    return TransitionMatrix(
        start_label=start_label,
        end_label=end_label,
        buckets=DPD_BUCKET_ORDER,
        matrix=matrix,
        row_totals=row_totals,
        col_totals=col_totals,
        matrix_type=matrix_type,
        window_type=window_type,
        averaging_window_months=averaging_window_months,
    )


def _get_ordered_snapshots(con: duckdb.DuckDBPyConnection) -> list[str]:
    periods = _ordered_history_periods(con)
    if periods:
        return periods
    rows = con.execute(
        "SELECT DISTINCT STRFTIME(snapshot_date, '%Y-%m') FROM loans_clean ORDER BY 1"
    ).fetchall()
    return [r[0] for r in rows if r[0]]


def get_transition_snapshot_options(
    con: duckdb.DuckDBPyConnection,
) -> dict[str, list[str]]:
    """Return selectable end-snapshot options for monthly and quarterly views."""
    snaps = _get_ordered_snapshots(con)
    if len(snaps) < 2:
        return {"monthly": [], "quarterly": []}

    monthly = snaps[1:]
    quarterly = []
    for snap in snaps:
        if snap == _quarter_end_period_key(snap):
            prior_q_end = _previous_quarter_end_period_key(snap)
            if prior_q_end in snaps:
                quarterly.append(snap)

    return {
        "monthly": monthly,
        "quarterly": quarterly,
    }


# ---------------------------------------------------------------------------
# Metric 5 — POS Transition Matrix (INR Crore)
# Metric 6 — POS Transition Matrix (%)
# Metric 7 — Loan Count Transition Matrix (count)
# Metric 8 — Loan Count Transition Matrix (%)
# ---------------------------------------------------------------------------

def _single_transition_matrices(
    con: duckdb.DuckDBPyConnection,
    start_snap: str,
    end_snap: str,
    filt: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (pos_inr, pos_pct, count, count_pct) pivot DataFrames."""
    df = _build_transition_df(con, start_snap, end_snap, filt)

    # M5: POS INR
    df["start_pos_cr"] = df["start_pos"] / _CR
    pos_piv = _pivot_matrix(df, "start_pos_cr", agg="sum")

    # M6: POS %
    pos_pct_piv = pos_piv.div(pos_piv.sum(axis=1).replace(0, float("nan")), axis=0).fillna(0) * 100

    # M7: count
    df["_cnt"] = 1
    cnt_piv = _pivot_matrix(df, "_cnt", agg="count")

    # M8: count %
    cnt_pct_piv = cnt_piv.div(cnt_piv.sum(axis=1).replace(0, float("nan")), axis=0).fillna(0) * 100

    return pos_piv, pos_pct_piv, cnt_piv, cnt_pct_piv


def _compute_transition_matrices(
    con: duckdb.DuckDBPyConnection,
    window_type: str,
    selected_end: str,
    averaging_window_months: int = 1,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> tuple[TransitionMatrix, TransitionMatrix, TransitionMatrix, TransitionMatrix]:
    """
    Computes M5, M6, M7, M8 for a given window_type and end snapshot.
    window_type: "monthly" | "quarterly" | "n_month_avg"
    """
    selected_end = _normalize_period_key(selected_end) or selected_end
    filt = _filter_clause(product_type, region, city, table_alias="l")
    snaps = _get_ordered_snapshots(con)

    if len(snaps) < 2:
        empty = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)
        args = dict(start_label="N/A", end_label="N/A",
                    window_type=window_type, averaging_window_months=averaging_window_months)
        return (
            _matrix_to_result(empty, **args, matrix_type="pos_inr"),
            _matrix_to_result(empty, **args, matrix_type="pos_pct"),
            _matrix_to_result(empty, **args, matrix_type="count"),
            _matrix_to_result(empty, **args, matrix_type="count_pct"),
        )

    if window_type == "quarterly":
        prior_q_end = _previous_quarter_end_period_key(selected_end)
        if not prior_q_end or prior_q_end not in snaps:
            empty = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)
            args = dict(
                start_label="N/A",
                end_label=selected_end,
                window_type=window_type,
                averaging_window_months=averaging_window_months,
            )
            return (
                _matrix_to_result(empty, **args, matrix_type="pos_inr"),
                _matrix_to_result(empty, **args, matrix_type="pos_pct"),
                _matrix_to_result(empty, **args, matrix_type="count"),
                _matrix_to_result(empty, **args, matrix_type="count_pct"),
            )
        start_snap = prior_q_end
        pairs = [(start_snap, selected_end)]

    elif window_type == "n_month_avg":
        # Build N consecutive monthly pairs ending at selected_end
        end_idx = snaps.index(selected_end) if selected_end in snaps else len(snaps) - 1
        pairs = []
        for i in range(averaging_window_months):
            e_idx = end_idx - i
            s_idx = e_idx - 1
            if s_idx < 0:
                break
            pairs.append((snaps[s_idx], snaps[e_idx]))

    else:  # monthly
        end_idx = snaps.index(selected_end) if selected_end in snaps else len(snaps) - 1
        s_idx = max(0, end_idx - 1)
        pairs = [(snaps[s_idx], selected_end)]

    if not pairs:
        empty = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)
        args = dict(
            start_label="N/A",
            end_label=selected_end,
            window_type=window_type,
            averaging_window_months=averaging_window_months,
        )
        return (
            _matrix_to_result(empty, **args, matrix_type="pos_inr"),
            _matrix_to_result(empty, **args, matrix_type="pos_pct"),
            _matrix_to_result(empty, **args, matrix_type="count"),
            _matrix_to_result(empty, **args, matrix_type="count_pct"),
        )

    # Accumulate matrices over pairs
    n = len(pairs)
    pos_sum = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)
    pct_sum = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)
    cnt_sum = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)
    cpct_sum = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)

    for start, end in pairs:
        p5, p6, p7, p8 = _single_transition_matrices(con, start, end, filt)
        pos_sum  += p5
        pct_sum  += p6
        cnt_sum  += p7
        cpct_sum += p8

    if n > 1:
        pos_sum  /= n
        pct_sum  /= n
        cnt_sum  /= n
        cpct_sum /= n

    start_label = pairs[-1][0]
    end_label   = pairs[0][1]
    args = dict(start_label=start_label, end_label=end_label,
                window_type=window_type, averaging_window_months=averaging_window_months)

    return (
        _matrix_to_result(pos_sum,  **args, matrix_type="pos_inr"),
        _matrix_to_result(pct_sum,  **args, matrix_type="pos_pct"),
        _matrix_to_result(cnt_sum,  **args, matrix_type="count"),
        _matrix_to_result(cpct_sum, **args, matrix_type="count_pct"),
    )


def build_transition_base(
    con: duckdb.DuckDBPyConnection,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> pd.DataFrame:
    """
    Build a reusable transition artifact for Metrics 5-8.

    One row per aggregated bucket-pair transition. Includes:
      - all valid monthly consecutive transitions
      - all valid quarterly transitions (previous quarter-end -> selected quarter-end)
    """
    filt = _filter_clause(product_type, region, city, table_alias="l")
    snaps = _get_ordered_snapshots(con)
    if len(snaps) < 2:
        return pd.DataFrame(
            columns=[
                "window_type",
                "start_period",
                "end_period",
                "product_type",
                "region",
                "city",
                "start_bucket",
                "end_bucket",
                "start_pos_inr_sum",
                "loan_count",
            ]
        )

    monthly_pairs = [(snaps[i - 1], snaps[i]) for i in range(1, len(snaps))]
    quarterly_pairs = []
    for end_period in snaps:
        if end_period == _quarter_end_period_key(end_period):
            prior_q_end = _previous_quarter_end_period_key(end_period)
            if prior_q_end and prior_q_end in snaps:
                quarterly_pairs.append((prior_q_end, end_period))

    frames: list[pd.DataFrame] = []
    for window_type, pairs in [("monthly", monthly_pairs), ("quarterly", quarterly_pairs)]:
        for start_period, end_period in pairs:
            df = _build_transition_df(con, start_period, end_period, filt)
            if df.empty:
                continue
            df = df.copy()
            df["product_type"] = df["product_type"].fillna("__ALL__")
            df["region"] = df["region"].fillna("__ALL__")
            df["city"] = df["city"].fillna("__ALL__")
            df["window_type"] = window_type
            df["start_period"] = start_period
            df["end_period"] = end_period
            df["start_pos_inr"] = pd.to_numeric(df["start_pos"], errors="coerce").fillna(0.0)
            df["loan_count"] = 1
            aggregated = (
                df[
                    [
                        "window_type",
                        "start_period",
                        "end_period",
                        "product_type",
                        "region",
                        "city",
                        "start_bucket",
                        "end_bucket",
                        "start_pos_inr",
                        "loan_count",
                    ]
                ]
                .groupby(
                    [
                        "window_type",
                        "start_period",
                        "end_period",
                        "product_type",
                        "region",
                        "city",
                        "start_bucket",
                        "end_bucket",
                    ],
                    dropna=False,
                    as_index=False,
                )
                .agg(
                    start_pos_inr_sum=("start_pos_inr", "sum"),
                    loan_count=("loan_count", "sum"),
                )
            )
            frames.append(aggregated)

    if not frames:
        return pd.DataFrame(
            columns=[
                "window_type",
                "start_period",
                "end_period",
                "product_type",
                "region",
                "city",
                "start_bucket",
                "end_bucket",
                "start_pos_inr_sum",
                "loan_count",
            ]
        )

    return pd.concat(frames, ignore_index=True)


def transition_snapshot_options_from_base(
    transition_base_df: pd.DataFrame,
) -> dict[str, list[str]]:
    if transition_base_df.empty:
        return {"monthly": [], "quarterly": []}

    monthly = sorted(
        transition_base_df.loc[
            transition_base_df["window_type"] == "monthly", "end_period"
        ].dropna().astype(str).unique().tolist()
    )
    quarterly = sorted(
        transition_base_df.loc[
            transition_base_df["window_type"] == "quarterly", "end_period"
        ].dropna().astype(str).unique().tolist()
    )
    return {"monthly": monthly, "quarterly": quarterly}


def _empty_transition_results_from_base(
    window_type: str,
    averaging_window_months: int,
) -> tuple[dict, dict, dict, dict]:
    empty = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)
    args = dict(
        start_label="N/A",
        end_label="N/A",
        window_type=window_type,
        averaging_window_months=averaging_window_months,
    )
    return (
        dict(_matrix_to_result(empty / _CR, **args, matrix_type="pos_inr")),
        dict(_matrix_to_result(empty, **args, matrix_type="pos_pct")),
        dict(_matrix_to_result(empty, **args, matrix_type="count")),
        dict(_matrix_to_result(empty, **args, matrix_type="count_pct")),
    )


def transition_matrices_from_base(
    transition_base_df: pd.DataFrame,
    *,
    window_type: str,
    selected_end: str,
    averaging_window_months: int,
) -> tuple[dict, dict, dict, dict]:
    if transition_base_df.empty:
        return _empty_transition_results_from_base(window_type, averaging_window_months)

    base_df = transition_base_df.copy()
    base_df["start_period"] = base_df["start_period"].astype(str)
    base_df["end_period"] = base_df["end_period"].astype(str)

    if window_type == "quarterly":
        pair_frames = [
            base_df[
                (base_df["window_type"] == "quarterly")
                & (base_df["end_period"] == selected_end)
            ].copy()
        ]
    elif window_type == "n_month_avg":
        monthly_options = transition_snapshot_options_from_base(base_df)["monthly"]
        if selected_end not in monthly_options:
            return _empty_transition_results_from_base(window_type, averaging_window_months)
        end_idx = monthly_options.index(selected_end)
        periods = monthly_options[max(0, end_idx - averaging_window_months + 1): end_idx + 1]
        pair_frames = [
            base_df[
                (base_df["window_type"] == "monthly")
                & (base_df["end_period"] == period)
            ].copy()
            for period in periods
        ]
    else:
        pair_frames = [
            base_df[
                (base_df["window_type"] == "monthly")
                & (base_df["end_period"] == selected_end)
            ].copy()
        ]

    pair_frames = [df for df in pair_frames if not df.empty]
    if not pair_frames:
        return _empty_transition_results_from_base(window_type, averaging_window_months)

    pos_sum = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)
    cnt_sum = pd.DataFrame(0.0, index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER)

    for pair_df in pair_frames:
        pos_piv = pair_df.pivot_table(
            index="start_bucket",
            columns="end_bucket",
            values="start_pos_inr_sum",
            aggfunc="sum",
            fill_value=0.0,
        ).reindex(index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER, fill_value=0.0)
        cnt_piv = pair_df.pivot_table(
            index="start_bucket",
            columns="end_bucket",
            values="loan_count",
            aggfunc="sum",
            fill_value=0.0,
        ).reindex(index=DPD_BUCKET_ORDER, columns=DPD_BUCKET_ORDER, fill_value=0.0)
        pos_sum += pos_piv
        cnt_sum += cnt_piv

    if len(pair_frames) > 1:
        pos_sum /= len(pair_frames)
        cnt_sum /= len(pair_frames)

    pos_pct = pos_sum.div(pos_sum.sum(axis=1).replace(0, float("nan")), axis=0).fillna(0.0) * 100
    cnt_pct = cnt_sum.div(cnt_sum.sum(axis=1).replace(0, float("nan")), axis=0).fillna(0.0) * 100

    start_label = pair_frames[-1]["start_period"].iloc[0]
    end_label = pair_frames[0]["end_period"].iloc[0]
    args = dict(
        start_label=start_label,
        end_label=end_label,
        window_type=window_type,
        averaging_window_months=averaging_window_months,
    )
    return (
        dict(_matrix_to_result(pos_sum / _CR, **args, matrix_type="pos_inr")),
        dict(_matrix_to_result(pos_pct, **args, matrix_type="pos_pct")),
        dict(_matrix_to_result(cnt_sum, **args, matrix_type="count")),
        dict(_matrix_to_result(cnt_pct, **args, matrix_type="count_pct")),
    )


def build_transition_display_views(
    transition_base_df: pd.DataFrame,
    recent_months: int = 3,
    recent_quarters: int = 2,
    averaging_windows: tuple[int, ...] = (3,),
) -> dict:
    options = transition_snapshot_options_from_base(transition_base_df)
    monthly_options = options["monthly"]
    quarterly_options = options["quarterly"]

    views: dict[str, dict] = {
        "monthly": {},
        "quarterly": {},
        "n_month_avg": {},
    }

    for period in monthly_options[-recent_months:]:
        m5, m6, m7, m8 = transition_matrices_from_base(
            transition_base_df,
            window_type="monthly",
            selected_end=period,
            averaging_window_months=1,
        )
        views["monthly"][period] = {"m5": m5, "m6": m6, "m7": m7, "m8": m8}

    for period in quarterly_options[-recent_quarters:]:
        m5, m6, m7, m8 = transition_matrices_from_base(
            transition_base_df,
            window_type="quarterly",
            selected_end=period,
            averaging_window_months=1,
        )
        views["quarterly"][period] = {"m5": m5, "m6": m6, "m7": m7, "m8": m8}

    for window in averaging_windows:
        if len(monthly_options) >= window:
            period = monthly_options[-1]
            m5, m6, m7, m8 = transition_matrices_from_base(
                transition_base_df,
                window_type="n_month_avg",
                selected_end=period,
                averaging_window_months=window,
            )
            views["n_month_avg"][f"{window}_{period}"] = {
                "m5": m5,
                "m6": m6,
                "m7": m7,
                "m8": m8,
            }

    return {
        "available_monthly_periods": monthly_options,
        "available_quarterly_periods": quarterly_options,
        "recent_views": views,
    }


def metric_5_to_8_transition(
    con: duckdb.DuckDBPyConnection,
    window_type: str = "monthly",
    selected_end: str | None = None,
    averaging_window_months: int = 1,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
) -> tuple[TransitionMatrix, TransitionMatrix, TransitionMatrix, TransitionMatrix]:
    if not selected_end:
        selected_end = _latest_snapshot(con)
    return _compute_transition_matrices(
        con, window_type, selected_end, averaging_window_months,
        product_type, region, city,
    )


# ---------------------------------------------------------------------------
# Metric 9 — Principal Repayment Rate by Cohort
# ---------------------------------------------------------------------------

def metric_9_cohort_repayment(
    con: duckdb.DuckDBPyConnection,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
    has_schedule: bool = False,
) -> CohortRepaymentRate:
    filt = _filter_clause(product_type, region, city)
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    has_schedule_table = has_schedule and "schedule_clean" in tables
    schedule_columns = _table_columns(con, "schedule_clean") if has_schedule_table else set()
    has_coll = "collections_clean" in tables
    collection_columns = _table_columns(con, "collections_clean") if has_coll else set()

    # 9.1 — Total disbursed by cohort
    sql_disb = f"""
        WITH loan_master AS (
            SELECT loan_id, MAX(cohort_month) AS cohort_month, MAX(principal_disbursed) AS principal_disbursed
            FROM loans_clean
            WHERE cohort_month IS NOT NULL {filt}
            GROUP BY loan_id
        )
        SELECT cohort_month, SUM(principal_disbursed) AS total_disbursed
        FROM loan_master
        GROUP BY cohort_month ORDER BY cohort_month
    """
    disb_df = con.execute(sql_disb).df()

    if (
        disb_df.empty
    ):
        return CohortRepaymentRate(
            cohorts=[], mob_axis=[], repayment_rates={},
            target_curve=None, has_target_curve=False,
        )

    payment_df = pd.DataFrame(columns=["cohort_month", "mob", "principal_collected"])
    if {"loan_id", "actual_payment_date", "principal_collected"}.issubset(schedule_columns):
        sql_payments = f"""
            WITH loan_master AS (
                SELECT loan_id, MAX(cohort_month) AS cohort_month
                FROM loans_clean
                WHERE cohort_month IS NOT NULL {filt}
                GROUP BY loan_id
            )
            SELECT
                l.cohort_month,
                DATE_DIFF(
                    'month',
                    STRPTIME(l.cohort_month, '%Y-%m'),
                    DATE_TRUNC('month', CAST(s.actual_payment_date AS DATE))
                ) AS mob,
                SUM(COALESCE(s.principal_collected, 0)) AS principal_collected
            FROM schedule_clean s
            JOIN loan_master l ON s.loan_id = l.loan_id
            WHERE s.actual_payment_date IS NOT NULL
            GROUP BY l.cohort_month, mob
            ORDER BY l.cohort_month, mob
        """
        payment_df = con.execute(sql_payments).df()
    elif has_coll and {"loan_id", "actual_payment_date", "principal_collected"}.issubset(collection_columns):
        sql_payments = f"""
            WITH loan_master AS (
                SELECT loan_id, MAX(cohort_month) AS cohort_month
                FROM loans_clean
                WHERE cohort_month IS NOT NULL {filt}
                GROUP BY loan_id
            )
            SELECT
                l.cohort_month,
                DATE_DIFF(
                    'month',
                    STRPTIME(l.cohort_month, '%Y-%m'),
                    DATE_TRUNC('month', CAST(c.actual_payment_date AS DATE))
                ) AS mob,
                SUM(COALESCE(c.principal_collected, 0)) AS principal_collected
            FROM collections_clean c
            JOIN loan_master l ON c.loan_id = l.loan_id
            WHERE c.actual_payment_date IS NOT NULL
            GROUP BY l.cohort_month, mob
            ORDER BY l.cohort_month, mob
        """
        payment_df = con.execute(sql_payments).df()

    if payment_df.empty:
        return CohortRepaymentRate(
            cohorts=[], mob_axis=[], repayment_rates={},
            target_curve=None, has_target_curve=False,
        )

    payment_df = payment_df[payment_df["mob"] >= 1].copy()
    if payment_df.empty:
        return CohortRepaymentRate(
            cohorts=[], mob_axis=[], repayment_rates={},
            target_curve=None, has_target_curve=False,
        )

    # Merge disbursed totals
    merged = payment_df.merge(disb_df, on="cohort_month", how="left")

    # Cumulative sum per cohort
    merged = merged.sort_values(["cohort_month", "mob"])
    merged["cumulative_collected"] = merged.groupby("cohort_month")["principal_collected"].cumsum()
    merged["repayment_rate"] = (
        merged["cumulative_collected"] / merged["total_disbursed"] * 100
    ).round(2)

    cohorts = sorted(merged["cohort_month"].unique().tolist())
    max_mob = int(merged["mob"].max()) if not merged.empty else 0
    mob_axis = list(range(1, max_mob + 1))

    repayment_rates: dict[str, list[float]] = {}
    for cohort in cohorts:
        c_df = merged[merged["cohort_month"] == cohort].set_index("mob")
        rates = []
        for m in mob_axis:
            if m in c_df.index:
                rates.append(round(float(c_df.loc[m, "repayment_rate"]), 2))
            else:
                rates.append(None)   # type: ignore[arg-type]
        repayment_rates[cohort] = rates

    # 9.3 — Target curve (medium dataset: from schedule_clean)
    target_curve = None
    if has_schedule_table and "principal_component_scheduled" in schedule_columns:
        sql_target = f"""
            WITH loan_master AS (
                SELECT loan_id, MAX(cohort_month) AS cohort_month, MAX(principal_disbursed) AS principal_disbursed
                FROM loans_clean
                WHERE cohort_month IS NOT NULL {filt}
                GROUP BY loan_id
            )
            SELECT
                DATE_DIFF('month',
                    STRPTIME(l.cohort_month, '%Y-%m'),
                    DATE_TRUNC('month', s.due_date)
                ) AS mob,
                SUM(COALESCE(s.principal_component_scheduled, 0))
                    / NULLIF((SELECT SUM(principal_disbursed) FROM loan_master), 0) * 100
                    AS scheduled_rate
            FROM schedule_clean s
            JOIN loan_master l ON s.loan_id = l.loan_id
            WHERE s.due_date IS NOT NULL
            GROUP BY mob ORDER BY mob
        """
        try:
            t_df = con.execute(sql_target).df()
            t_df = t_df[t_df["mob"] >= 1].copy()
            t_map = dict(zip(t_df["mob"], t_df["scheduled_rate"].cumsum()))
            target_curve = [round(float(t_map.get(m, 0)), 2) for m in mob_axis]
        except Exception:
            target_curve = None

    return CohortRepaymentRate(
        cohorts=cohorts,
        mob_axis=mob_axis,
        repayment_rates=repayment_rates,
        target_curve=target_curve,
        has_target_curve=target_curve is not None,
    )


def build_cohort_repayment_base(
    con: duckdb.DuckDBPyConnection,
    product_type: str | None = None,
    region: str | None = None,
    city: str | None = None,
    has_schedule: bool = False,
) -> pd.DataFrame:
    metric = dict(
        metric_9_cohort_repayment(
            con,
            product_type=product_type,
            region=region,
            city=city,
            has_schedule=has_schedule,
        )
    )
    cohorts = metric.get("cohorts", [])
    mob_axis = metric.get("mob_axis", [])
    repayment_rates = metric.get("repayment_rates", {})
    target_curve = metric.get("target_curve") or []
    has_target_curve_flag = bool(metric.get("has_target_curve"))

    rows: list[dict] = []
    for cohort in cohorts:
        rates = repayment_rates.get(cohort, [])
        for idx, mob in enumerate(mob_axis):
            rows.append(
                {
                    "cohort_month": cohort,
                    "mob": int(mob),
                    "repayment_rate_pct": (
                        None if idx >= len(rates) or rates[idx] is None else float(rates[idx])
                    ),
                    "target_repayment_rate_pct": (
                        None if not has_target_curve_flag or idx >= len(target_curve) else float(target_curve[idx])
                    ),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "cohort_month",
                "mob",
                "repayment_rate_pct",
                "target_repayment_rate_pct",
            ]
        )
    return pd.DataFrame(rows)


def cohort_repayment_from_base(
    cohort_base_df: pd.DataFrame,
) -> dict:
    if cohort_base_df.empty:
        return dict(
            CohortRepaymentRate(
                cohorts=[],
                mob_axis=[],
                repayment_rates={},
                target_curve=None,
                has_target_curve=False,
            )
        )

    base_df = cohort_base_df.copy()
    base_df["cohort_month"] = base_df["cohort_month"].astype(str)
    base_df["mob"] = pd.to_numeric(base_df["mob"], errors="coerce")
    base_df = base_df.dropna(subset=["mob"]).copy()
    if base_df.empty:
        return dict(
            CohortRepaymentRate(
                cohorts=[],
                mob_axis=[],
                repayment_rates={},
                target_curve=None,
                has_target_curve=False,
            )
        )

    base_df["mob"] = base_df["mob"].astype(int)
    cohorts = sorted(base_df["cohort_month"].dropna().unique().tolist())
    mob_axis = sorted(base_df["mob"].unique().tolist())

    repayment_rates: dict[str, list[float | None]] = {}
    for cohort in cohorts:
        c_df = base_df[base_df["cohort_month"] == cohort].set_index("mob")
        rates: list[float | None] = []
        for mob in mob_axis:
            if mob in c_df.index:
                value = c_df.loc[mob, "repayment_rate_pct"]
                rates.append(None if pd.isna(value) else round(float(value), 2))
            else:
                rates.append(None)
        repayment_rates[cohort] = rates

    has_target_curve = bool(
        "target_repayment_rate_pct" in base_df.columns
        and base_df["target_repayment_rate_pct"].notna().any()
    )
    target_curve = None
    if has_target_curve:
        target_map = (
            base_df.dropna(subset=["target_repayment_rate_pct"])
            .drop_duplicates(subset=["mob"])
            .set_index("mob")["target_repayment_rate_pct"]
            .to_dict()
        )
        target_curve = [round(float(target_map.get(mob, 0.0)), 2) for mob in mob_axis]

    return dict(
        CohortRepaymentRate(
            cohorts=cohorts,
            mob_axis=mob_axis,
            repayment_rates=repayment_rates,
            target_curve=target_curve,
            has_target_curve=has_target_curve,
        )
    )


def build_cohort_display_view(
    cohort_base_df: pd.DataFrame,
) -> dict:
    return cohort_repayment_from_base(cohort_base_df)
