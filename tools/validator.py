"""
Data validation and derived-field computation tool.

Responsibilities:
  1. Referential integrity checks across tables.
  2. Temporal consistency checks on date columns.
  3. Completeness checks on required canonical fields for active loans.
  4. Range checks on numeric fields.
  5. Duplicate detection on (loan_id, snapshot_date).
  6. Compute all derived canonical fields:
       is_active_loan, dpd_bucket, remaining_tenor_months,
       interest_outstanding, amount_collected, cohort_month, mob.
  7. Register cleaned tables back into DuckDB.

Entry point used by the Data Validation Agent:
    report = run_validation(con, table_registry, dataset_type)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from canonical.model import dpd_to_bucket, DPD_BUCKET_ORDER

from canonical.model import dpd_to_bucket, DPD_BUCKET_ORDER

# Status codes used to categorise findings
ACTIVE_LOAN_STATUSES_CLOSED = {
    "closed", "foreclosed", "written_off", "written off",
    "pre-closed", "pre_closed", "npa written off",
}


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)      # blocking issues
    warnings: list[str] = field(default_factory=list)    # non-blocking issues
    info: list[str] = field(default_factory=list)        # stats / assumptions
    # Summary stats after validation
    total_loans: int = 0
    active_loans: int = 0
    snapshot_dates: list[str] = field(default_factory=list)
    latest_snapshot: str = ""

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "errors": self.errors,
            "warnings": self.warnings,
            "info": self.info,
            "total_loans": self.total_loans,
            "active_loans": self.active_loans,
            "snapshot_dates": self.snapshot_dates,
            "latest_snapshot": self.latest_snapshot,
        }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_validation(
    con: duckdb.DuckDBPyConnection,
    table_registry: dict[str, str],   # {file_stem: duckdb_table_name}
) -> ValidationReport:
    """
    Run all validation checks on the registered DuckDB tables.
    Computes derived fields and re-registers cleaned tables.
    Returns a ValidationReport.
    """
    report = ValidationReport()

    # --- Identify which tables hold which data domains ---
    used_tables: set[str] = set()

    loan_table = _find_table(
        table_registry,
        primary_keywords=["loan_facilit", "facilit", "loan"],
        exclude=used_tables,
    )
    if loan_table:
        used_tables.add(loan_table)

    borrower_table = _find_table(
        table_registry,
        primary_keywords=["borrower", "client", "customer"],
        exclude=used_tables,
    )
    if borrower_table:
        used_tables.add(borrower_table)

    schedule_table = _find_table(
        table_registry,
        primary_keywords=["payment_schedule", "schedule"],
        secondary_keywords=["transaction"],
        exclude=used_tables,
    )
    if schedule_table:
        used_tables.add(schedule_table)

    collections_table = _find_table(
        table_registry,
        primary_keywords=["collection", "collections"],
        secondary_keywords=["transaction", "payment"],
        exclude=used_tables,
    )
    if collections_table:
        used_tables.add(collections_table)

    collateral_table = _find_table(
        table_registry,
        primary_keywords=["collateral", "security"],
        exclude=used_tables,
    )

    if not loan_table:
        report.errors.append("Could not identify a loan master table in uploaded files.")
        return report

    report.info.append(f"Loan table: {loan_table}")
    if borrower_table:
        report.info.append(f"Borrower table: {borrower_table}")
    if schedule_table:
        report.info.append(f"Schedule table: {schedule_table}")
    if collections_table:
        report.info.append(f"Collections/transactions table: {collections_table}")
    if collateral_table:
        report.info.append(f"Collateral table: {collateral_table}")

    # --- Load main loan DataFrame ---
    loan_df = con.execute(f"SELECT * FROM {loan_table}").df()

    # --- Merge Borrower details if available ---
    if borrower_table:
        b_df = con.execute(f"SELECT * FROM {borrower_table}").df()
        if "borrower_id" in loan_df.columns and "borrower_id" in b_df.columns:
            cols_to_use = b_df.columns.difference(loan_df.columns).tolist() + ["borrower_id"]
            loan_df = loan_df.merge(b_df[cols_to_use], on="borrower_id", how="left")

    # --- Merge Collateral details if available ---
    if collateral_table:
        c_df = con.execute(f"SELECT * FROM {collateral_table}").df()
        if "loan_id" in loan_df.columns and "loan_id" in c_df.columns:
            cols_to_use = c_df.columns.difference(loan_df.columns).tolist() + ["loan_id"]
            loan_df = loan_df.merge(c_df[cols_to_use], on="loan_id", how="left")
        elif "collateral_id" in loan_df.columns and "collateral_id" in c_df.columns:
            cols_to_use = c_df.columns.difference(loan_df.columns).tolist() + ["collateral_id"]
            loan_df = loan_df.merge(c_df[cols_to_use], on="collateral_id", how="left")

    # --- 1. Snapshot date normalisation ---
    loan_df, snapped = _normalise_snapshot_date(loan_df, report)

    # --- 2. Date parsing ---
    loan_df = _parse_dates(loan_df, ["snapshot_date", "disbursement_date", "maturity_date"], report)

    # --- 3. Completeness check ---
    _check_completeness(loan_df, report)

    # --- 4. Range checks ---
    _check_ranges(loan_df, report)

    # --- 5. Duplicate detection ---
    _check_duplicates(loan_df, report)

    # --- 6. Compute derived fields on loan_df ---
    loan_df = _compute_derived_fields(loan_df, report)

    # --- 7. Referential integrity (if schedule/collections present) ---
    coll_df = None
    sched_df = None

    if collections_table:
        coll_df = con.execute(f"SELECT * FROM {collections_table}").df()
        coll_df = _parse_dates(coll_df, ["actual_payment_date"], report)
        _check_referential_integrity(loan_df, coll_df, "collections", report)
        _check_temporal_consistency(loan_df, coll_df, report)
        # Compute amount_collected if missing
        coll_df = _compute_amount_collected(coll_df, report)

    if schedule_table:
        sched_df = con.execute(f"SELECT * FROM {schedule_table}").df()
        sched_df = _parse_dates(sched_df, ["due_date"], report)
        _check_referential_integrity(loan_df, sched_df, "schedule", report)

    # --- 8. Compute interest_outstanding if not present ---
    if "interest_outstanding" not in loan_df.columns or loan_df["interest_outstanding"].isna().all():
        loan_df = _compute_interest_outstanding(loan_df, sched_df, coll_df, report)

    # --- 9. Summary stats ---
    report.total_loans = loan_df["loan_id"].nunique()
    report.active_loans = int(loan_df[loan_df["is_active_loan"]]["loan_id"].nunique())
    if "snapshot_date" in loan_df.columns:
        snapshot_dates = sorted(
            loan_df["snapshot_date"].dropna().unique().astype(str).tolist()
        )
    else:
        snapshot_dates = []
        report.warnings.append(
            "snapshot_date column is absent — snapshot-level metrics will be unavailable."
        )
    report.snapshot_dates = snapshot_dates
    report.latest_snapshot = snapshot_dates[-1] if snapshot_dates else ""
    report.info.append(
        f"Total unique loans: {report.total_loans:,} | "
        f"Active: {report.active_loans:,} | "
        f"Snapshots: {len(snapshot_dates)}"
    )

    # --- 10. Persist cleaned tables into DuckDB for downstream sessions/UI ---
    _persist_clean_table(con, "loans_clean", loan_df)
    if coll_df is not None:
        _persist_clean_table(con, "collections_clean", coll_df)
    if sched_df is not None:
        _persist_clean_table(con, "schedule_clean", sched_df)

    return report


# ---------------------------------------------------------------------------
# Table identification
# ---------------------------------------------------------------------------

def _find_table(
    registry: dict[str, str],
    primary_keywords: list[str],
    secondary_keywords: list[str] | None = None,
    exclude: set[str] | None = None,
) -> str | None:
    exclude = exclude or set()
    secondary_keywords = secondary_keywords or []

    best_table: str | None = None
    best_score = -1

    for stem, tname in registry.items():
        if tname in exclude:
            continue

        stem_l = stem.lower()
        score = 0

        for kw in primary_keywords:
            if kw in stem_l:
                score += 10 if stem_l == kw else 5

        for kw in secondary_keywords:
            if kw in stem_l:
                score += 1

        if score > best_score:
            best_score = score
            best_table = tname

    return best_table if best_score > 0 else None


def _persist_clean_table(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    df: pd.DataFrame,
) -> None:
    """
    Materialise a cleaned pandas DataFrame as a real DuckDB table.

    `con.register(...)` creates a connection-local view only, which disappears
    when the pipeline connection closes. The interactive dashboard opens a new
    DuckDB connection later, so these cleaned tables must be persisted.
    """
    temp_view = f"__tmp_{table_name}"
    con.register(temp_view, df)
    try:
        con.execute(f"DROP TABLE IF EXISTS {table_name}")
        con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM {temp_view}")
    finally:
        con.unregister(temp_view)


# Known aliases for snapshot_date across different loan tape formats
_SNAPSHOT_ALIASES = [
    "snapshot_date",
    "observation_month",
    "reporting_date",
    "report_date",
    "as_of_date",
    "reference_date",
    "ref_date",
    "valuation_date",
    "cut_off_date",
    "cutoff_date",
    "period",
    "month",
]


def _normalise_snapshot_date(
    df: pd.DataFrame,
    report: ValidationReport,
) -> tuple[pd.DataFrame, bool]:
    """
    Ensure 'snapshot_date' is present by:
      1. Using it directly if already named 'snapshot_date'.
      2. Renaming the first matching alias column (_SNAPSHOT_ALIASES).
      3. Converting YYYY-MM values to month-end.
    """
    # Step 1: find the source column
    source_col: str | None = None
    for alias in _SNAPSHOT_ALIASES:
        if alias in df.columns:
            source_col = alias
            break

    if source_col is None:
        report.errors.append(
            "Could not find a snapshot / observation date column. "
            f"Looked for: {', '.join(_SNAPSHOT_ALIASES)}. "
            "Ensure the CSV contains one of these columns, or that the "
            "schema mapper mapped it to 'snapshot_date'."
        )
        return df, False

    # Step 2: rename alias → canonical name
    if source_col != "snapshot_date":
        report.warnings.append(
            f"Column '{source_col}' was renamed to 'snapshot_date' "
            "(no column already named 'snapshot_date' was found)."
        )
        df = df.copy()
        df = df.rename(columns={source_col: "snapshot_date"})

    # Step 3: detect and convert YYYY-MM format
    sample = (
        df["snapshot_date"].dropna().iloc[0]
        if not df["snapshot_date"].dropna().empty
        else None
    )
    if sample is None:
        return df, False

    sample_str = str(sample).strip()
    if len(sample_str) == 7 and sample_str[4] == "-":
        df = df.copy()
        df["snapshot_date"] = (
            pd.to_datetime(df["snapshot_date"].astype(str), format="%Y-%m")
            + pd.offsets.MonthEnd(0)
        )
        report.warnings.append(
            "\u26a0\ufe0f  ASSUMPTION: snapshot_date was in YYYY-MM format. "
            "Treated as the last calendar day of each month "
            "(e.g. 2023-04 \u2192 2023-04-30). "
            "This assumption is documented in README.md."
        )
        return df, True

    return df, False



# ---------------------------------------------------------------------------
# 2. Date parsing
# ---------------------------------------------------------------------------

def _parse_dates(
    df: pd.DataFrame,
    cols: list[str],
    report: ValidationReport,
) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            continue
        try:
            df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=False)
            n_invalid = df[col].isna().sum()
            if n_invalid > 0:
                report.warnings.append(
                    f"{col}: {n_invalid:,} values could not be parsed as dates and were set to NaT."
                )
        except Exception as e:
            report.warnings.append(f"Could not parse {col} as dates: {e}")
    return df


# ---------------------------------------------------------------------------
# 3. Completeness checks
# ---------------------------------------------------------------------------

_REQUIRED_IN_LOAN_TABLE = [
    "loan_id", "snapshot_date", "loan_status",
    "disbursement_date", "maturity_date",
    "annual_interest_rate", "principal_disbursed",
    "principal_outstanding", "dpd",
]


def _check_completeness(df: pd.DataFrame, report: ValidationReport) -> None:
    for col in _REQUIRED_IN_LOAN_TABLE:
        if col not in df.columns:
            report.errors.append(f"Required column '{col}' missing from loan table.")
        else:
            n_null = df[col].isna().sum()
            pct = n_null / len(df) * 100 if len(df) else 0
            if n_null > 0:
                level = "errors" if pct > 5 else "warnings"
                getattr(report, level).append(
                    f"{col}: {n_null:,} null values ({pct:.1f}%)."
                )


# ---------------------------------------------------------------------------
# 4. Range checks
# ---------------------------------------------------------------------------

def _check_ranges(df: pd.DataFrame, report: ValidationReport) -> None:
    checks = [
        ("principal_outstanding", 0, None),
        ("principal_disbursed",   0, None),
        ("dpd",                   0, None),
        ("annual_interest_rate",  0, 100),
    ]
    for col, lo, hi in checks:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if lo is not None:
            n = (series < lo).sum()
            if n > 0:
                report.warnings.append(f"{col}: {n:,} values below {lo} (expected ≥ {lo}).")
        if hi is not None:
            n = (series > hi).sum()
            if n > 0:
                report.warnings.append(
                    f"{col}: {n:,} values above {hi} — investigate (may be data quality issue)."
                )


# ---------------------------------------------------------------------------
# 5. Duplicate detection
# ---------------------------------------------------------------------------

def _check_duplicates(df: pd.DataFrame, report: ValidationReport) -> None:
    key_cols = [c for c in ["loan_id", "snapshot_date"] if c in df.columns]
    if len(key_cols) < 2:
        return
    n_dups = df.duplicated(subset=key_cols, keep=False).sum()
    if n_dups > 0:
        report.warnings.append(
            f"{n_dups:,} duplicate (loan_id, snapshot_date) rows detected. "
            "Keeping first occurrence."
        )
        df.drop_duplicates(subset=key_cols, keep="first", inplace=True)


# ---------------------------------------------------------------------------
# 6. Derived fields
# ---------------------------------------------------------------------------

def _compute_derived_fields(df: pd.DataFrame, report: ValidationReport) -> pd.DataFrame:
    df = df.copy()

    # is_active_loan
    if "loan_status" in df.columns:
        df["is_active_loan"] = ~df["loan_status"].str.lower().str.strip().isin(
            ACTIVE_LOAN_STATUSES_CLOSED
        )
        # Also mark as inactive if POS is 0 or negative
        if "principal_outstanding" in df.columns:
            pos = pd.to_numeric(df["principal_outstanding"], errors="coerce").fillna(0)
            df["is_active_loan"] = df["is_active_loan"] & (pos > 0)
    else:
        df["is_active_loan"] = True
        report.warnings.append("loan_status not found; all loans assumed active.")

    # dpd_bucket
    if "dpd" in df.columns:
        dpd_num = pd.to_numeric(df["dpd"], errors="coerce").fillna(0).astype(int)
        df["dpd_bucket"] = dpd_num.map(dpd_to_bucket)
    else:
        df["dpd_bucket"] = "Current (0 DPD)"
        report.warnings.append("dpd not found; all loans assigned 'Current (0 DPD)' bucket.")

    # remaining_tenor_months
    if "maturity_date" in df.columns and "snapshot_date" in df.columns:
        delta_days = (
            pd.to_datetime(df["maturity_date"]) - pd.to_datetime(df["snapshot_date"])
        ).dt.days
        df["remaining_tenor_months"] = (delta_days / 30.44).clip(lower=0).round(1)
    else:
        df["remaining_tenor_months"] = 0.0
        report.warnings.append("maturity_date or snapshot_date missing; remaining_tenor_months set to 0.")

    # cohort_month  (Period YYYY-MM)
    if "disbursement_date" in df.columns:
        df["cohort_month"] = pd.to_datetime(df["disbursement_date"]).dt.to_period("M").astype(str)
    else:
        df["cohort_month"] = None
        report.warnings.append("disbursement_date missing; cohort_month cannot be derived.")

    report.info.append("Derived fields computed: is_active_loan, dpd_bucket, remaining_tenor_months, cohort_month.")
    return df


# ---------------------------------------------------------------------------
# 7. Referential integrity
# ---------------------------------------------------------------------------

def _check_referential_integrity(
    loan_df: pd.DataFrame,
    other_df: pd.DataFrame,
    other_name: str,
    report: ValidationReport,
) -> None:
    if "loan_id" not in loan_df.columns or "loan_id" not in other_df.columns:
        return
    loan_ids = set(loan_df["loan_id"].dropna().unique())
    other_ids = set(other_df["loan_id"].dropna().unique())
    orphans = other_ids - loan_ids
    if orphans:
        report.warnings.append(
            f"{other_name}: {len(orphans):,} loan_ids not found in loan master table "
            f"(e.g. {list(orphans)[:3]}). These rows will be excluded from metrics."
        )


def _check_temporal_consistency(
    loan_df: pd.DataFrame,
    coll_df: pd.DataFrame,
    report: ValidationReport,
) -> None:
    """Check actual_payment_date ≥ disbursement_date for matched loans."""
    if "actual_payment_date" not in coll_df.columns or "disbursement_date" not in loan_df.columns:
        return
    merged = coll_df[["loan_id", "actual_payment_date"]].merge(
        loan_df[["loan_id", "disbursement_date"]].drop_duplicates("loan_id"),
        on="loan_id",
        how="left",
    )
    bad = (
        pd.to_datetime(merged["actual_payment_date"]) <
        pd.to_datetime(merged["disbursement_date"])
    ).sum()
    if bad > 0:
        report.warnings.append(
            f"{bad:,} collection records have actual_payment_date before disbursement_date."
        )


# ---------------------------------------------------------------------------
# 8. Derived: amount_collected
# ---------------------------------------------------------------------------

def _compute_amount_collected(df: pd.DataFrame, report: ValidationReport) -> pd.DataFrame:
    df = df.copy()
    has_amount = "amount_collected" in df.columns and not df["amount_collected"].isna().all()
    has_components = (
        "principal_collected" in df.columns and
        "interest_collected" in df.columns
    )
    if not has_amount and has_components:
        df["amount_collected"] = (
            pd.to_numeric(df["principal_collected"], errors="coerce").fillna(0)
            + pd.to_numeric(df["interest_collected"], errors="coerce").fillna(0)
        )
        report.info.append(
            "amount_collected derived as principal_collected + interest_collected."
        )
    elif not has_amount and not has_components:
        report.warnings.append(
            "Neither amount_collected nor (principal_collected + interest_collected) "
            "found in collections table. Collection efficiency metrics will be impaired."
        )
    return df


# ---------------------------------------------------------------------------
# 9. Derived: interest_outstanding
# ---------------------------------------------------------------------------

def _compute_interest_outstanding(
    loan_df: pd.DataFrame,
    sched_df: pd.DataFrame | None,
    coll_df: pd.DataFrame | None,
    report: ValidationReport,
) -> pd.DataFrame:
    """
    ASSUMPTION: interest_outstanding = scheduled_interest_cumulative - interest_collected_cumulative.
    Documented in README.md and shown as a warning in the UI.
    This computation is done point-in-time for each snapshot_date.
    """
    loan_df = loan_df.copy()
    
    # We need snapshot_date to do point-in-time logic
    if "snapshot_date" not in loan_df.columns:
        loan_df["interest_outstanding"] = 0.0
        report.warnings.append(
            "Could not derive interest_outstanding properly because snapshot_date is missing. "
            "Interest Outstanding KPI will show 0."
        )
        return loan_df

    if "loan_id" not in loan_df.columns:
        loan_df["interest_outstanding"] = 0.0
        report.warnings.append(
            "Could not derive interest_outstanding because loan_id is missing after mapping. "
            "Interest Outstanding KPI will show 0."
        )
        return loan_df

    schedule_cumulative: pd.DataFrame | None = None
    schedule_method: str | None = None
    if sched_df is not None and "loan_id" in sched_df.columns and "due_date" in sched_df.columns:
        sched_work = sched_df.copy()
        sched_work["due_date"] = pd.to_datetime(sched_work["due_date"], errors="coerce")
        sched_work = sched_work[sched_work["due_date"].notna()].copy()

        if "scheduled_interest_cumulative" in sched_work.columns:
            sched_work["scheduled_interest_cumulative"] = pd.to_numeric(
                sched_work["scheduled_interest_cumulative"], errors="coerce"
            )
            schedule_cumulative = (
                sched_work.dropna(subset=["scheduled_interest_cumulative"])
                .groupby(["loan_id", "due_date"], as_index=False)["scheduled_interest_cumulative"]
                .max()
                .sort_values(["loan_id", "due_date"])
            )
            schedule_method = "scheduled_interest_cumulative"
        else:
            row_interest_col = None
            if "scheduled_interest_component" in sched_work.columns:
                row_interest_col = "scheduled_interest_component"
            elif "interest_component_scheduled" in sched_work.columns:
                row_interest_col = "interest_component_scheduled"
            elif (
                "emi_due" in sched_work.columns
                and (
                    "scheduled_principal_component" in sched_work.columns
                    or "principal_component_scheduled" in sched_work.columns
                )
            ):
                principal_col = (
                    "scheduled_principal_component"
                    if "scheduled_principal_component" in sched_work.columns
                    else "principal_component_scheduled"
                )
                sched_work["_derived_scheduled_interest_component"] = (
                    pd.to_numeric(sched_work["emi_due"], errors="coerce").fillna(0.0)
                    - pd.to_numeric(sched_work[principal_col], errors="coerce").fillna(0.0)
                )
                row_interest_col = "_derived_scheduled_interest_component"

            if row_interest_col is not None:
                sched_work[row_interest_col] = pd.to_numeric(
                    sched_work[row_interest_col], errors="coerce"
                ).fillna(0.0)
                schedule_cumulative = (
                    sched_work.groupby(["loan_id", "due_date"], as_index=False)[row_interest_col]
                    .sum()
                    .sort_values(["loan_id", "due_date"])
                )
                schedule_cumulative.rename(
                    columns={row_interest_col: "scheduled_interest_increment"},
                    inplace=True,
                )
                schedule_cumulative["scheduled_interest_cumulative"] = (
                    schedule_cumulative.groupby("loan_id")["scheduled_interest_increment"].cumsum()
                )
                schedule_cumulative = schedule_cumulative[
                    ["loan_id", "due_date", "scheduled_interest_cumulative"]
                ]
                schedule_method = "scheduled_interest_component"

    collection_cumulative: pd.DataFrame | None = None
    collection_method: str | None = None
    collection_sources: list[tuple[str, pd.DataFrame]] = []
    if coll_df is not None:
        collection_sources.append(("collections_clean", coll_df))
    if sched_df is not None:
        collection_sources.append(("schedule_clean", sched_df))

    for source_name, source_df in collection_sources:
        if "loan_id" not in source_df.columns:
            continue

        payment_date_col = None
        if "actual_payment_date" in source_df.columns:
            payment_date_col = "actual_payment_date"
        elif "payment_date" in source_df.columns:
            payment_date_col = "payment_date"
        if payment_date_col is None:
            continue

        interest_col = None
        if "interest_collected" in source_df.columns:
            interest_col = "interest_collected"
        elif "interest_collected_1" in source_df.columns:
            interest_col = "interest_collected_1"
        if interest_col is None:
            continue

        coll_work = source_df.copy()
        coll_work[payment_date_col] = pd.to_datetime(coll_work[payment_date_col], errors="coerce")
        coll_work = coll_work[coll_work[payment_date_col].notna()].copy()
        if coll_work.empty:
            continue

        coll_work[interest_col] = pd.to_numeric(coll_work[interest_col], errors="coerce").fillna(0.0)
        collection_cumulative = (
            coll_work.groupby(["loan_id", payment_date_col], as_index=False)[interest_col]
            .sum()
            .sort_values(["loan_id", payment_date_col])
        )
        collection_cumulative["interest_collected_cumulative"] = (
            collection_cumulative.groupby("loan_id")[interest_col].cumsum()
        )
        collection_cumulative.rename(columns={payment_date_col: "payment_date"}, inplace=True)
        collection_cumulative = collection_cumulative[
            ["loan_id", "payment_date", "interest_collected_cumulative"]
        ]
        collection_method = source_name
        break

    if schedule_cumulative is not None and collection_cumulative is not None:
        loan_df["interest_outstanding"] = 0.0
        loan_points = loan_df[["loan_id", "snapshot_date"]].copy()
        loan_points["snapshot_date"] = pd.to_datetime(loan_points["snapshot_date"], errors="coerce")

        sched_lookup = {
            loan_id: (
                grp["due_date"].to_numpy(dtype="datetime64[ns]"),
                grp["scheduled_interest_cumulative"].to_numpy(dtype=float),
            )
            for loan_id, grp in schedule_cumulative.sort_values(["loan_id", "due_date"]).groupby("loan_id")
        }
        coll_lookup = {
            loan_id: (
                grp["payment_date"].to_numpy(dtype="datetime64[ns]"),
                grp["interest_collected_cumulative"].to_numpy(dtype=float),
            )
            for loan_id, grp in collection_cumulative.sort_values(["loan_id", "payment_date"]).groupby("loan_id")
        }

        computed = np.zeros(len(loan_points), dtype=float)
        for idx, row in loan_points.iterrows():
            snapshot = row["snapshot_date"]
            loan_id = row["loan_id"]
            if pd.isna(snapshot):
                continue

            snapshot_np = np.datetime64(snapshot.to_datetime64())

            sched_dates, sched_vals = sched_lookup.get(
                loan_id,
                (np.array([], dtype="datetime64[ns]"), np.array([], dtype=float)),
            )
            coll_dates, coll_vals = coll_lookup.get(
                loan_id,
                (np.array([], dtype="datetime64[ns]"), np.array([], dtype=float)),
            )

            sched_total = 0.0
            if len(sched_dates):
                sched_pos = sched_dates.searchsorted(snapshot_np, side="right") - 1
                if sched_pos >= 0:
                    sched_total = float(sched_vals[sched_pos])

            coll_total = 0.0
            if len(coll_dates):
                coll_pos = coll_dates.searchsorted(snapshot_np, side="right") - 1
                if coll_pos >= 0:
                    coll_total = float(coll_vals[coll_pos])

            computed[idx] = max(0.0, sched_total - coll_total)

        loan_df["interest_outstanding"] = computed

        report.warnings.append(
            "⚠️  ASSUMPTION: interest_outstanding derived point-in-time as "
            "(cumulative scheduled interest due up to snapshot) - "
            "(cumulative interest collected up to snapshot). "
            f"Schedule source: {schedule_method}; collection source: {collection_method}."
        )
    else:
        loan_df["interest_outstanding"] = 0.0
        missing_bits = []
        if schedule_cumulative is None:
            missing_bits.append("scheduled interest schedule")
        if collection_cumulative is None:
            missing_bits.append("interest collection history")
        report.warnings.append(
            "Could not derive interest_outstanding because the mapped canonical data does not contain enough "
            f"information for {' and '.join(missing_bits)}. Interest Outstanding KPI will show 0."
        )

    return loan_df
