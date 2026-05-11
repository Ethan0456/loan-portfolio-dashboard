"""
Output schemas for all 17 computed metrics.
Each metric function in metric_engine.py returns one of these TypedDicts.
"""

from typing import TypedDict, Optional


class PortfolioSummary(TypedDict):
    snapshot_date: str
    principal_outstanding_cr: float        # INR Crore, 2dp
    interest_outstanding_cr: float         # INR Crore, 2dp
    n_active_loans: int
    weighted_avg_interest_rate_pct: float  # %, 2dp
    weighted_avg_tenor_months: float       # months, 1dp
    # Month-on-month deltas
    pos_mom_abs: Optional[float]
    pos_mom_pct: Optional[float]
    interest_os_mom_abs: Optional[float]
    interest_os_mom_pct: Optional[float]
    n_loans_mom_abs: Optional[int]
    n_loans_mom_pct: Optional[float]
    warate_mom_abs: Optional[float]
    watenor_mom_abs: Optional[float]


class POSByDPDBucket(TypedDict):
    snapshot_date: str
    buckets: list[str]          # ordered DPD_BUCKET_ORDER
    pos_cr: list[float]         # INR Crore per bucket
    pos_pct: list[float]        # % of total POS per bucket


class CollectionsTimeSeries(TypedDict):
    periods: list[str]          # e.g. ["Apr-2023", "May-2023", ...]
    emi_due_cr: list[float]
    amount_collected_cr: list[float]
    efficiency_rate_pct: list[float]
    granularity: str            # "monthly" | "quarterly"


class CollectionsByDPDBucket(TypedDict):
    selected_month: Optional[str]
    buckets: list[str]
    emi_due_cr: list[float]
    amount_collected_cr: list[float]
    efficiency_rate_pct: list[float]


class TransitionMatrix(TypedDict):
    start_label: str            # e.g. "Apr-2023"
    end_label: str              # e.g. "May-2023"
    buckets: list[str]          # row and column labels (DPD_BUCKET_ORDER)
    matrix: list[list[float]]   # 5x5; INR Crore (M5), % (M6), count (M7), % (M8)
    row_totals: list[float]
    col_totals: list[float]
    matrix_type: str            # "pos_inr" | "pos_pct" | "count" | "count_pct"
    window_type: str            # "monthly" | "quarterly" | "n_month_avg"
    averaging_window_months: Optional[int]


class CohortRepaymentRate(TypedDict):
    cohorts: list[str]                      # e.g. ["Apr-2023", "May-2023"]
    mob_axis: list[int]                     # [1, 2, 3, ...]
    repayment_rates: dict[str, list[float]] # cohort -> list of rates by MOB
    target_curve: Optional[list[float]]     # scheduled repayment rate by MOB (medium dataset only)
    has_target_curve: bool
