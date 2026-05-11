"""
Canonical data model for the Parse.ai Loan Portfolio Analytics Dashboard.

These are the 25 canonical field names that every CSV — regardless of its
original column naming — must be mapped to by the Schema Discovery Agent.
"""

from typing import TypedDict, Optional
from datetime import date


# ---------------------------------------------------------------------------
# Field registry – used by the schema mapper prompt and validation agent.
# ---------------------------------------------------------------------------

CANONICAL_FIELDS: dict[str, dict] = {
    # --- Identifiers & join keys ---
    "loan_id": {
        "description": "Stable identifier for a loan facility.",
        "type": "string",
        "required": True,
        "example_source_cols": ["loan_id", "loan_account_number", "account_id"],
    },
    "borrower_id": {
        "description": "Stable identifier for the borrower linked to a loan.",
        "type": "string",
        "required": False,
        "example_source_cols": ["borrower_id", "customer_id", "client_id"],
    },
    # --- Dates ---
    "snapshot_date": {
        "description": (
            "Month-end date at which portfolio state is evaluated. "
            "For datasets that only provide a month label (e.g. '2023-04'), "
            "this is derived as the last calendar day of that month."
        ),
        "type": "date",
        "required": True,
        "example_source_cols": [
            "portfolio_observation_date",
            "observation_date",
            "observation_month",
            "observation_month_year",
            "last_observation_month",
        ],
    },
    "disbursement_date": {
        "description": "Date loan principal was disbursed.",
        "type": "date",
        "required": True,
        "example_source_cols": ["disbursement_date", "disbursal_date", "loan_start_date"],
    },
    "maturity_date": {
        "description": "Contractual maturity date of the loan.",
        "type": "date",
        "required": True,
        "example_source_cols": ["maturity_date", "loan_end_date", "due_date_final"],
    },
    "due_date": {
        "description": "Scheduled instalment due date (payment schedule rows).",
        "type": "date",
        "required": False,
        "example_source_cols": ["due_date", "emi_due_date", "scheduled_due_date"],
    },
    "actual_payment_date": {
        "description": "Date a payment was actually received.",
        "type": "date",
        "required": False,
        "example_source_cols": [
            "actual_payment_date",
            "payment_date",
            "collection_date",
            "transaction_date",
        ],
    },
    # --- Loan master attributes ---
    "loan_status": {
        "description": (
            "Current lifecycle state of the loan. "
            "Normalise to: active | closed | foreclosed | written_off."
        ),
        "type": "categorical_string",
        "required": True,
        "example_source_cols": ["loan_status", "account_status", "status"],
    },
    "product_type": {
        "description": "Product category for slicing metrics.",
        "type": "categorical_string",
        "required": False,
        "example_source_cols": ["product_type", "loan_type", "product_category"],
    },
    "region": {
        "description": "Regional grouping for slicing metrics (typically branch or borrower state).",
        "type": "categorical_string",
        "required": False,
        "example_source_cols": ["branch_state", "current_state", "current_address_state"],
    },
    "city": {
        "description": "City grouping for slicing metrics.",
        "type": "categorical_string",
        "required": False,
        "example_source_cols": ["branch_city", "current_city", "current_address_city"],
    },
    "annual_interest_rate": {
        "description": "Contracted annual interest rate for the loan (percent, 0-100).",
        "type": "numeric_percent",
        "required": True,
        "example_source_cols": ["annual_interest_rate_pct", "interest_rate", "rate_of_interest"],
    },
    # --- Balances ---
    "principal_disbursed": {
        "description": "Principal amount actually disbursed to the borrower (INR).",
        "type": "numeric_inr",
        "required": True,
        "example_source_cols": ["principal_disbursed_INR", "disbursed_amount", "loan_amount"],
    },
    "principal_outstanding": {
        "description": "Unpaid principal balance as of a snapshot (INR). Excludes interest and fees.",
        "type": "numeric_inr",
        "required": True,
        "example_source_cols": [
            "current_outstanding_principal_INR",
            "current_outstanding_principal",
            "actual_outstanding_principal_INR",
            "closing_outstanding_principal",
            "total_outstanding_principal_INR",
        ],
    },
    "interest_outstanding": {
        "description": (
            "Accrued but uncollected interest as of a snapshot (INR). "
            "ASSUMPTION: derived as scheduled_interest_cumulative - interest_collected_cumulative "
            "when not directly available. Documented in README."
        ),
        "type": "numeric_inr",
        "required": False,
        "example_source_cols": ["interest_outstanding", "accrued_interest_outstanding"],
    },
    # --- EMI & collections ---
    "emi_due": {
        "description": "Scheduled EMI amount due in a period (INR).",
        "type": "numeric_inr",
        "required": False,
        "example_source_cols": [
            "emi_amount_scheduled_INR",
            "scheduled_emi",
            "emi_amount_INR",
            "emi_amount",
        ],
    },
    "amount_collected": {
        "description": (
            "Actual principal + interest collected in a period (INR). "
            "Derived as principal_collected + interest_collected if not directly available."
        ),
        "type": "numeric_inr",
        "required": False,
        "example_source_cols": [
            "amount_collected_this_month_INR",
            "actual_total_paid",
            "actual_amount_paid_INR",
        ],
    },
    "principal_collected": {
        "description": "Actual principal collected in a period (INR).",
        "type": "numeric_inr",
        "required": False,
        "example_source_cols": [
            "principal_paid_INR",
            "actual_principal_paid",
            "total_principal_paid_INR",
            "cumulative_principal_paid_INR",
        ],
    },
    "interest_collected": {
        "description": "Actual interest collected in a period (INR).",
        "type": "numeric_inr",
        "required": False,
        "example_source_cols": [
            "interest_paid_INR",
            "actual_interest_paid",
            "total_interest_paid_INR",
            "cumulative_interest_paid_INR",
        ],
    },
    "scheduled_principal_component": {
        "description": "Scheduled principal component of an instalment (INR).",
        "type": "numeric_inr",
        "required": False,
        "example_source_cols": [
            "principal_component_scheduled",
            "scheduled_principal_component",
            "principal_due",
            "scheduled_principal",
        ],
    },
    "scheduled_interest_component": {
        "description": "Scheduled interest component of an instalment (INR).",
        "type": "numeric_inr",
        "required": False,
        "example_source_cols": [
            "interest_component_scheduled",
            "scheduled_interest_component",
            "interest_due",
            "scheduled_interest",
        ],
    },
    "scheduled_interest_cumulative": {
        "description": "Cumulative scheduled interest to date (INR). Used to derive interest_outstanding.",
        "type": "numeric_inr",
        "required": False,
        "example_source_cols": ["cumulative_interest_scheduled", "scheduled_interest_till_date"],
    },
    # --- Delinquency ---
    "dpd": {
        "description": "Days past due at the relevant snapshot (integer >= 0).",
        "type": "integer",
        "required": True,
        "example_source_cols": ["current_dpd", "days_past_due", "dpd_as_of_observation_month"],
    },
    "dpd_bucket": {
        "description": (
            "Standard delinquency bucket. One of: "
            "'Current (0 DPD)', 'DPD 1-30', 'DPD 31-60', 'DPD 61-90', 'DPD 90+'. "
            "Derived from dpd if not directly available."
        ),
        "type": "enum",
        "required": False,
        "example_source_cols": ["dpd_bucket", "current_dpd_bucket", "delinquency_bucket"],
    },
    # --- Derived / computed ---
    "is_active_loan": {
        "description": (
            "Boolean: loan is disbursed and not fully repaid, foreclosed, or written off "
            "as of snapshot_date. Derived from loan_status and principal_outstanding."
        ),
        "type": "boolean",
        "required": False,  # always derived; never mapped from source
        "example_source_cols": [],
    },
    "remaining_tenor_months": {
        "description": (
            "Months from snapshot_date to maturity_date. "
            "Derived as (maturity_date - snapshot_date).days / 30.44, clipped to 0."
        ),
        "type": "numeric_months",
        "required": False,
        "example_source_cols": ["remaining_tenure_months", "residual_tenor"],
    },
    "cohort_month": {
        "description": "Calendar month of loan disbursement (Period, e.g. 2023-04).",
        "type": "period_month",
        "required": False,
        "example_source_cols": [],  # always derived from disbursement_date
    },
    "mob": {
        "description": "Month on Book: complete calendar months since disbursement_month.",
        "type": "integer",
        "required": False,
        "example_source_cols": [],  # always derived
    },
}

# Required fields that the Schema Discovery Agent MUST map from source data.
REQUIRED_CANONICAL_FIELDS: list[str] = [
    f for f, meta in CANONICAL_FIELDS.items() if meta["required"]
]

# Fields that are always derived in the pipeline; never mapped from CSV columns.
ALWAYS_DERIVED_FIELDS: list[str] = [
    "is_active_loan",
    "remaining_tenor_months",
    "cohort_month",
    "mob",
    "dpd_bucket",      # derived if not directly present
    "interest_outstanding",  # derived if not directly present
    "amount_collected",      # derived if not directly present
]


def dpd_to_bucket(dpd: int) -> str:
    """Convert integer DPD to the standard bucket label."""
    if dpd == 0:
        return "Current (0 DPD)"
    elif dpd <= 30:
        return "DPD 1-30"
    elif dpd <= 60:
        return "DPD 31-60"
    elif dpd <= 90:
        return "DPD 61-90"
    else:
        return "DPD 90+"


DPD_BUCKET_ORDER: list[str] = [
    "Current (0 DPD)",
    "DPD 1-30",
    "DPD 31-60",
    "DPD 61-90",
    "DPD 90+",
]

# Colour palette matching the spec (Metric 2 + transition matrices)
DPD_BUCKET_COLOURS: dict[str, str] = {
    "Current (0 DPD)": "#2ecc71",   # green
    "DPD 1-30":        "#f39c12",   # amber
    "DPD 31-60":       "#e67e22",   # orange
    "DPD 61-90":       "#d35400",   # deep orange
    "DPD 90+":         "#e74c3c",   # red
}
