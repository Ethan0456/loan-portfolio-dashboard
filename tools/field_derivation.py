"""
tools/field_derivation.py  –  LLM-generated derivation functions for canonical fields.

When the Schema Discovery Agent cannot find a direct CSV column mapping for a
required canonical field, it generates a Python function string that derives the
field from a combination of available CSV columns.

Design
------
The LLM outputs each derivation as:
  {
    "canonical_field": "dpd",
    "source_columns":  ["due_date", "snapshot_date"],
    "function_str":    "def derive(row):\\n    ...",
    "description":     "Days past due = max(0, (snapshot_date - due_date).days)",
    "confidence":      "high"
  }

The function must be named `derive` and have the signature:
    def derive(row: pd.Series) -> value:

It is applied row-wise with df.apply(derive, axis=1).

The function string is stored as-is so the UI can display it to the user as
readable code.  When the pipeline executes it, apply_derivation() is used
which runs the function inside a restricted namespace with proper error handling.

Allowed imports inside function_str
-------------------------------------
    pandas  (as pd)
    numpy   (as np)
    math
    datetime, date, timedelta  (from datetime)
    re
"""

from __future__ import annotations

import math
import re as _re
import calendar
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class FieldDerivation:
    """
    A single LLM-generated derivation that computes a canonical field from
    one or more raw CSV columns.

    Attributes
    ----------
    canonical_field : str
        The canonical field being derived (e.g. "dpd").
    source_columns : list[str]
        CSV columns used by the derivation function.
    function_str : str
        Python source code for a function named `derive(row)`.
        This is the string shown to the user on the UI.
    description : str
        Human-readable explanation of the transformation.
    confidence : str
        "high" or "low" — LLM's self-assessed confidence.
    """
    canonical_field: str
    source_columns: list[str]
    function_str: str
    description: str
    confidence: str = "high"

    def to_dict(self) -> dict:
        return {
            "canonical_field": self.canonical_field,
            "source_columns": self.source_columns,
            "function_str": self.function_str,
            "description": self.description,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FieldDerivation":
        return cls(
            canonical_field=d["canonical_field"],
            source_columns=d.get("source_columns", []),
            function_str=d["function_str"],
            description=d.get("description", ""),
            confidence=d.get("confidence", "high"),
        )


# ---------------------------------------------------------------------------
# Safe executor
# ---------------------------------------------------------------------------

# Allowed names exposed to the derive() function at runtime
_SAFE_GLOBALS: dict[str, Any] = {
    "__builtins__": {
        # Built-ins that are safe and commonly needed
        "abs": abs, "bool": bool, "float": float, "int": int, "len": len,
        "list": list, "max": max, "min": min, "print": print, "range": range,
        "round": round, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
        "isinstance": isinstance, "type": type, "zip": zip, "map": map,
        "filter": filter, "any": any, "all": all, "enumerate": enumerate,
        "None": None, "True": True, "False": False,
        "__import__": __import__,
    },
    "pd": pd,
    "np": np,
    "math": math,
    "calendar": calendar,
    "datetime": datetime,
    "date": date,
    "timedelta": timedelta,
    "re": _re,
}


class DerivationError(Exception):
    """Raised when a derivation function fails to compile or execute."""


def apply_derivation(
    derivation: FieldDerivation,
    df: pd.DataFrame,
) -> pd.Series:
    """
    Safely apply a FieldDerivation to a DataFrame, row by row.

    Steps:
      1. Compile the function_str in a restricted namespace.
      2. Apply the resulting `derive(row)` callable to every row.
      3. On per-row errors, substitute NaN and continue (fail-soft).

    Parameters
    ----------
    derivation : FieldDerivation
        The derivation to execute.
    df : pd.DataFrame
        The source DataFrame (must contain derivation.source_columns).

    Returns
    -------
    pd.Series
        A Series of derived values, indexed like df.
        Rows that raised exceptions contain NaN.

    Raises
    ------
    DerivationError
        If the function_str cannot be compiled (syntax error etc.).
    """
    # --- 1. Validate source columns are present ---
    missing = [c for c in derivation.source_columns if c not in df.columns]
    if missing:
        raise DerivationError(
            f"Derivation for '{derivation.canonical_field}' references "
            f"columns not in DataFrame: {missing}"
        )

    # --- 2. Compile the function string ---
    local_ns: dict[str, Any] = {}
    try:
        exec(compile(derivation.function_str, "<derive>", "exec"), _SAFE_GLOBALS, local_ns)
    except SyntaxError as exc:
        raise DerivationError(
            f"Syntax error in derivation for '{derivation.canonical_field}': {exc}"
        ) from exc
    except Exception as exc:
        raise DerivationError(
            f"Error compiling derivation for '{derivation.canonical_field}': {exc}"
        ) from exc

    derive_fn = local_ns.get("derive")
    if derive_fn is None or not callable(derive_fn):
        raise DerivationError(
            f"function_str for '{derivation.canonical_field}' must define "
            "a callable named `derive`."
        )

    # --- 3. Apply row-wise with fail-soft error handling ---
    errors: list[str] = []

    def _safe_apply(row: pd.Series):
        try:
            return derive_fn(row)
        except Exception as exc:
            errors.append(f"Row {row.name}: {exc}")
            return np.nan

    result = df.apply(_safe_apply, axis=1)

    if errors:
        import sys
        sample = errors[:3]
        print(
            f"[field_derivation] '{derivation.canonical_field}': "
            f"{len(errors)} row(s) failed. First errors: {sample}",
            file=sys.stderr,
        )

    return result


def validate_derivation(derivation: FieldDerivation) -> list[str]:
    """
    Dry-run compile the derivation's function_str and return a list of issues.
    Returns an empty list if the function compiles cleanly.
    """
    issues: list[str] = []

    if not derivation.function_str.strip():
        issues.append("function_str is empty.")
        return issues

    if "def derive(" not in derivation.function_str:
        issues.append("function_str must define a function named `derive`.")

    try:
        compile(derivation.function_str, "<derive>", "exec")
    except SyntaxError as exc:
        issues.append(f"Syntax error: {exc}")

    return issues


# ---------------------------------------------------------------------------
# Prompt snippet  (inserted into the LLM prompt when needed)
# ---------------------------------------------------------------------------

DERIVATION_PROMPT_ADDON = """
## Derived Fields (when no direct column match exists)

If a REQUIRED canonical field cannot be mapped directly to a single CSV column,
you may instead provide a Python derivation function.

Add a "derivations" key to your JSON output alongside "mapping":

  "derivations": [
    {
      "canonical_field": "<canonical_field_name>",
      "source_columns":  ["<col1>", "<col2>"],
      "function_str":    "def derive(row):\\n    # row is a pandas Series\\n    ...",
      "description":     "Plain-English explanation shown to the user",
      "confidence":      "high | low"
    }
  ]

Rules for function_str:
1. Must define a function named exactly `derive(row)`.
2. `row` is a pandas Series representing one DataFrame row.
   Access columns as row['column_name'].
3. Available: pd (pandas), np (numpy), math, datetime, date, timedelta, re.
4. Return the derived value (number, string, or date).
5. Return None / np.nan if the value cannot be determined for a row.

Examples:

  # Derive DPD from two date columns
  def derive(row):
      import math
      due = pd.to_datetime(row['due_date'], errors='coerce')
      snap = pd.to_datetime(row['snapshot_date'], errors='coerce')
      if pd.isna(due) or pd.isna(snap):
          return np.nan
      return max(0, (snap - due).days)

  # Derive annual interest rate from monthly rate
  def derive(row):
      monthly = float(row['monthly_interest_rate_pct'])
      return round(monthly * 12, 4)

  # Derive snapshot_date from a "YYYY-MM" observation_month column
  def derive(row):
      import calendar
      val = str(row['observation_month'])          # e.g. "2024-03"
      year, month = int(val[:4]), int(val[5:7])
      last_day = calendar.monthrange(year, month)[1]
      return date(year, month, last_day)
"""
