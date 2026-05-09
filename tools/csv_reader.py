"""
CSV reader tool.

Reads one or more CSV files, samples rows for schema discovery, and registers
the full dataset as DuckDB in-memory tables after column renaming.
"""

import io
import json
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

from tools.field_derivation import FieldDerivation, apply_derivation


# ---------------------------------------------------------------------------
# Sampling (used by Schema Discovery Agent)
# ---------------------------------------------------------------------------

def read_csv_sample(
    path: str | Path,
    n: int = 200,
) -> dict:
    """
    Read the first `n` rows of a CSV and return a JSON-serialisable dict with:
      - "columns": list of column names
      - "dtypes":  {col: dtype_str}
      - "sample":  list of row dicts (first n rows)
      - "row_count_estimate": estimated total rows (line count - 1)
    """
    path = Path(path)

    # Estimate total rows cheaply without reading the whole file
    with open(path, "rb") as f:
        row_count_estimate = sum(1 for _ in f) - 1  # subtract header

    df_sample = pd.read_csv(path, nrows=n, low_memory=False)

    return {
        "file_name": path.name,
        "columns": df_sample.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df_sample.dtypes.items()},
        "sample": df_sample.head(20).to_dict(orient="records"),  # 20 rows in prompt
        "row_count_estimate": row_count_estimate,
        "sample_rows_shown": len(df_sample),
    }


def sample_to_prompt_str(sample_info: dict) -> str:
    """Format a sample dict as a compact string for inclusion in an LLM prompt."""
    lines = [
        f"File: {sample_info['file_name']}",
        f"Estimated rows: {sample_info['row_count_estimate']:,}",
        "",
        "Columns and dtypes:",
    ]
    for col, dtype in sample_info["dtypes"].items():
        lines.append(f"  {col!r:40s}  ({dtype})")
    lines += [
        "",
        "First 20 rows (JSON):",
        json.dumps(sample_info["sample"], default=str, indent=2),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Full load + DuckDB registration (used after mapping is confirmed)
# ---------------------------------------------------------------------------

def load_and_register(
    paths: list[str | Path],
    mapping: dict[str, str],       # {original_col: canonical_col | None}
    con: duckdb.DuckDBPyConnection,
    table_prefix: str = "raw",
    chunksize: int = 200_000,
    derivations: list[dict] | None = None,
) -> dict[str, str]:
    """
    Load each CSV (in chunks for large files), apply column renaming via `mapping`,
    and register the resulting DataFrame as a DuckDB in-memory table.

    Returns a dict {file_stem: table_name} for each file registered.
    """
    registered: dict[str, str] = {}

    for path in paths:
        path = Path(path)
        table_name = f"{table_prefix}_{path.stem.lower().replace(' ', '_')}"

        chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
            # Apply complex Python derivations row-by-row on the RAW data first
            if derivations:
                for d_dict in derivations:
                    try:
                        derivation_obj = FieldDerivation.from_dict(d_dict)
                        # Only apply if all required source columns are present in this chunk
                        if all(c in chunk.columns for c in derivation_obj.source_columns):
                            chunk[derivation_obj.canonical_field] = apply_derivation(derivation_obj, chunk)
                    except Exception as e:
                        print(f"Failed to apply derivation {d_dict.get('canonical_field')}: {e}")

            # Apply basic renaming/dropping after derivations
            chunk = _apply_mapping(chunk, mapping)
            
            chunks.append(chunk)

        df = pd.concat(chunks, ignore_index=True)
        con.register(table_name, df)
        registered[path.stem] = table_name
        print(f"[csv_reader] Registered '{table_name}' ({len(df):,} rows)")

    return registered


def _apply_mapping(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """
    Rename columns according to mapping, dropping columns mapped to None.
    Columns not in mapping are kept as-is (they may be useful for the interaction agent).
    """
    rename_map = {orig: canon for orig, canon in mapping.items() if canon is not None}
    drop_cols = [orig for orig, canon in mapping.items() if canon is None]

    df = df.rename(columns=rename_map)
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    return df
