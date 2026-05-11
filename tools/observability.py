"""
tools/observability.py  –  Token usage tracking for LLM API calls.

Every LLM call made through tools/llm_client.py records a UsageRecord here.
Records are kept in memory for the current session AND appended to a JSONL
log file so the Streamlit UI can display them without needing a database.

Public API
----------
    record(agent, model, prompt_tokens, completion_tokens, latency_ms, cfg)
        → Call this after every LLM response.

    get_all() → list[UsageRecord]
        → Returns all records for the current session (newest last).

    get_summary() → dict
        → Aggregate totals (tokens, cost, calls) grouped by agent.

    reset()
        → Clear the in-memory log (does NOT touch the JSONL file).

JSONL log location
------------------
    <project_root>/logs/llm_usage.jsonl      (created automatically)

Each line is a JSON object:
    {
      "ts":               "2026-05-09T20:38:16+05:30",
      "agent":            "SchemaDiscovery",
      "model":            "gpt-4o",
      "prompt_tokens":    1234,
      "completion_tokens": 456,
      "total_tokens":     1690,
      "latency_ms":       823.4,
      "cost_usd":         0.00456,
      "input_cost_per_mtok":  2.5,
      "output_cost_per_mtok": 10.0
    }
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Log file path  (project_root / logs / llm_usage.jsonl)
# ---------------------------------------------------------------------------

_LOG_DIR = Path(__file__).parent.parent / "logs"
_LOG_FILE = _LOG_DIR / "llm_usage.jsonl"


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class UsageRecord:
    """One recorded LLM call."""
    ts: str                        # ISO-8601 timestamp
    agent: str                     # e.g. "SchemaDiscovery", "MetricComputation"
    model: str                     # e.g. "gpt-4o", "claude-sonnet-4-5"
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float
    input_cost_per_mtok: float     # from LLMConfig.cost
    output_cost_per_mtok: float
    input_prompt: Optional[str] = None
    output_text: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# In-memory store  (module-level singleton, thread-safe)
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_records: list[UsageRecord] = []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def record(
    agent: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: float,
    input_cost_per_mtok: float = 0.0,
    output_cost_per_mtok: float = 0.0,
    input_prompt: str | None = None,
    output_text: str | None = None,
) -> UsageRecord:
    """
    Record one LLM API call.

    Parameters
    ----------
    agent : str
        Name of the agent or component making the call.
    model : str
        Model identifier returned by the API (e.g. "gpt-4o-2024-08-06").
    prompt_tokens : int
        Input tokens consumed.
    completion_tokens : int
        Output tokens generated.
    latency_ms : float
        Wall-clock latency of the API call in milliseconds.
    input_cost_per_mtok : float
        Cost per million input tokens (from LLMConfig.cost).
    output_cost_per_mtok : float
        Cost per million output tokens (from LLMConfig.cost).

    Returns
    -------
    UsageRecord
        The newly created record (also stored internally).
    """
    cost_usd = (
        prompt_tokens * input_cost_per_mtok / 1_000_000
        + completion_tokens * output_cost_per_mtok / 1_000_000
    )

    rec = UsageRecord(
        ts=datetime.now(tz=timezone.utc).isoformat(),
        agent=agent,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        latency_ms=round(latency_ms, 2),
        cost_usd=round(cost_usd, 8),
        input_cost_per_mtok=input_cost_per_mtok,
        output_cost_per_mtok=output_cost_per_mtok,
        input_prompt=input_prompt,
        output_text=output_text,
    )

    with _lock:
        _records.append(rec)
        _append_to_log(rec)

    return rec


def get_all() -> list[UsageRecord]:
    """Return all records for the current session (thread-safe copy)."""
    with _lock:
        return list(_records)


def get_summary() -> dict:
    """
    Return aggregate totals grouped by agent.

    Example output::

        {
            "total_calls": 5,
            "total_tokens": 12300,
            "total_cost_usd": 0.043,
            "total_latency_ms": 4200.0,
            "by_agent": {
                "SchemaDiscovery": {
                    "calls": 3,
                    "prompt_tokens": 8000,
                    "completion_tokens": 1200,
                    "total_tokens": 9200,
                    "cost_usd": 0.031,
                    "avg_latency_ms": 760.0,
                }
            }
        }
    """
    with _lock:
        records = list(_records)

    by_agent: dict[str, dict] = {}
    for r in records:
        entry = by_agent.setdefault(
            r.agent,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "total_latency_ms": 0.0,
            },
        )
        entry["calls"] += 1
        entry["prompt_tokens"] += r.prompt_tokens
        entry["completion_tokens"] += r.completion_tokens
        entry["total_tokens"] += r.total_tokens
        entry["cost_usd"] += r.cost_usd
        entry["total_latency_ms"] += r.latency_ms

    for entry in by_agent.values():
        calls = entry["calls"]
        entry["avg_latency_ms"] = round(entry["total_latency_ms"] / calls, 2) if calls else 0.0
        entry["cost_usd"] = round(entry["cost_usd"], 8)
        del entry["total_latency_ms"]

    return {
        "total_calls": len(records),
        "total_tokens": sum(r.total_tokens for r in records),
        "total_cost_usd": round(sum(r.cost_usd for r in records), 8),
        "total_latency_ms": round(sum(r.latency_ms for r in records), 2),
        "by_agent": by_agent,
    }


def reset() -> None:
    """Clear the in-memory record list. Does NOT truncate the JSONL log file."""
    with _lock:
        _records.clear()


# ---------------------------------------------------------------------------
# JSONL persistence  (internal)
# ---------------------------------------------------------------------------

def _append_to_log(rec: UsageRecord) -> None:
    """Append one record to the JSONL log file. Called inside the _lock."""
    try:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        with _LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec.to_dict()) + "\n")
    except Exception as exc:
        # Never let logging errors crash the main pipeline
        import sys
        print(f"[observability] Failed to write log: {exc}", file=sys.stderr)


def load_from_log(log_file: Path | None = None) -> list[UsageRecord]:
    """
    Read all records from the JSONL log file and return them as UsageRecord objects.
    Useful for re-hydrating history across restarts.

    Parameters
    ----------
    log_file : Path | None
        Override the default log file path (useful in tests).
    """
    path = log_file or _LOG_FILE
    if not path.exists():
        return []

    results: list[UsageRecord] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                results.append(UsageRecord(**d))
            except Exception:
                pass  # skip malformed lines
    return results
