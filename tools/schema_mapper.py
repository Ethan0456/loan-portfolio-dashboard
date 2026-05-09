"""
tools/schema_mapper.py  –  Maps raw CSV columns to canonical field names.

Drives an LLM-based loop that maps raw CSV columns to canonical field names
defined in canonical/model.py.  The LLM client is built via tools/llm_client
so that provider selection, API keys, and token-usage tracking are handled
centrally — this module does not touch API keys directly.

Usage
-----
    import asyncio
    from tools.config_loader import get_config
    from tools.schema_mapper import run_mapping_loop, MappingResult

    cfg    = get_config("openai-gpt-4o")   # or any preset in configs/
    result = asyncio.run(
        run_mapping_loop(file_paths=["data/loan_tape.csv"], cfg=cfg)
    )
    print(result)
    print(result.flat_mapping())
"""

import json
import re
from pathlib import Path

from autogen_core.models import UserMessage, SystemMessage, AssistantMessage

from canonical.model import (
    CANONICAL_FIELDS,
    REQUIRED_CANONICAL_FIELDS,
    ALWAYS_DERIVED_FIELDS,
)
from tools.csv_reader import read_csv_sample, sample_to_prompt_str
from tools.llm_client import build_client
from tools.config_loader import LLMConfig
from tools.field_derivation import FieldDerivation, DERIVATION_PROMPT_ADDON


# ---------------------------------------------------------------------------
# Load the system prompt template
# ---------------------------------------------------------------------------

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_SYSTEM_TEMPLATE = (_PROMPTS_DIR / "schema_discovery.txt").read_text()


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

class MappingResult:
    """
    Holds the final column -> canonical field mapping for a set of CSV files,
    plus any LLM-generated derivation functions and validation metadata.

    Attributes
    ----------
    mapping : dict
        {file_name: {csv_column: canonical_field | None}}
    derivations : list[FieldDerivation]
        LLM-generated Python functions for fields that couldn't be mapped directly.
        Each can be applied to the DataFrame via apply_derivation().
    missing_required : list[str]
        Required canonical fields that could not be mapped OR derived.
    notes : str
        LLM observations / caveats.
    attempts : int
        Number of LLM round-trips used.
    success : bool
        True when all required canonical fields are mapped or derived.
    """

    def __init__(
        self,
        mapping: dict,
        derivations: list,
        missing_required: list,
        notes: str,
        attempts: int,
    ):
        self.mapping = mapping
        self.derivations: list[FieldDerivation] = derivations
        self.missing_required = missing_required
        self.notes = notes
        self.attempts = attempts
        self.success = len(missing_required) == 0

    def flat_mapping(self) -> dict:
        """
        Flatten the per-file mapping into a single {original_col: canonical_col} dict.
        Conflicts (same original column mapped differently across files) are resolved
        by keeping the last seen non-null mapping.
        """
        flat = {}
        for file_mapping in self.mapping.values():
            if isinstance(file_mapping, dict):
                for orig, canon in file_mapping.items():
                    if isinstance(canon, str):
                        flat[orig] = canon
                    elif canon is None:
                        # only insert null if we haven't mapped this orig to something else
                        if orig not in flat:
                            flat[orig] = None
        return flat

    def derived_fields(self) -> list[str]:
        """Return canonical field names covered by derivations."""
        return [d.canonical_field for d in self.derivations]

    def __repr__(self) -> str:
        status = "OK" if self.success else f"MISSING {self.missing_required}"
        derived = f" derived={self.derived_fields()}" if self.derivations else ""
        return f"<MappingResult {status}{derived} attempts={self.attempts}>"


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _canonical_fields_block() -> str:
    """Render the canonical field registry as a readable block for the prompt."""
    lines = []
    for name, meta in CANONICAL_FIELDS.items():
        # Skip always-derived fields that have no example source cols
        if name in ALWAYS_DERIVED_FIELDS and not meta["example_source_cols"]:
            continue
        req = "REQUIRED" if meta["required"] else "optional"
        examples = ", ".join(repr(c) for c in meta["example_source_cols"][:4])
        lines.append(
            f"  - `{name}` ({req}, {meta['type']}): {meta['description']}"
            + (f"\n    Example source cols: {examples}" if examples else "")
        )
    return "\n".join(lines)


def _build_system_prompt() -> str:
    """Fill the system prompt template with the canonical fields block + derivation addon."""
    base = _SYSTEM_TEMPLATE.format(canonical_fields_block=_canonical_fields_block())
    return base + DERIVATION_PROMPT_ADDON


def _build_initial_user_message(file_samples: list) -> str:
    """Build the first-pass user message with all file samples."""
    file_list = ", ".join(s["file_name"] for s in file_samples)
    sections = []
    for s in file_samples:
        sections.append(f"### File: {s['file_name']}\n\n{sample_to_prompt_str(s)}")

    data_block = "\n\n---\n\n".join(sections)

    return (
        f"I have provided {len(file_samples)} CSV file(s) for you to analyse: {file_list}.\n"
        "The full column names, data types, and sample rows are shown below.\n"
        "Map every column to a canonical field name as instructed in the system prompt.\n\n"
        + data_block
        + "\n\nNow output the JSON mapping."
    )


def _build_retry_user_message(missing: list, previous_notes: str) -> str:
    """Build a focused retry message for any still-missing required fields."""
    hints = []
    for name in missing:
        meta = CANONICAL_FIELDS.get(name, {})
        examples = ", ".join(repr(c) for c in meta.get("example_source_cols", [])[:6])
        hints.append(
            f"  - `{name}`: {meta.get('description', '')}. "
            f"Possible source columns: "
            f"{examples or 'unknown - look for any column representing this concept'}"
        )

    return (
        "The following REQUIRED canonical fields were not mapped in your previous response:\n\n"
        + "\n".join(hints)
        + "\n\nPlease re-examine the CSV columns and try to map these fields. "
        "If a column partially matches (e.g. a combined date field), note it in 'notes'. "
        "If a field genuinely cannot be found, include it in 'missing_required' "
        "and explain why in 'notes'.\n\n"
        "Return the FULL mapping JSON again (not just the missing fields)."
        + (f"\n\nYour previous notes: {previous_notes}" if previous_notes else "")
    )


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict:
    """
    Extract the first JSON object from a string that may contain surrounding prose.
    Raises ValueError if no valid JSON is found.
    """
    # 1. Try direct parse
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # 2. JSON inside markdown fences
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        return json.loads(fence.group(1))

    # 3. First { ... } block
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        return json.loads(brace.group(0))

    raise ValueError(f"No valid JSON found in LLM response:\n{text[:500]}")


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

def _check_missing_required(
    mapping: dict,
    derivations: list,
    llm_missing: list,
) -> list:
    """
    Return required fields that are neither directly mapped nor derived.

    Fields in ALWAYS_DERIVED_FIELDS are excluded (pipeline always computes them).
    Fields covered by a FieldDerivation are treated as satisfied.
    """
    mapped = set()
    for file_mapping in mapping.values():
        if isinstance(file_mapping, dict):
            for canonical in file_mapping.values():
                if isinstance(canonical, str) and canonical:
                    mapped.add(canonical)

    # Fields covered by LLM-generated derivations also count
    derived = {d.canonical_field for d in derivations}

    truly_required = set(REQUIRED_CANONICAL_FIELDS) - set(ALWAYS_DERIVED_FIELDS)
    actually_missing = truly_required - mapped - derived

    return sorted(actually_missing | set(llm_missing) - derived)


# ---------------------------------------------------------------------------
# Core mapping loop
# ---------------------------------------------------------------------------

async def run_mapping_loop(
    file_paths: list,
    cfg: LLMConfig,
    max_attempts: int = 3,
    sample_n: int = 200,
) -> MappingResult:
    """
    Run the LLM-based schema mapping loop.

    The LLM client is built via tools/llm_client.build_client so that
    provider routing, API key resolution, and token-usage tracking are
    all handled centrally.

    Parameters
    ----------
    file_paths : list[str | Path]
        Paths to the CSV files to map.
    cfg : LLMConfig
        A fully-resolved config preset from tools/config_loader.
    max_attempts : int
        Maximum LLM round-trips (1 initial + up to max_attempts-1 retries).
    sample_n : int
        Number of CSV rows to sample for the prompt.

    Returns
    -------
    MappingResult
    """
    # Build the tracked AutoGen client from the config preset
    client = build_client(cfg, agent="SchemaDiscovery")

    # Sample all CSV files upfront
    file_samples = [read_csv_sample(p, n=sample_n) for p in file_paths]

    # History: SystemMessage sets the instructions; UserMessage carries the data.
    # AutoGen converts SystemMessage to {"role": "system"} in the API request.
    system_prompt = _build_system_prompt()
    history = [
        SystemMessage(content=system_prompt, source="system"),
        UserMessage(content=_build_initial_user_message(file_samples), source="user"),
    ]

    mapping: dict = {}
    derivations: list[FieldDerivation] = []
    missing_required: list = []
    notes: str = ""
    attempts: int = 0

    for attempt in range(1, max_attempts + 1):
        attempts = attempt

        response = await client.create(history)

        # CreateResult.content is Union[str, List[FunctionCall]]; grab plain text
        raw_content = response.content
        response_text: str = raw_content if isinstance(raw_content, str) else str(raw_content)

        # Parse JSON from the response
        try:
            parsed = _extract_json(response_text)
        except ValueError as exc:
            notes = f"JSON parse error on attempt {attempt}: {exc}"
            history.append(AssistantMessage(content=response_text, source="assistant"))
            history.append(UserMessage(
                content=(
                    "Your last response did not contain valid JSON. "
                    "Please reply with ONLY the JSON object described in the instructions."
                ),
                source="user",
            ))
            continue

        mapping = parsed.get("mapping", {})
        missing_required = parsed.get("missing_required", [])
        notes = parsed.get("notes", "")

        # Parse any LLM-generated derivation functions
        raw_derivations = parsed.get("derivations", [])
        derivations = []
        for rd in raw_derivations:
            try:
                d = FieldDerivation.from_dict(rd)
                from tools.field_derivation import validate_derivation
                issues = validate_derivation(d)
                if issues:
                    import sys
                    print(
                        f"[schema_mapper] Derivation for '{d.canonical_field}' has issues: {issues}",
                        file=sys.stderr,
                    )
                else:
                    derivations.append(d)
            except Exception as exc:
                import sys
                print(f"[schema_mapper] Skipping invalid derivation: {exc}", file=sys.stderr)

        # Independently verify coverage (LLM may under-report missing fields)
        missing_required = _check_missing_required(mapping, derivations, missing_required)

        if not missing_required:
            break  # All required fields covered — done!

        if attempt < max_attempts:
            history.append(AssistantMessage(content=response_text, source="assistant"))
            history.append(UserMessage(
                content=_build_retry_user_message(missing_required, notes),
                source="user",
            ))

    return MappingResult(
        mapping=mapping,
        derivations=derivations,
        missing_required=missing_required,
        notes=notes,
        attempts=attempts,
    )


# ---------------------------------------------------------------------------
# Public synchronous validation helper
# ---------------------------------------------------------------------------

def validate_mapping(mapping: dict) -> list:
    """
    Return required canonical fields not covered by the given mapping.

    Parameters
    ----------
    mapping : dict
        {file_name: {csv_column: canonical_field | None}}

    Returns
    -------
    list[str]  – names of uncovered required fields.
    """
    return _check_missing_required(mapping, [])


# ---------------------------------------------------------------------------
# CLI entry point for quick testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    import sys
    from tools.config_loader import get_config, list_configs

    if len(sys.argv) < 2:
        print("Usage: python -m tools.schema_mapper <csv_file> [<csv_file2> ...] [--config <preset>]")
        print("Available presets:", [c.file_name for c in list_configs()])
        sys.exit(1)

    # Allow optional --config <preset-name> flag at the end
    args = sys.argv[1:]
    config_name = "openai-gpt-4o"  # default
    if "--config" in args:
        idx = args.index("--config")
        config_name = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    _cfg = get_config(config_name)

    async def _main():
        result = await run_mapping_loop(file_paths=args, cfg=_cfg)
        print(result)
        print("\nFlat mapping:")
        for col, canonical in result.flat_mapping().items():
            print(f"  {col!r:45s} -> {canonical!r}")
        if result.missing_required:
            print("\nMissing required fields:", result.missing_required)
        if result.notes:
            print("\nNotes:", result.notes)

    asyncio.run(_main())
