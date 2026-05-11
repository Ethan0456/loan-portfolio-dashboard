"""
Config loader — scans configs/ directory for per-model preset files.

Each YAML file in configs/ defines exactly one model configuration.
The UI lists only the models present in that directory.

There is NO automatic .env fallback — api_key must be set explicitly
in the YAML (either as a literal value or as a ${ENV_VAR} reference
that resolves from the current OS environment).

File naming convention (arbitrary, just for organisation):
    configs/<provider>-<model-slug>.yaml
    e.g.  configs/openai-gpt-4o.yaml
          configs/anthropic-claude-sonnet-4-5.yaml
          configs/modal-glm-5.1-fp8.yaml

Each file schema:
    display_name: "Human-readable label shown in the UI"
    provider: anthropic | openai | mock       # required
    model: <model-id>                  # required
    api_key: <literal or ${ENV_VAR}>   # required
    base_url: <url or null>            # optional
    cost:                              # optional
      input_cost_per_mtok: 3.0
      output_cost_per_mtok: 15.0
"""

from __future__ import annotations
from autogen_core.models import ModelInfo

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

_CONFIGS_DIR = Path(__file__).parent.parent / "configs"
_ENV_VAR_RE = re.compile(r"^\$\{([^}]+)\}$")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class CostConfig:
    input_cost_per_mtok: float = 0.0
    output_cost_per_mtok: float = 0.0


@dataclass
class LLMConfig:
    """One model preset, loaded from a single YAML file in configs/."""
    file_name: str           # stem of the YAML file, e.g. "openai-gpt-4o"
    display_name: str        # shown in the UI dropdown
    provider: str            # "anthropic" | "openai"
    model: str               # model identifier
    api_key: str             # resolved key (never empty if validation passes)
    model_info: ModelInfo | None
    base_url: str | None     # None = use provider default
    mock_trace_path: str | None = None
    cost: CostConfig = field(default_factory=CostConfig)

    # Backwards-compat shims so orchestrator/client code keeps working
    @property
    def provider_str(self) -> str:
        return self.provider


# Legacy alias used by older code paths
@dataclass
class AppConfig:
    llm: LLMConfig
    cost: CostConfig


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve(value: object) -> str:
    """
    Expand ${ENV_VAR} references using the current OS environment.
    Returns the raw string if it is not a variable reference.
    Does NOT load .env — callers are responsible for that.
    """
    if not isinstance(value, str):
        return str(value) if value is not None else ""
    m = _ENV_VAR_RE.match(value.strip())
    if m:
        var_name = m.group(1)
        return os.environ.get(var_name, "")
    return value


def _load_yaml_file(path: Path) -> dict:
    if yaml is None:
        raise ImportError("pyyaml is required. Run: pip install pyyaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _parse_preset(path: Path) -> LLMConfig:
    """Parse a single preset YAML file into an LLMConfig."""
    raw = _load_yaml_file(path)
    stem = path.stem

    provider = _resolve(raw.get("provider", "")).lower()
    if provider not in ("anthropic", "openai", "mock"):
        raise ValueError(
            f"{path.name}: 'provider' must be 'anthropic', 'openai', or 'mock', got '{provider}'"
        )

    model = _resolve(raw.get("model", ""))
    if not model:
        raise ValueError(f"{path.name}: 'model' is required")

    api_key = _resolve(raw.get("api_key", ""))
    if provider != "mock" and not api_key:
        raise ValueError(
            f"{path.name}: 'api_key' is empty. "
            f"Set a literal key or a ${{ENV_VAR}} that resolves to a non-empty value."
        )

    base_url_raw = raw.get("base_url")
    base_url = _resolve(base_url_raw) if base_url_raw else None
    if not base_url:
        base_url = None

    display_name = _resolve(raw.get("display_name", stem))

    cost_raw = raw.get("cost", {})
    cost = CostConfig(
        input_cost_per_mtok=float(cost_raw.get("input_cost_per_mtok", 0.0)),
        output_cost_per_mtok=float(cost_raw.get("output_cost_per_mtok", 0.0)),
    )

    model_info = raw.get("model_info")
    mock_trace_path_raw = raw.get("mock_trace_path")
    mock_trace_path = _resolve(mock_trace_path_raw) if mock_trace_path_raw else None

    return LLMConfig(
        file_name=stem,
        display_name=display_name,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        mock_trace_path=mock_trace_path,
        cost=cost,
        model_info=model_info,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_configs(configs_dir: Path | None = None) -> list[LLMConfig]:
    """
    Scan the configs/ directory and return all valid LLMConfig presets,
    sorted alphabetically by file name.

    Files that fail to parse are skipped with a warning printed to stderr
    so one broken config does not block the entire UI.

    Args:
        configs_dir: Override the default configs/ directory (useful in tests).
    """
    directory = Path(configs_dir) if configs_dir else _CONFIGS_DIR
    if not directory.exists():
        return []

    results: list[LLMConfig] = []
    for path in sorted(directory.glob("*.yaml")):
        try:
            results.append(_parse_preset(path))
        except Exception as exc:
            import sys
            print(f"[config_loader] Skipping {path.name}: {exc}", file=sys.stderr)

    return results


def get_config(file_name: str, configs_dir: Path | None = None) -> LLMConfig:
    """
    Return the LLMConfig for a specific preset file (by stem, without .yaml).
    Raises FileNotFoundError if the file does not exist.
    """
    directory = Path(configs_dir) if configs_dir else _CONFIGS_DIR
    path = directory / f"{file_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No config preset found at {path}")
    return _parse_preset(path)


def configs_dir_path() -> Path:
    """Return the resolved configs/ directory path."""
    return _CONFIGS_DIR
