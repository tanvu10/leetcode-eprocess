from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from typing import Any
import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "project_name": "leetcode-eprocess",
    "paths": {"data_root": "data", "outputs_root": "outputs", "runs_root": "outputs/runs", "temp_root": "outputs/tmp"},
    "attempt_provider": {"provider_type": "openai", "max_attempts": 3, "temperature": 0.2},
    "sampling": {"split_seed": 20260712, "search_fraction": 0.4, "certification_fraction": 0.3, "search_case_sample_size": 8, "certification_case_sample_size": 16, "sample_with_replacement": False},
    "execution": {"timeout_sec": 8, "cleanup_workdir": True},
    "evalues": {"alpha": 0.1, "q0": 0.30, "q1": 0.10, "initial_capital": 1.0},
    "search_control": {"small_failure_threshold": 1, "moderate_failure_threshold": 3},
    "llm": {"model": "gpt-5-nano", "api_base": "https://api.openai.com/v1", "api_key_env_var": "OPENAI_API_KEY", "max_output_tokens": 8000, "timeout_sec": 120, "max_history_items": 4, "store": False, "reasoning_effort": "minimal", "max_retries": 2, "retry_initial_delay_sec": 1.0, "retry_backoff": 2.0},
    "logging": {"save_jsonl": True, "save_config_snapshot": True},
}

def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    cfg = _deep_merge(deepcopy(DEFAULT_CONFIG), data or {})
    root = config_path.parent.parent if config_path.name else Path.cwd()
    cfg["config_path"] = str(config_path)
    for key in ["data_root", "outputs_root", "runs_root", "temp_root"]:
        cfg["paths"][key] = str((root / cfg["paths"][key]).resolve())
    validate_config(cfg)
    return cfg

def validate_config(cfg: dict[str, Any]) -> None:
    if cfg["attempt_provider"]["max_attempts"] < 1:
        raise ValueError("attempt_provider.max_attempts must be >= 1")
    if not 0 < cfg["sampling"]["search_fraction"] < 1:
        raise ValueError("sampling.search_fraction must be in (0, 1)")
    if not 0 < cfg["sampling"]["certification_fraction"] < 1:
        raise ValueError("sampling.certification_fraction must be in (0, 1)")
    if cfg["sampling"]["search_fraction"] + cfg["sampling"]["certification_fraction"] >= 1:
        raise ValueError("sampling.search_fraction + sampling.certification_fraction must be < 1")
    if cfg["sampling"]["search_case_sample_size"] < 1 or cfg["sampling"]["certification_case_sample_size"] < 1:
        raise ValueError("case sample sizes must be >= 1")
    alpha, q0, q1 = cfg["evalues"]["alpha"], cfg["evalues"]["q0"], cfg["evalues"]["q1"]
    if not 0 < alpha < 1:
        raise ValueError("evalues.alpha must be in (0, 1)")
    if not 0 <= q1 < q0 <= 1:
        raise ValueError("Need 0 <= q1 < q0 <= 1")
    if cfg["evalues"]["initial_capital"] <= 0:
        raise ValueError("evalues.initial_capital must be > 0")

def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base
