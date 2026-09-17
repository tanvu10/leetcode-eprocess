from __future__ import annotations
from copy import deepcopy
import math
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
    "certification": {"mode": "benchmark", "max_draws": 48, "deployed_method": "mixture"},
    "search_control": {"small_failure_threshold": 1, "moderate_failure_threshold": 3},
    "llm": {"model": "gpt-5-nano", "api_base": "https://api.openai.com/v1", "api_key_env_var": "OPENAI_API_KEY", "max_output_tokens": 8000, "timeout_sec": 120, "max_history_items": 4, "store": False, "reasoning_effort": "minimal", "max_retries": 2, "retry_initial_delay_sec": 1.0, "retry_backoff": 2.0},
    "logging": {"save_jsonl": True, "save_config_snapshot": True},
}

def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    cfg = _deep_merge(deepcopy(DEFAULT_CONFIG), data or {})
    _normalize_evalue_config(cfg, supplied=(data or {}).get("evalues") or {})
    root = config_path.parent.parent if config_path.name else Path.cwd()
    cfg["config_path"] = str(config_path)
    for key in ["data_root", "outputs_root", "runs_root", "temp_root"]:
        cfg["paths"][key] = str((root / cfg["paths"][key]).resolve())
    validate_config(cfg)
    return cfg

def validate_config(cfg: dict[str, Any]) -> None:
    if "q1_grid" not in cfg["evalues"] or "mixture_weights" not in cfg["evalues"]:
        _normalize_evalue_config(cfg, supplied=cfg["evalues"])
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
    alpha, q0 = cfg["evalues"]["alpha"], cfg["evalues"]["q0"]
    q1_grid = cfg["evalues"]["q1_grid"]
    mixture_weights = cfg["evalues"]["mixture_weights"]
    if not 0 < alpha < 1:
        raise ValueError("evalues.alpha must be in (0, 1)")
    if not 0 < q0 <= 1:
        raise ValueError("evalues.q0 must be in (0, 1]")
    if not q1_grid:
        raise ValueError("evalues.q1_grid must contain at least one value")
    if len(q1_grid) != len(mixture_weights):
        raise ValueError("evalues.q1_grid and evalues.mixture_weights must have the same length")
    if any(not 0 <= q1 < q0 for q1 in q1_grid):
        raise ValueError("Need 0 <= q1 < q0 for every value in evalues.q1_grid")
    if any(not math.isfinite(weight) or weight <= 0 for weight in mixture_weights):
        raise ValueError("Every evalues.mixture_weights value must be finite and > 0")
    if not math.isclose(sum(mixture_weights), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("evalues.mixture_weights must sum to 1")
    if cfg["evalues"]["initial_capital"] <= 0:
        raise ValueError("evalues.initial_capital must be > 0")
    if cfg["certification"]["mode"] not in {"benchmark", "operational"}:
        raise ValueError("certification.mode must be 'benchmark' or 'operational'")
    if cfg["certification"]["max_draws"] < 1:
        raise ValueError("certification.max_draws must be >= 1")
    if cfg["certification"]["deployed_method"] != "mixture":
        raise ValueError("certification.deployed_method must be 'mixture'")

def _normalize_evalue_config(cfg: dict[str, Any], *, supplied: dict[str, Any]) -> None:
    evalues = cfg["evalues"]
    supplied_grid = "q1_grid" in supplied
    supplied_weights = "mixture_weights" in supplied

    if supplied_grid != supplied_weights:
        raise ValueError("evalues.q1_grid and evalues.mixture_weights must be provided together")
    if supplied_grid and "q1" in supplied:
        raise ValueError("Specify either evalues.q1 or evalues.q1_grid, not both")

    if supplied_grid:
        q1_grid = _number_list(supplied["q1_grid"], "evalues.q1_grid")
        mixture_weights = _number_list(supplied["mixture_weights"], "evalues.mixture_weights")
        if not q1_grid:
            raise ValueError("evalues.q1_grid must contain at least one value")
        # Keep the legacy scalar available until all existing experiment paths
        # have been migrated. It has no mixture semantics and is not written
        # back to the user's config file.
        evalues["q1"] = q1_grid[0]
    else:
        if "q1" not in evalues:
            raise ValueError("evalues.q1 or evalues.q1_grid is required")
        q1_grid = [float(evalues["q1"])]
        mixture_weights = [1.0]
        evalues["q1"] = q1_grid[0]

    evalues["q1_grid"] = q1_grid
    evalues["mixture_weights"] = mixture_weights

def _number_list(value: Any, field_name: str) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} must be a list")
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain only numbers") from exc

def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base
