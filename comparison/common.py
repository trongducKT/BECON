from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from BECON.metrics import cola_preference_grid, compute_ed, compute_hv, compute_ut, pareto_filter, preference_grid


def _normalize_env_id(env_id: str | None) -> str:
    if env_id is None:
        return ""
    return env_id.strip().lower().replace("_", "-")


_REFERENCE_POINT_REGISTRY: dict[str, tuple[float, ...]] = {
    "building-9d": (0.0,) * 9,
    "building-9d-v0": (0.0,) * 9,
}

_LOCOMOTION_PREFIXES = ("mo-ant", "mo-hopper", "mo-halfcheetah", "mo-humanoid")


def resolve_reference_point(env_id: str | None, reward_dim: int) -> np.ndarray:
    normalized = _normalize_env_id(env_id)
    if normalized in _REFERENCE_POINT_REGISTRY:
        ref = np.asarray(_REFERENCE_POINT_REGISTRY[normalized], dtype=np.float32)
    elif any(normalized.startswith(prefix) for prefix in _LOCOMOTION_PREFIXES):
        ref = np.zeros((reward_dim,), dtype=np.float32)
    elif "building" in normalized:
        ref = np.zeros((reward_dim,), dtype=np.float32)
    else:
        ref = np.zeros((reward_dim,), dtype=np.float32)

    if ref.shape[0] != int(reward_dim):
        raise ValueError(
            f"Reference point for env_id={env_id!r} has dim={ref.shape[0]}, expected reward_dim={reward_dim}."
        )
    return ref


def ensure_dir(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def compute_action_cost(action: np.ndarray, coef: float) -> float:
    if coef <= 0.0:
        return 0.0
    action_np = np.asarray(action, dtype=np.float32).reshape(-1)
    return float(coef * np.square(action_np).mean())


def default_preferences(reward_dim: int) -> np.ndarray:
    try:
        return cola_preference_grid(reward_dim).astype(np.float32)
    except ValueError:
        return preference_grid(reward_dim, max_points=32).astype(np.float32)


def build_test_config(
    env_id: str,
    reward_dim: int,
    eval_episodes: int,
    budget: float,
    eval_preference_scheme: str = "cola",
) -> dict[str, Any]:
    prefs = default_preferences(reward_dim) if eval_preference_scheme == "cola" else default_preferences(reward_dim)
    return {
        "env_id": env_id,
        "reward_dim": int(reward_dim),
        "eval_preference_scheme": eval_preference_scheme,
        "eval_preferences": int(len(prefs)),
        "eval_episodes": int(eval_episodes),
        "budget": float(budget),
        "reference_point": resolve_reference_point(env_id, reward_dim).tolist(),
    }


def summarize_eval(
    returns: np.ndarray,
    preferences: np.ndarray,
    mean_costs: np.ndarray | None,
    budget: float,
    env_id: str | None = None,
    reference_point: np.ndarray | None = None,
) -> dict[str, float]:
    returns_np = np.asarray(returns, dtype=np.float32)
    prefs_np = np.asarray(preferences, dtype=np.float32)
    if mean_costs is None:
        costs_np = np.zeros((len(returns_np),), dtype=np.float32)
    else:
        costs_np = np.asarray(mean_costs, dtype=np.float32).reshape(-1)
    ref_point = (
        np.asarray(reference_point, dtype=np.float32).reshape(-1)
        if reference_point is not None
        else resolve_reference_point(env_id, returns_np.shape[1] if returns_np.ndim == 2 and returns_np.shape[1] > 0 else prefs_np.shape[1])
    )

    if len(returns_np) == 0:
        return {
            "hv": 0.0,
            "ut": 0.0,
            "ed": 0.0,
            "front_size": 0.0,
            "budget": float(budget),
            "mean_cost": float(costs_np.mean()) if len(costs_np) > 0 else 0.0,
            "violation_rate": float(np.mean(costs_np > budget)) if len(costs_np) > 0 else 0.0,
            "feasible_hv": 0.0,
            "feasible_ut": 0.0,
            "feasible_front_size": 0.0,
        }

    front = pareto_filter(returns_np)
    feasible_mask = costs_np <= (float(budget) + 1e-6)
    feasible_points = returns_np[feasible_mask]
    feasible_front = (
        pareto_filter(feasible_points)
        if len(feasible_points) > 0
        else np.zeros((0, returns_np.shape[1]), dtype=np.float32)
    )

    return {
        "hv": float(compute_hv(front, ref_point)),
        "ut": float(compute_ut(front, prefs_np)),
        "ed": float(compute_ed(front)),
        "front_size": float(len(front)),
        "budget": float(budget),
        "mean_cost": float(costs_np.mean()) if len(costs_np) > 0 else 0.0,
        "violation_rate": float(np.mean(costs_np > budget)) if len(costs_np) > 0 else 0.0,
        "feasible_hv": float(compute_hv(feasible_front, ref_point)) if len(feasible_front) > 0 else 0.0,
        "feasible_ut": float(compute_ut(feasible_front, prefs_np)) if len(feasible_front) > 0 else 0.0,
        "feasible_front_size": float(len(feasible_front)),
    }


def write_test_config(output_dir: str | Path, payload: dict[str, Any]) -> Path:
    directory = ensure_dir(output_dir)
    path = directory / "test_config.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def write_eval_result(
    output_dir: str | Path,
    step: int | str,
    preferences: np.ndarray,
    returns: np.ndarray,
    mean_costs: np.ndarray | None,
    test_config: dict[str, Any],
    metrics: dict[str, float],
    extra: dict[str, Any] | None = None,
) -> Path:
    directory = ensure_dir(output_dir)
    payload: dict[str, Any] = {
        "metrics": metrics,
        "test_config": test_config,
        "preferences": np.asarray(preferences, dtype=np.float32).tolist(),
        "returns": np.asarray(returns, dtype=np.float32).tolist(),
        "mean_costs": np.asarray(mean_costs if mean_costs is not None else np.zeros((len(returns),), dtype=np.float32), dtype=np.float32).tolist(),
    }
    if extra:
        payload.update(extra)
    path = directory / f"eval_step_{step}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def load_txt_matrix(path: str | Path) -> np.ndarray:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append([float(item) for item in stripped.split(",")])
    return np.asarray(rows, dtype=np.float32)
