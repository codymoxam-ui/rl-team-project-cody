"""Phase 5: Analysis & metrics utilities.

This module turns raw ``ExperimentResult`` objects from the runner into
summary tables aligned with the project hypotheses. The goal is to make the
post-run analysis lightweight and reproducible rather than notebook-only.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd

from src.experiments.runner import ExperimentResult


def smooth(values, window: int = 50) -> np.ndarray:
    """Return a rolling-mean smoothed copy of a 1D sequence."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size <= 1 or window <= 1:
        return arr.copy()
    window = min(int(window), arr.size)
    return pd.Series(arr).rolling(window=window, min_periods=1).mean().to_numpy(dtype=float)


def _as_results_list(results) -> List[ExperimentResult]:
    if isinstance(results, ExperimentResult):
        return [results]
    if isinstance(results, Iterable):
        results = list(results)
        if not results:
            return []
        if not all(isinstance(r, ExperimentResult) for r in results):
            raise TypeError("results must be an ExperimentResult or iterable of ExperimentResult")
        return results
    raise TypeError("results must be an ExperimentResult or iterable of ExperimentResult")


def _tail_window_length(n_episodes: int, final_window: int | None) -> int:
    if final_window is None:
        return max(1, min(100, n_episodes))
    return max(1, min(int(final_window), n_episodes))


def _tail_view(array: np.ndarray, final_window: int | None) -> np.ndarray:
    win = _tail_window_length(array.shape[1], final_window)
    return array[:, -win:]


def _result_label(result: ExperimentResult) -> str:
    c = result.config
    return f"{c.algorithm} | {c.setting} | H={c.horizon} | c={c.c_switch:g}"


def detect_convergence_episode(
    values: Sequence[float],
    window: int = 50,
    tolerance_fraction: float = 0.05,
    min_streak: int = 25,
) -> int:
    """Estimate the first episode at which a curve has effectively converged.

    The criterion is the earliest index at which the smoothed curve stays
    within ``tolerance_fraction`` of its final smoothed level for at least
    ``min_streak`` episodes. If no such index is found, returns ``len(values)``.
    """
    arr = np.asarray(values, dtype=float).reshape(-1)
    n = arr.size
    if n == 0:
        return 0
    sm = smooth(arr, window=window)
    streak = max(1, min(int(min_streak), n))
    final_level = float(np.mean(sm[-streak:]))
    tol = tolerance_fraction * max(1.0, abs(final_level))
    for idx in range(0, n - streak + 1):
        if np.all(np.abs(sm[idx : idx + streak] - final_level) <= tol):
            return idx + 1  # 1-indexed episode count for readability
    return n


def summarize_result(
    result: ExperimentResult,
    final_window: int | None = 100,
    convergence_window: int = 50,
    convergence_tolerance_fraction: float = 0.05,
    convergence_min_streak: int = 25,
) -> dict:
    """Compute one compact summary row for an ``ExperimentResult``."""
    c = result.config
    tail_returns = _tail_view(result.returns, final_window)
    tail_site = _tail_view(result.site_visit_fracs, final_window)
    tail_ps = _tail_view(result.ps_fracs, final_window)
    tail_switch = _tail_view(result.switch_counts, final_window)
    tail_consecutive = _tail_view(result.avg_consecutive, final_window)

    # seed-level aggregates for cleaner between-seed variance estimates
    seed_final_returns = tail_returns.mean(axis=1)
    seed_switch = tail_switch.mean(axis=1)
    seed_consecutive = tail_consecutive.mean(axis=1)
    seed_site = tail_site.mean(axis=1)  # (n_seeds, 4)
    seed_ps = tail_ps.mean(axis=1)      # (n_seeds, 3)

    mean_curve = result.returns.mean(axis=0)
    convergence_episode = detect_convergence_episode(
        mean_curve,
        window=convergence_window,
        tolerance_fraction=convergence_tolerance_fraction,
        min_streak=convergence_min_streak,
    )

    tail_flat = tail_returns.reshape(-1)
    win_rate = float(np.mean(tail_flat > 0))
    neutral_rate = float(np.mean(np.isclose(tail_flat, 0.0)))
    loss_rate = float(np.mean(tail_flat < 0))

    return {
        "label": _result_label(result),
        "algorithm": c.algorithm,
        "setting": c.setting,
        "horizon": c.horizon,
        "c_switch": c.c_switch,
        "n_episodes": c.n_episodes,
        "n_seeds": c.n_seeds,
        "final_window": _tail_window_length(result.returns.shape[1], final_window),
        "mean_final_return": float(seed_final_returns.mean()),
        "std_final_return": float(seed_final_returns.std(ddof=0)),
        "mean_return_overall": float(result.returns.mean()),
        "std_return_overall": float(result.returns.std(ddof=0)),
        "convergence_episode": int(convergence_episode),
        "mean_switch_count": float(seed_switch.mean()),
        "std_switch_count": float(seed_switch.std(ddof=0)),
        "mean_avg_consecutive": float(seed_consecutive.mean()),
        "std_avg_consecutive": float(seed_consecutive.std(ddof=0)),
        "win_rate": win_rate,
        "neutral_rate": neutral_rate,
        "loss_rate": loss_rate,
        "mean_site_S1": float(seed_site[:, 0].mean()),
        "mean_site_S2": float(seed_site[:, 1].mean()),
        "mean_site_S3": float(seed_site[:, 2].mean()),
        "mean_site_S4": float(seed_site[:, 3].mean()),
        "mean_baseline_frac": float(seed_ps[:, 0].mean()),
        "mean_receptive_frac": float(seed_ps[:, 1].mean()),
        "mean_non_receptive_frac": float(seed_ps[:, 2].mean()),
    }


def compute_summary(results, final_window: int | None = 100, **kwargs) -> pd.DataFrame:
    """Return a tidy summary DataFrame for one or more experiment results."""
    rows = [summarize_result(r, final_window=final_window, **kwargs) for r in _as_results_list(results)]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["setting", "horizon", "c_switch", "algorithm"]
    ).reset_index(drop=True)


def H1_convergence_by_setting(results, final_window: int | None = 100) -> pd.DataFrame:
    """Summarize convergence speed across separation settings (H1)."""
    df = compute_summary(results, final_window=final_window)
    if df.empty:
        return df
    cols = ["algorithm", "setting", "mean_final_return", "convergence_episode"]
    return df[cols].sort_values(["algorithm", "setting"]).reset_index(drop=True)


def H2_switching_by_cost(results, final_window: int | None = 100) -> pd.DataFrame:
    """Summarize switching behavior and non-receptive occupancy vs switch cost (H2)."""
    df = compute_summary(results, final_window=final_window)
    if df.empty:
        return df
    cols = [
        "algorithm",
        "setting",
        "horizon",
        "c_switch",
        "mean_switch_count",
        "mean_avg_consecutive",
        "mean_non_receptive_frac",
    ]
    return df[cols].sort_values(["algorithm", "setting", "horizon", "c_switch"]).reset_index(drop=True)


def H3_double_q_stability(results, final_window: int | None = 100) -> pd.DataFrame:
    """Compare Q-learning and Double Q-learning stability metrics (H3)."""
    df = compute_summary(results, final_window=final_window)
    if df.empty:
        return df
    subset = df[df["algorithm"].isin(["qlearning", "double_q"])].copy()
    cols = [
        "algorithm",
        "setting",
        "horizon",
        "c_switch",
        "mean_final_return",
        "std_final_return",
        "convergence_episode",
    ]
    return subset[cols].sort_values(["setting", "horizon", "c_switch", "algorithm"]).reset_index(drop=True)


def H4_model_free_vs_optimal(results, final_window: int | None = 100) -> pd.DataFrame:
    """Compute the gap between model-free agents and the Value Iteration benchmark (H4)."""
    df = compute_summary(results, final_window=final_window)
    if df.empty:
        return df
    vi = (
        df[df["algorithm"] == "value_iter"]
        [["setting", "horizon", "c_switch", "mean_final_return"]]
        .rename(columns={"mean_final_return": "vi_mean_final_return"})
    )
    merged = df[df["algorithm"] != "value_iter"].merge(
        vi, on=["setting", "horizon", "c_switch"], how="left"
    )
    merged["optimality_gap"] = merged["vi_mean_final_return"] - merged["mean_final_return"]
    cols = [
        "algorithm",
        "setting",
        "horizon",
        "c_switch",
        "mean_final_return",
        "vi_mean_final_return",
        "optimality_gap",
    ]
    return merged[cols].sort_values(["setting", "horizon", "c_switch", "algorithm"]).reset_index(drop=True)


def H5_state_management(results, final_window: int | None = 100) -> pd.DataFrame:
    """Summarize site-use and patient-state management patterns (H5)."""
    df = compute_summary(results, final_window=final_window)
    if df.empty:
        return df
    cols = [
        "algorithm",
        "setting",
        "horizon",
        "c_switch",
        "mean_site_S1",
        "mean_site_S2",
        "mean_site_S3",
        "mean_site_S4",
        "mean_baseline_frac",
        "mean_receptive_frac",
        "mean_non_receptive_frac",
        "mean_avg_consecutive",
    ]
    return df[cols].sort_values(["algorithm", "setting", "horizon", "c_switch"]).reset_index(drop=True)


def summary_table(
    results,
    index: str = "algorithm",
    columns: str = "setting",
    values: str = "mean_final_return",
    final_window: int | None = 100,
) -> pd.DataFrame:
    """Convenience pivot table for slide-ready summaries."""
    df = compute_summary(results, final_window=final_window)
    if df.empty:
        return df
    return pd.pivot_table(df, index=index, columns=columns, values=values, aggfunc="mean").sort_index()
