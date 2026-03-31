"""Phase 6: Visualization helpers for experiment results."""
from __future__ import annotations

from typing import Iterable, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.metrics import compute_summary, smooth
from src.experiments.runner import ExperimentResult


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


def _label(result: ExperimentResult) -> str:
    c = result.config
    return f"{c.algorithm} | {c.setting} | H={c.horizon} | c={c.c_switch:g}"


def plot_learning_curves(
    results,
    metric: str = "returns",
    smooth_window: int = 50,
    show_std: bool = True,
    figsize: tuple = (8, 5),
    title: Optional[str] = None,
    ax=None,
    save_path: Optional[str] = None,
):
    """Plot mean learning curves (with optional std bands) for one or more results."""
    results_list = _as_results_list(results)
    if not results_list:
        raise ValueError("results is empty")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for result in results_list:
        data = getattr(result, metric)
        if data.ndim != 2:
            raise ValueError(f"metric '{metric}' must be 2D (n_seeds, n_episodes)")
        mean_curve = data.mean(axis=0)
        std_curve = data.std(axis=0, ddof=0)
        x = np.arange(1, data.shape[1] + 1)

        mean_sm = smooth(mean_curve, window=smooth_window)
        ax.plot(x, mean_sm, label=_label(result), linewidth=2)
        if show_std:
            upper = smooth(mean_curve + std_curve, window=smooth_window)
            lower = smooth(mean_curve - std_curve, window=smooth_window)
            ax.fill_between(x, lower, upper, alpha=0.2)

    ax.set_xlabel("Episode")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or "Learning Curves")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_performance_heatmap(
    results,
    metric: str = "mean_final_return",
    index: str = "algorithm",
    columns: str = "setting",
    final_window: int | None = 100,
    filter_horizon: Optional[int] = None,
    filter_c_switch: Optional[float] = None,
    figsize: tuple = (8, 5),
    title: Optional[str] = None,
    ax=None,
    save_path: Optional[str] = None,
):
    """Plot a heatmap from the summary table of one or more experiment results."""
    df = compute_summary(results, final_window=final_window)
    if df.empty:
        raise ValueError("results is empty")
    if filter_horizon is not None:
        df = df[df["horizon"] == filter_horizon]
    if filter_c_switch is not None:
        df = df[np.isclose(df["c_switch"], filter_c_switch)]
    if df.empty:
        raise ValueError("No rows remain after applying filters")

    pivot = df.pivot_table(index=index, columns=columns, values=metric, aggfunc="mean")
    pivot = pivot.sort_index().sort_index(axis=1)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto")
    ax.set_xticks(np.arange(pivot.shape[1]), labels=[str(c) for c in pivot.columns])
    ax.set_yticks(np.arange(pivot.shape[0]), labels=[str(i) for i in pivot.index])
    ax.set_xlabel(columns.replace("_", " ").title())
    ax.set_ylabel(index.replace("_", " ").title())
    ax.set_title(title or metric.replace("_", " ").title())

    # annotate cells
    values = pivot.to_numpy(dtype=float)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_patient_state_distribution(
    results,
    final_window: int | None = 100,
    figsize: tuple = (8, 5),
    title: Optional[str] = None,
    ax=None,
    save_path: Optional[str] = None,
):
    """Stacked bar plot of baseline/receptive/non-receptive occupancy."""
    df = compute_summary(results, final_window=final_window)
    if df.empty:
        raise ValueError("results is empty")

    labels = df["label"].tolist()
    baseline = df["mean_baseline_frac"].to_numpy()
    receptive = df["mean_receptive_frac"].to_numpy()
    non_receptive = df["mean_non_receptive_frac"].to_numpy()
    x = np.arange(len(labels))

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.bar(x, baseline, label="baseline")
    ax.bar(x, receptive, bottom=baseline, label="receptive")
    ax.bar(x, non_receptive, bottom=baseline + receptive, label="non_receptive")
    ax.set_xticks(x, labels=labels, rotation=45, ha="right")
    ax.set_ylabel("Fraction of episode")
    ax.set_title(title or "Patient State Distribution")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_switching_vs_cost(
    results,
    final_window: int | None = 100,
    figsize: tuple = (8, 5),
    title: Optional[str] = None,
    ax=None,
    save_path: Optional[str] = None,
):
    """Line plot of mean switch count versus c_switch for each algorithm."""
    df = compute_summary(results, final_window=final_window)
    if df.empty:
        raise ValueError("results is empty")

    grouped = (
        df.groupby(["algorithm", "c_switch"], as_index=False)["mean_switch_count"]
        .mean()
        .sort_values(["algorithm", "c_switch"])
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for algo, sub in grouped.groupby("algorithm"):
        ax.plot(sub["c_switch"], sub["mean_switch_count"], marker="o", label=algo)

    ax.set_xlabel("Switch cost")
    ax.set_ylabel("Mean switch count")
    ax.set_title(title or "Switching Frequency vs Switch Cost")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax
