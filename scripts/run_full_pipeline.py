"""Run the full experiment suite, summarize results, and export slide/paper figures.

Usage
-----
python scripts/run_full_pipeline.py

This script is intentionally self-contained so the team can finish the project
without manually stitching together notebooks. It:
1. Runs (or resumes) the full 90-config experiment matrix.
2. Writes summary CSV files aligned with H1-H5.
3. Exports a core set of figures for the paper and presentation.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.metrics import (
    H1_convergence_by_setting,
    H2_switching_by_cost,
    H3_double_q_stability,
    H4_model_free_vs_optimal,
    H5_state_management,
    compute_summary,
)
from src.experiments.configs import get_all_configs
from src.experiments.runner import ExperimentResult, run_all
from src.visualization.plots import (
    plot_learning_curves,
    plot_patient_state_distribution,
    plot_performance_heatmap,
    plot_switching_vs_cost,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


def _ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _save_csv(df: pd.DataFrame, filename: str) -> None:
    df.to_csv(RESULTS_DIR / filename, index=False)


def _filter_results(results: Iterable[ExperimentResult], **criteria) -> List[ExperimentResult]:
    out: List[ExperimentResult] = []
    for r in results:
        keep = True
        for k, v in criteria.items():
            if getattr(r.config, k) != v:
                keep = False
                break
        if keep:
            out.append(r)
    return out


def _save_fig(fig, stem: str) -> None:
    png = FIGURES_DIR / f"{stem}.png"
    pdf = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_site_visit_frequency(results: List[ExperimentResult], title: str, stem: str) -> None:
    df = compute_summary(results)
    if df.empty:
        return
    site_cols = ["mean_site_S1", "mean_site_S2", "mean_site_S3", "mean_site_S4"]
    labels = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(df))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, col in enumerate(site_cols):
        ax.bar(x + (i - 1.5) * width, df[col].to_numpy(), width=width, label=labels[i])

    ax.set_xticks(x, df["algorithm"].tolist(), rotation=0)
    ax.set_ylabel("Mean fraction of actions")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, stem)


def plot_optimality_gap(results: List[ExperimentResult], title: str, stem: str) -> None:
    df = H4_model_free_vs_optimal(results)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(df["algorithm"], df["optimality_gap"])
    ax.set_ylabel("Value Iteration return − agent return")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, stem)


def plot_h3_variance_boxplot(results: List[ExperimentResult], title: str, stem: str, final_window: int = 100) -> None:
    ql = [r for r in results if r.config.algorithm == "qlearning"]
    dq = [r for r in results if r.config.algorithm == "double_q"]
    if not ql or not dq:
        return

    def _tail_flat(result: ExperimentResult) -> np.ndarray:
        win = min(final_window, result.returns.shape[1])
        return result.returns[:, -win:].reshape(-1)

    data = [_tail_flat(ql[0]), _tail_flat(dq[0])]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot(data, labels=["Q-Learning", "Double Q"])
    ax.set_ylabel("Tail episodic return")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, stem)


def plot_value_iteration_q_heatmap(results: List[ExperimentResult], title: str, stem: str) -> None:
    vi_results = [r for r in results if r.config.algorithm == "value_iter"]
    if not vi_results:
        return
    result = vi_results[0]
    q = np.mean(np.stack(result.q_tables, axis=0), axis=0)  # (5, 3, T, 4)
    q_t0 = q[:, :, 0, :]  # current_site x patient_state x action
    rows = []
    row_labels = []
    site_names = ["Start", "S1", "S2", "S3", "S4"]
    state_names = ["baseline", "receptive", "non_receptive"]
    for site_idx, site_name in enumerate(site_names):
        for ps_idx, ps_name in enumerate(state_names):
            rows.append(q_t0[site_idx, ps_idx, :])
            row_labels.append(f"{site_name}|{ps_name}")
    mat = np.vstack(rows)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(mat, aspect="auto")
    ax.set_xticks(np.arange(4), labels=["a=S1", "a=S2", "a=S3", "a=S4"])
    ax.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    ax.set_title(title)
    ax.set_xlabel("Action")
    ax.set_ylabel("State at t=0")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save_fig(fig, stem)


def main() -> None:
    _ensure_dirs()
    print("[1/5] Running or resuming all experiment configs...")
    results = run_all(get_all_configs())
    print(f"Collected {len(results)} ExperimentResult objects")

    print("[2/5] Writing summary CSV files...")
    summary = compute_summary(results)
    _save_csv(summary, "summary_all.csv")
    _save_csv(H1_convergence_by_setting(results), "h1_convergence_by_setting.csv")
    _save_csv(H2_switching_by_cost(results), "h2_switching_by_cost.csv")
    _save_csv(H3_double_q_stability(results), "h3_double_q_stability.csv")
    _save_csv(H4_model_free_vs_optimal(results), "h4_model_free_vs_optimal.csv")
    _save_csv(H5_state_management(results), "h5_state_management.csv")

    print("[3/5] Exporting learning-curve and heatmap figures...")
    for setting in ["high", "low"]:
        subset = _filter_results(results, setting=setting, horizon=10, c_switch=0.1)
        fig, _ = plot_learning_curves(
            subset,
            title=f"Learning curves | {setting} separation | H=10 | c_switch=0.1",
        )
        _save_fig(fig, f"learning_curves_{setting}_H10_c01")

    for horizon in [5, 10]:
        fig, _ = plot_performance_heatmap(
            results,
            filter_horizon=horizon,
            filter_c_switch=0.1,
            title=f"Mean final return heatmap | H={horizon} | c_switch=0.1",
        )
        _save_fig(fig, f"heatmap_mean_final_return_H{horizon}_c01")

    print("[4/5] Exporting state / switching / gap figures...")
    subset_high = _filter_results(results, setting="high", horizon=10, c_switch=0.1)
    fig, _ = plot_patient_state_distribution(
        subset_high,
        title="Patient-state occupancy | high separation | H=10 | c_switch=0.1",
    )
    _save_fig(fig, "patient_state_distribution_high_H10_c01")

    fig, _ = plot_switching_vs_cost(
        _filter_results(results, setting="high", horizon=10),
        title="Switching frequency vs switch cost | high separation | H=10",
    )
    _save_fig(fig, "switching_vs_cost_high_H10")

    plot_site_visit_frequency(
        subset_high,
        title="Site visit frequency | high separation | H=10 | c_switch=0.1",
        stem="site_visit_frequency_high_H10_c01",
    )
    plot_optimality_gap(
        subset_high,
        title="Gap to Value Iteration | high separation | H=10 | c_switch=0.1",
        stem="optimality_gap_high_H10_c01",
    )
    plot_h3_variance_boxplot(
        subset_high,
        title="Q-Learning vs Double Q stability | high separation | H=10 | c_switch=0.1",
        stem="h3_variance_boxplot_high_H10_c01",
    )
    plot_value_iteration_q_heatmap(
        subset_high,
        title="Value Iteration Q* heatmap at t=0 | high separation | H=10 | c_switch=0.1",
        stem="value_iteration_q_heatmap_high_H10_c01",
    )

    print("[5/5] Done.")
    print(f"Summary CSVs written to: {RESULTS_DIR}")
    print(f"Figures written to:      {FIGURES_DIR}")


if __name__ == "__main__":
    main()
