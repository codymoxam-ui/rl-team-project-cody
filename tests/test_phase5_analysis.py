import numpy as np
import pandas as pd

from src.analysis.metrics import (
    H1_convergence_by_setting,
    H4_model_free_vs_optimal,
    compute_summary,
    smooth,
)
from src.experiments.configs import ExperimentConfig
from src.experiments.runner import ExperimentResult


def make_result(algorithm='qlearning', setting='high', value=1.0):
    cfg = ExperimentConfig(setting=setting, horizon=5, c_switch=0.0, algorithm=algorithm, n_episodes=10, n_seeds=2)
    returns = np.full((2, 10), value, dtype=float)
    site_visit_fracs = np.zeros((2, 10, 4), dtype=float)
    site_visit_fracs[..., 0] = 1.0
    ps_fracs = np.zeros((2, 10, 3), dtype=float)
    ps_fracs[..., 0] = 1.0
    switch_counts = np.zeros((2, 10), dtype=float)
    avg_consecutive = np.ones((2, 10), dtype=float)
    q_tables = [np.zeros((5, 3, 6, 4), dtype=float) for _ in range(2)]
    return ExperimentResult(cfg, returns, site_visit_fracs, ps_fracs, switch_counts, avg_consecutive, q_tables)


def test_smooth_preserves_length():
    arr = np.array([1, 2, 3, 4], dtype=float)
    sm = smooth(arr, window=2)
    assert len(sm) == len(arr)


def test_compute_summary_returns_dataframe():
    df = compute_summary([make_result(), make_result(algorithm='double_q', value=2.0)], final_window=5)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert 'mean_final_return' in df.columns
    assert 'mean_non_receptive_frac' in df.columns


def test_compute_summary_rates_sum_to_one():
    df = compute_summary(make_result(value=1.0), final_window=5)
    row = df.iloc[0]
    assert abs((row['win_rate'] + row['neutral_rate'] + row['loss_rate']) - 1.0) < 1e-9


def test_h1_convergence_by_setting_has_expected_columns():
    df = H1_convergence_by_setting([make_result(setting='high'), make_result(setting='low')], final_window=5)
    assert set(['algorithm', 'setting', 'mean_final_return', 'convergence_episode']).issubset(df.columns)


def test_h4_model_free_vs_optimal_computes_gap():
    res_q = make_result(algorithm='qlearning', value=0.5)
    res_vi = make_result(algorithm='value_iter', value=1.0)
    df = H4_model_free_vs_optimal([res_q, res_vi], final_window=5)
    assert 'optimality_gap' in df.columns
    assert np.allclose(df['optimality_gap'].to_numpy(), 0.5)
