import os
import tempfile

import matplotlib
matplotlib.use('Agg')
import numpy as np

from src.experiments.configs import ExperimentConfig
from src.experiments.runner import ExperimentResult
from src.visualization.plots import plot_learning_curves, plot_performance_heatmap


def make_result(algorithm='qlearning', setting='high', value=1.0, c_switch=0.0):
    cfg = ExperimentConfig(setting=setting, horizon=5, c_switch=c_switch, algorithm=algorithm, n_episodes=10, n_seeds=2)
    returns = np.full((2, 10), value, dtype=float)
    site_visit_fracs = np.zeros((2, 10, 4), dtype=float)
    site_visit_fracs[..., 0] = 1.0
    ps_fracs = np.zeros((2, 10, 3), dtype=float)
    ps_fracs[..., 0] = 1.0
    switch_counts = np.zeros((2, 10), dtype=float)
    avg_consecutive = np.ones((2, 10), dtype=float)
    q_tables = [np.zeros((5, 3, 6, 4), dtype=float) for _ in range(2)]
    return ExperimentResult(cfg, returns, site_visit_fracs, ps_fracs, switch_counts, avg_consecutive, q_tables)


def test_plot_learning_curves_returns_fig_ax():
    fig, ax = plot_learning_curves([make_result(), make_result(algorithm='double_q', value=2.0)], smooth_window=3)
    assert fig is not None
    assert ax is not None
    assert len(ax.lines) == 2


def test_plot_learning_curves_can_save():
    with tempfile.TemporaryDirectory() as tmpdir:
        out = os.path.join(tmpdir, 'learning.png')
        fig, ax = plot_learning_curves(make_result(), save_path=out)
        assert os.path.isfile(out)


def test_plot_performance_heatmap_returns_fig_ax():
    results = [
        make_result(algorithm='qlearning', setting='high', value=1.0),
        make_result(algorithm='qlearning', setting='low', value=0.5),
        make_result(algorithm='double_q', setting='high', value=1.2),
        make_result(algorithm='double_q', setting='low', value=0.8),
    ]
    fig, ax = plot_performance_heatmap(results, filter_horizon=5, filter_c_switch=0.0)
    assert fig is not None
    assert ax is not None


def test_plot_performance_heatmap_can_save():
    results = [
        make_result(algorithm='qlearning', setting='high', value=1.0),
        make_result(algorithm='qlearning', setting='low', value=0.5),
        make_result(algorithm='double_q', setting='high', value=1.2),
        make_result(algorithm='double_q', setting='low', value=0.8),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        out = os.path.join(tmpdir, 'heatmap.png')
        fig, ax = plot_performance_heatmap(results, filter_horizon=5, filter_c_switch=0.0, save_path=out)
        assert os.path.isfile(out)
