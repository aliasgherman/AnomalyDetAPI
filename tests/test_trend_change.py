"""Unit tests for the PELT trend-change detector (synthetic data)."""
import numpy as np
import pandas as pd
import pytest

from anomaly_det_api.core.trend_change import detect_trend_changes


def _make_step_series(
    n_per_segment: int = 300,
    levels=(50.0, 80.0, 40.0),
    noise=1.0,
    seed=7,
):
    """Series with clear level shifts (trend changes) at known positions."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_per_segment * len(levels), freq="h")
    vals = np.concatenate(
        [np.full(n_per_segment, lvl) + rng.normal(0, noise, n_per_segment) for lvl in levels]
    )
    return pd.DataFrame({"DATETIME_KEY": idx, "kpi": vals}), n_per_segment


def test_detects_level_shifts():
    df, n = _make_step_series()
    res = detect_trend_changes(
        df, value_col="kpi", min_size=50, penalty=10, remove_seasonality=False
    )
    assert res.failed is None
    # two true changepoints expected (2 shifts between 3 levels)
    assert res.n_changepoints >= 2
    cp_times = [cp.timestamp for cp in res.changepoints]
    # first shift around index n, second around 2n
    assert any(abs((t - df.DATETIME_KEY.iloc[n]).total_seconds()) < 3600 * 6 for t in cp_times)
    assert any(abs((t - df.DATETIME_KEY.iloc[2 * n]).total_seconds()) < 3600 * 6 for t in cp_times)


def test_significance_flagged():
    df, _ = _make_step_series(levels=(50.0, 120.0))  # huge shift
    res = detect_trend_changes(
        df, value_col="kpi", min_size=50, penalty=10, remove_seasonality=False
    )
    sig = res.significant_changepoints
    assert len(sig) >= 1
    assert all(cp.direction in ("up", "down") for cp in sig)


def test_flat_series_no_changepoints():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01", periods=500, freq="h")
    df = pd.DataFrame({"DATETIME_KEY": idx, "kpi": rng.normal(100, 1, 500)})
    res = detect_trend_changes(
        df, value_col="kpi", min_size=50, penalty=20, remove_seasonality=False
    )
    assert res.failed is None
    # a pure-noise series should produce few or no changepoints at high penalty
    assert res.n_changepoints <= 3


def test_segments_dataframe():
    df, n = _make_step_series(levels=(50.0, 90.0))
    res = detect_trend_changes(
        df, value_col="kpi", min_size=50, penalty=10, remove_seasonality=False
    )
    segs = res.segments()
    assert len(segs) == res.n_changepoints + 1
    assert {"segment", "start", "end", "n_points", "mean_value", "slope"} <= set(segs.columns)
    # first and last segments should sit near the two levels
    assert abs(segs["mean_value"].iloc[0] - 50) < 5
    assert abs(segs["mean_value"].iloc[-1] - 90) < 5


def test_too_short_series():
    df = pd.DataFrame(
        {"DATETIME_KEY": pd.date_range("2024-01-01", periods=10, freq="h"), "kpi": range(10)}
    )
    res = detect_trend_changes(df, value_col="kpi")
    assert res.failed is not None
    assert res.n_changepoints == 0


def test_empty_input():
    df = pd.DataFrame({"DATETIME_KEY": pd.DatetimeIndex([]), "kpi": []})
    res = detect_trend_changes(df, value_col="kpi")
    assert res.failed is not None


def test_direction_up_vs_down():
    df_up, _ = _make_step_series(levels=(50.0, 120.0))
    res_up = detect_trend_changes(
        df_up, value_col="kpi", min_size=50, penalty=10, remove_seasonality=False
    )
    dirs = {cp.direction for cp in res_up.significant_changepoints}
    assert "up" in dirs

    df_down, _ = _make_step_series(levels=(120.0, 50.0))
    res_down = detect_trend_changes(
        df_down, value_col="kpi", min_size=50, penalty=10, remove_seasonality=False
    )
    dirs_down = {cp.direction for cp in res_down.significant_changepoints}
    assert "down" in dirs_down