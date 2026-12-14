"""Shared fixtures: a synthetic hourly KPI series with injected spikes/drops."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_series(
    n_days: int = 30,
    freq: str = "h",
    seed: int = 42,
    spike_positions: tuple = (),
    drop_positions: tuple = (),
) -> pd.DataFrame:
    """Synthetic hourly series: daily seasonality + noise + injected anomalies."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq=freq)
    n = len(idx)
    hour = idx.hour.to_numpy()
    # daily cycle peaking midday, plus noise
    base = 100 + 30 * np.sin(2 * np.pi * (hour - 6) / 24)
    vals = base + rng.normal(0, 3, len(idx))

    for pos in spike_positions:
        if 0 <= pos < n:
            vals[pos] += 150  # big spike
    for pos in drop_positions:
        if 0 <= pos < n:
            vals[pos] -= 80  # big drop

    return pd.DataFrame({"DATETIME_KEY": idx, "kpi": vals})


@pytest.fixture
def clean_df():
    return make_series()


@pytest.fixture
def spiky_df():
    # spikes at known positions (well past the 30% warmup)
    return make_series(spike_positions=(400, 500, 600))


@pytest.fixture
def dropped_df():
    return make_series(drop_positions=(400, 500, 600))