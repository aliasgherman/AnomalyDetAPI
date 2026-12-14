"""Tests for the plain-function interface (no HTTP)."""
import numpy as np
import pandas as pd
import pytest

from anomaly_det_api.functions import (
    detect_anomalies,
    detect_anomalies_from_csv,
    detect_anomalies_from_records,
    run_detector,
)
from tests.conftest import make_series


def test_clean_series_few_or_no_anomalies(clean_df):
    res = detect_anomalies(clean_df, value_col="kpi")
    assert len(res.index) == len(clean_df)
    # clean synthetic data should produce very few anomalies
    assert res.anomalous_mask.sum() <= 5


def test_spikes_detected_lower_is_better(spiky_df):
    res = detect_anomalies(spiky_df, value_col="kpi", direction="lower_is_better")
    anom_ts = set(res.index[res.anomalous_mask])
    injected = {spiky_df.DATETIME_KEY.iloc[p] for p in (400, 500, 600)}
    assert injected & anom_ts, "injected spikes should be flagged"


def test_direction_filter_drops_only(dropped_df):
    # with lower_is_better, drops should NOT be reported
    res_up = detect_anomalies(dropped_df, value_col="kpi", direction="lower_is_better")
    injected = {dropped_df.DATETIME_KEY.iloc[p] for p in (400, 500, 600)}
    assert not (injected & set(res_up.index[res_up.anomalous_mask]))

    # with higher_is_better, drops SHOULD be reported
    res_down = detect_anomalies(dropped_df, value_col="kpi", direction="higher_is_better")
    assert injected & set(res_down.index[res_down.anomalous_mask])


def test_warmup_not_reported(clean_df):
    # inject a huge spike inside the warmup region (first 30% = first ~216 pts)
    df = make_series(spike_positions=(50,))
    res = detect_anomalies(df, value_col="kpi")
    assert df.DATETIME_KEY.iloc[50] not in set(res.index[res.anomalous_mask])


def test_detector_subset(clean_df):
    res = detect_anomalies(
        clean_df, value_col="kpi", detectors=["hour_baseline", "isolation_forest"]
    )
    assert res.num_active_detectors <= 2
    for col in res.scores.columns:
        assert col in {"hour_baseline", "isolation_forest"}


def test_exclude_detector(clean_df):
    res = detect_anomalies(clean_df, value_col="kpi", exclude_detectors=["xgboost"])
    assert "xgboost" not in res.scores.columns


def test_records_interface(spiky_df):
    records = [
        {"timestamp": ts, "value": v}
        for ts, v in zip(spiky_df.DATETIME_KEY, spiky_df.kpi)
    ]
    res = detect_anomalies_from_records(records, kpi="test_kpi")
    assert res.kpi == "test_kpi"
    assert len(res.index) == len(spiky_df)


def test_csv_interface(tmp_path, spiky_df):
    p = tmp_path / "series.csv"
    spiky_df.to_csv(p, index=False)
    res = detect_anomalies_from_csv(str(p), value_col="kpi")
    assert len(res.index) == len(spiky_df)


def test_run_detector_dispatch(spiky_df):
    records = [
        {"timestamp": ts, "value": v}
        for ts, v in zip(spiky_df.DATETIME_KEY, spiky_df.kpi)
    ]
    res = run_detector("seasonal_anomaly", records)
    assert res.num_active_detectors > 0


def test_run_detector_trend_change_dispatch(spiky_df):
    records = [
        {"timestamp": ts, "value": v}
        for ts, v in zip(spiky_df.DATETIME_KEY, spiky_df.kpi)
    ]
    res = run_detector("trend_change", records)
    assert hasattr(res, "changepoints")


def test_run_detector_unknown_type():
    with pytest.raises(ValueError):
        run_detector("nonexistent", [])


def test_empty_dataframe():
    empty = pd.DataFrame({"DATETIME_KEY": pd.DatetimeIndex([]), "kpi": []})
    res = detect_anomalies(empty, value_col="kpi")
    assert len(res.index) == 0
    assert res.anomalous.shape[0] == 0


def test_anomalous_dataframe_shape(spiky_df):
    res = detect_anomalies(spiky_df, value_col="kpi")
    anom = res.anomalous
    expected_cols = {
        "DATETIME_KEY", "kpi", "value", "baseline", "score",
        "vote", "num_detectors", "detectors",
    }
    assert expected_cols.issubset(anom.columns)