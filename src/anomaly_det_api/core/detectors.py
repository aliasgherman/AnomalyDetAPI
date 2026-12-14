"""Seasonal ensemble anomaly detection for a single KPI timeseries.

Design notes:

* No dependency on any external logger / DB helpers — failures are
  collected per-detector instead of logged globally.
* The detector registry (``DETECTORS``) is the extension point: a future
  trend-change detector only needs to register a ``(flag, score)`` function
  here and it becomes available everywhere (functions + API) automatically.

Detector contract
-----------------
Each detector is ``fn(values, index, **kwargs) -> (flags, scores)`` where:

* ``flags``  : bool array aligned to the input rows — True = anomalous
* ``scores`` : float in [0, 1] normalized severity, 0 when not flagged

The ensemble reports a timestamp as anomalous only when BOTH hold:

1. at least ``max(min_agree, round(vote_threshold * n_active))`` detectors that
   actually returned a score agree on it, and
2. the move matches ``direction`` relative to the seasonal baseline
   (``lower_is_better`` -> spikes only; ``higher_is_better`` -> drops only), and
3. the timestamp is outside the warmup region (first ``warmup_ratio`` of window).

The seven detectors:

    hour_baseline      hour-of-day + weekend MAD z-score
    rolling_hour       rolling same-hour robust z-score
    stl                STL residual robust z-score
    localoutlierfactor LocalOutlierFactor on time features + value
    isolation_forest   IsolationForest on time features + value
    holt_winters       Holt-Winters forecast residual robust z-score
    xgboost            XGBoost lag-feature residual robust z-score
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (default thresholds)
# ---------------------------------------------------------------------------
WARMUP_RATIO = 0.3
DEFAULT_VOTE_THRESHOLD = 0.5       # fraction of active detectors that must agree
DEFAULT_MIN_AGREE = 2              # absolute minimum detectors that must agree
Z_THRESH_BASELINE = 3.5
Z_THRESH_ROLLING = 3.5
Z_THRESH_STL = 3.5
Z_THRESH_FORECAST = 3.0
Z_THRESH_XGB = 3.0
LOF_CONTAMINATION = 0.03
IF_CONTAMINATION = 0.03
XGB_MIN_OBS = 200                 # lag-based XGBoost needs enough history
XGB_MIN_TRAIN = 100
MIN_OBS_FIT = 10                  # generic minimum to fit a seasonal model
PERIODS_PER_DAY = 1440

DETECTOR_NAMES = [
    "hour_baseline",
    "rolling_hour",
    "stl",
    "localoutlierfactor",
    "isolation_forest",
    "holt_winters",
    "xgboost",
]


# ---------------------------------------------------------------------------
# Frequency helpers
# ---------------------------------------------------------------------------
def _infer_periods_per_day(index: pd.Index, default: int = 24) -> int:
    """Return how many periods fit in one day for a datetime index.

    Robust against pandas version differences in :func:`pandas.infer_freq`.
    Defaults to hourly (24) when inference fails.
    """
    try:
        freq = pd.infer_freq(index)
        if freq is None:
            return default
        offset = pd.tseries.frequencies.to_offset(freq)
        minutes = int(np.round(offset.n * offset.nanos / 1e9 / 60))
        if minutes > 0 and PERIODS_PER_DAY % minutes == 0:
            return PERIODS_PER_DAY // minutes
    except Exception:
        return default
    return default


# ---------------------------------------------------------------------------
# Seasonal baseline (hour-of-day + weekend)
# ---------------------------------------------------------------------------
def _weekend_flags(index) -> np.ndarray:
    dow = np.asarray(index.dayofweek)
    return np.isin(dow, [5, 6])


def seasonal_baseline(
    index: pd.DatetimeIndex,
    values: np.ndarray,
) -> np.ndarray:
    """Median of the same (hour-of-day, weekend) across the window, per row.

    Rows whose (hour, weekend) bin has no data fall back to the global median.
    Returned array is aligned to ``index`` and finite everywhere.
    """
    hours = index.hour.to_numpy()
    wk = _weekend_flags(index)
    vals = np.asarray(values, dtype=float)
    valid = ~np.isnan(vals)
    base = np.full(len(vals), np.nan, dtype=float)

    group = pd.DataFrame({"hour": hours, "wk": wk, "val": vals})
    if valid.any():
        per = group.loc[valid].groupby(["hour", "wk"])["val"].median()
        gmed = float(np.median(vals[valid]))
        per_map = {(int(h), int(w)): v for (h, w), v in per.items()}
        base = np.array(
            [
                per_map.get((int(h), int(w)), gmed)
                for h, w in zip(hours, wk)
            ],
            dtype=float,
        )
    else:
        base[:] = 0.0
    return base


# ---------------------------------------------------------------------------
# Individual detectors.
# Each returns a (flag, score) tuple of numpy arrays aligned to the input order.
# All are guarded so a detector that cannot fit simply returns zeros.
# ---------------------------------------------------------------------------
def _norm(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    s = np.maximum(np.nan_to_num(s, nan=0.0), 0.0)
    m = s.max()
    if m == 0 or not np.isfinite(m):
        return np.zeros_like(s)
    return s / m


def _det_hour_baseline(values, index, z_thresh=Z_THRESH_BASELINE):
    hours = index.hour.to_numpy()
    wk = _weekend_flags(index)
    group = pd.DataFrame({"hour": hours, "wk": wk, "val": values})
    med = group.groupby(["hour", "wk"])["val"].transform("median")
    mad = group.groupby(["hour", "wk"])["val"].transform(
        lambda x: np.median(np.abs(x - np.median(x)))
    )
    denom = 1.4826 * mad
    z = (values - med) / denom
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    score = np.abs(z)
    flag = score > z_thresh
    return flag, _norm(np.where(flag, score, 0.0))


def _det_rolling_hour(values, index, window=7, z_thresh=Z_THRESH_ROLLING):
    s = pd.Series(values, index=index)
    hours = index.hour
    wk = pd.Series(_weekend_flags(index), index=index)
    roll_med = s.groupby([hours, wk]).transform(
        lambda x: x.rolling(window, min_periods=3).median()
    )

    def _roll_mad(x):
        med = np.median(x)
        return np.median(np.abs(x - med))

    roll_mad = s.groupby([hours, wk]).transform(
        lambda x: x.rolling(window, min_periods=3).apply(_roll_mad, raw=True)
    )
    z = (s - roll_med) / (1.4826 * roll_mad)
    z = z.fillna(0.0).clip(upper=10.0).to_numpy()
    score = np.abs(z)
    flag = score > z_thresh
    return flag, _norm(np.where(flag, score, 0.0))


def _det_stl(values, index, z_thresh=Z_THRESH_STL):
    period = _infer_periods_per_day(index)
    s = pd.Series(values, index=index).dropna()
    if len(s) < max(10, 2 * period):
        flag = np.zeros(len(values), dtype=bool)
        return flag, np.zeros(len(values))
    try:
        from statsmodels.tsa.seasonal import STL

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = STL(s, period=period, robust=True).fit()
        resid = res.resid.to_numpy()
    except Exception:
        flag = np.zeros(len(values), dtype=bool)
        return flag, np.zeros(len(values))
    mad = np.median(np.abs(resid - np.median(resid)))
    if mad == 0 or np.isnan(mad):
        flag = np.zeros(len(values), dtype=bool)
        return flag, np.zeros(len(values))
    rs = np.abs(resid / (1.4826 * mad))
    full = np.zeros(len(index))
    full[index.get_indexer(s.index)] = rs
    flag = full > z_thresh
    return flag, _norm(np.nan_to_num(full))


def _base_time_features(index):
    hour = index.hour.to_numpy()
    wk = _weekend_flags(index)
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "is_weekend": wk,
        }
    )


def _det_localoutlierfactor(values, index, contamination=LOF_CONTAMINATION, n_neighbors=20):
    from sklearn.neighbors import LocalOutlierFactor

    n = len(values)
    if n < n_neighbors + 5:
        return np.zeros(n, dtype=bool), np.zeros(n)
    X = _base_time_features(index)
    X["value"] = np.nan_to_num(values, nan=0.0)
    try:
        model = LocalOutlierFactor(
            n_neighbors=n_neighbors, contamination=contamination, n_jobs=-1
        )
        y_pred = model.fit_predict(X)
        score = -model.negative_outlier_factor_
    except Exception:
        return np.zeros(n, dtype=bool), np.zeros(n)
    flag = y_pred == -1
    return flag, _norm(score)


def _det_isolation_forest(values, index, contamination=IF_CONTAMINATION):
    from sklearn.ensemble import IsolationForest

    n = len(values)
    X = _base_time_features(index)
    X["value"] = np.nan_to_num(values, nan=0.0)
    try:
        model = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        model.fit(X)
        score = -model.score_samples(X)
        thresh = np.percentile(score, 100 * (1 - contamination))
    except Exception:
        return np.zeros(n, dtype=bool), np.zeros(n)
    flag = score > thresh
    return flag, _norm(score)


def _det_holt_winters(values, index, z_thresh=Z_THRESH_FORECAST):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    period = _infer_periods_per_day(index)
    s = pd.Series(values, index=index).dropna()
    if len(s) < max(10, 2 * period):
        return np.zeros(len(values), dtype=bool), np.zeros(len(values))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                s, trend="add", seasonal="add", seasonal_periods=period
            ).fit(optimized=True)
        fitted = np.asarray(model.fittedvalues)
    except Exception:
        return np.zeros(len(values), dtype=bool), np.zeros(len(values))
    if len(fitted) != len(s):
        return np.zeros(len(values), dtype=bool), np.zeros(len(values))
    error = s.to_numpy() - fitted
    mad = np.median(np.abs(error - np.median(error)))
    if mad == 0 or np.isnan(mad):
        return np.zeros(len(values), dtype=bool), np.zeros(len(values))
    rs = np.abs(error / (1.4826 * mad))
    full = np.zeros(len(index))
    full[index.get_indexer(s.index)] = rs
    flag = full > z_thresh
    return flag, _norm(np.nan_to_num(full))


def _det_xgboost(values, index, z_thresh=Z_THRESH_XGB):
    from xgboost import XGBRegressor

    s = pd.Series(values, index=index).dropna()
    if len(s) < XGB_MIN_OBS:
        return np.zeros(len(values), dtype=bool), np.zeros(len(values))

    x = pd.Series(s).shift(1)
    x_24 = s.shift(24)
    x_168 = s.shift(168)
    sidx = pd.DatetimeIndex(s.index)  # subset of the original, after dropna
    dow_s = sidx.dayofweek
    data = pd.DataFrame(
        {
            "lag1": x,
            "lag24": x_24,
            "lag168": x_168,
            "hour": sidx.hour,
            "dow": dow_s,
            "is_fri": (dow_s == 4).astype(int),
            "is_sat": (dow_s == 5).astype(int),
        }
    )
    X = data.copy()
    X["y"] = s
    X = X.dropna()
    if len(X) < XGB_MIN_TRAIN:
        return np.zeros(len(values), dtype=bool), np.zeros(len(values))
    Xf = X.drop(columns=["y"])
    y = X["y"]
    try:
        model = XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=91,
            n_jobs=-1,
        )
        model.fit(Xf, y)
        pred = model.predict(Xf)
    except Exception:
        return np.zeros(len(values), dtype=bool), np.zeros(len(values))
    error = y.to_numpy() - pred
    med = np.median(error)
    mad = np.median(np.abs(error - med))
    if mad == 0:
        mad = float(np.std(error)) or 1.0
    if np.isnan(mad):
        return np.zeros(len(values), dtype=bool), np.zeros(len(values))
    rs = np.abs((error - med) / (1.4826 * mad))
    full = np.zeros(len(index))
    full[index.get_indexer(X.index)] = rs
    flag = full > z_thresh
    return flag, _norm(np.nan_to_num(full))


#: Registry of all available detectors. Extension point: register new
#: detection algorithms here (e.g. a future ``trend_change`` detector) and they
#: become available to both the plain functions and the API automatically.
DETECTORS: Dict[str, Callable] = {
    "hour_baseline": _det_hour_baseline,
    "rolling_hour": _det_rolling_hour,
    "stl": _det_stl,
    "localoutlierfactor": _det_localoutlierfactor,
    "isolation_forest": _det_isolation_forest,
    "holt_winters": _det_holt_winters,
    "xgboost": _det_xgboost,
}


def default_detectors(exclude: Iterable[str] = (), include: Optional[Iterable[str]] = None) -> dict:
    """Return the detector function dict, honouring a per-KPI subset.

    ``include`` selects a subset (comma/semicolon separated string or list).
    Blank / None means all registered detectors. ``exclude`` additionally
    removes names (used to toggle XGBoost/Holt-Winters off).
    """
    if include is not None:
        if isinstance(include, str):
            wanted = [
                t.strip()
                for t in include.replace(";", ",").split(",")
                if t.strip()
            ]
        else:
            wanted = [str(w).strip() for w in include]
        wanted = [w for w in wanted if w in DETECTORS]
    else:
        wanted = list(DETECTORS.keys())
    exclude = {e for e in (exclude or [])}
    return {k: v for k, v in DETECTORS.items() if k in wanted and k not in exclude}


# ---------------------------------------------------------------------------
# Warmup
# ---------------------------------------------------------------------------
def warmup_cutoff(index: pd.DatetimeIndex, warmup_ratio: float = WARMUP_RATIO):
    """Return the earliest timestamp that is *outside* the warmup region."""
    if warmup_ratio <= 0:
        return index.min()
    times = index.sort_values().unique()
    if len(times) == 0:
        return index.min()
    cutoff_idx = int(len(times) * warmup_ratio)
    cutoff_idx = min(cutoff_idx, len(times) - 1)
    return times[cutoff_idx]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class KPIDetectionResult:
    kpi: str
    index: pd.DatetimeIndex
    values: np.ndarray
    baseline: np.ndarray
    scores: pd.DataFrame           # columns = active detector names
    votes: np.ndarray
    num_active_detectors: int
    anomalous_mask: np.ndarray
    voted_detectors: dict          # position -> list of detector names that voted
    direction: str = "lower_is_better"
    failed_detectors: Dict[str, str] = field(default_factory=dict)  # name -> error

    @property
    def anomalous(self) -> pd.DataFrame:
        idx = self.index[self.anomalous_mask]
        return pd.DataFrame(
            {
                "DATETIME_KEY": pd.Index(idx),
                "kpi": self.kpi,
                "value": self.values[self.anomalous_mask],
                "baseline": self.baseline[self.anomalous_mask],
                "score": self.scores.loc[self.index[self.anomalous_mask]].mean(axis=1).values
                if self.num_active_detectors
                else np.zeros(idx.size),
                "vote": self.votes[self.anomalous_mask],
                "num_detectors": [
                    self.num_active_detectors
                ]
                * idx.size,
                "detectors": [
                    self.voted_detectors[i]
                    for i in np.where(self.anomalous_mask)[0]
                ],
            }
        )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def detect_seasonal_anomalies(
    df: pd.DataFrame,
    value_col: str,
    datetime_col: str = "DATETIME_KEY",
    kpi: Optional[str] = None,
    detectors: Optional[dict] = None,
    direction: str = "lower_is_better",
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD,
    min_agree: int = DEFAULT_MIN_AGREE,
    warmup_ratio: float = WARMUP_RATIO,
) -> KPIDetectionResult:
    """Run the seasonal ensemble on a single KPI series and return a result.

    Parameters
    ----------
    df : DataFrame with a datetime column ``datetime_col`` and a numeric KPI
        column ``value_col``.
    value_col : name of the KPI column.
    kpi : label for the KPI (falls back to ``value_col``).
    detectors : optional pre-built dict of detectors (see :func:`default_detectors`).
    direction : ``lower_is_better`` keeps spikes (value above baseline) only;
        ``higher_is_better`` keeps drops (value below baseline) only.

    A timestamp is reported as anomalous only when **both** hold:
      * at least ``max(min_agree, round(vote_threshold * active_detectors))``
        detectors that actually returned a score agree on it, and
      * the move matches the catalog direction relative to the seasonal baseline.
    Warmup (first ``warmup_ratio`` of the window) is not reported.
    """
    if df is None or len(df) == 0 or value_col not in df.columns:
        idx = pd.DatetimeIndex([])
        return KPIDetectionResult(
            kpi=kpi or value_col,
            index=idx,
            values=np.zeros(0),
            baseline=np.zeros(0),
            scores=pd.DataFrame(),
            votes=np.zeros(0),
            num_active_detectors=0,
            anomalous_mask=np.zeros(0, dtype=bool),
            voted_detectors={},
            direction=direction,
        )

    d = df[[datetime_col, value_col]].copy()
    d[datetime_col] = pd.to_datetime(d[datetime_col])
    d = d.dropna(subset=[value_col]).sort_values(datetime_col)
    index = pd.DatetimeIndex(d[datetime_col])
    values = d[value_col].astype(float).to_numpy()
    kpi = kpi or value_col

    if detectors is None:
        detectors = default_detectors()

    n = len(index)
    score_matrix: Dict[str, tuple] = {}
    failed: Dict[str, str] = {}
    for name, func in detectors.items():
        try:
            flag, score = func(values, index)
            flag = np.asarray(flag).reshape(-1)
            score = np.asarray(score).reshape(-1)
            if len(flag) != n or len(score) != n:
                failed[name] = "detector returned misaligned output"
                continue
            score_matrix[name] = (flag, score)
        except Exception as e:  # a broken detector must not kill the ensemble
            failed[name] = str(e)
            logger.exception("Detector '%s' for KPI '%s' failed: %s", name, kpi, e)

    active = [nm for nm in score_matrix if score_matrix[nm][0].any()]
    votes = np.zeros(n, dtype=int)
    score_sum = np.zeros(n, dtype=float)
    voted = {i: [] for i in range(n)}
    for name in active:
        flag, score = score_matrix[name]
        votes[flag] += 1
        score_sum[flag] += score[flag]
        for pos in np.where(flag)[0]:
            voted[pos].append(name)

    num_active = len(active)
    # average score over active detectors (missing ones count as 0 in denominator
    # so a point only flagged by one of many detectors gets a low combined score)
    mean_score = (score_sum / max(num_active, 1))

    scores_df = pd.DataFrame(
        {name: score_matrix[name][1] for name in score_matrix}, index=index
    )

    # vote gate
    if num_active > 0:
        required = max(
            min_agree,
            int(round(vote_threshold * num_active)),
        )
        vote_ok = votes >= required
    else:
        vote_ok = np.zeros(n, dtype=bool)

    # seasonal baseline
    baseline = seasonal_baseline(index, values)

    # direction gate
    if direction == "higher_is_better":
        dir_ok = values < baseline  # drops
    else:
        dir_ok = values > baseline  # spikes
    # allow exact-zero MAD baselines where value differs
    dir_ok = dir_ok | (~np.isfinite(baseline) & (values != 0))

    # warmup gate
    cutoff = warmup_cutoff(index, warmup_ratio)
    warm_ok = index >= cutoff

    anomalous_mask = vote_ok & dir_ok & warm_ok

    return KPIDetectionResult(
        kpi=kpi,
        index=index,
        values=values,
        baseline=baseline,
        scores=scores_df,
        votes=votes,
        num_active_detectors=num_active,
        anomalous_mask=anomalous_mask,
        voted_detectors=voted,
        direction=direction,
        failed_detectors=failed,
    )