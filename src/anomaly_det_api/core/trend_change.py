"""Trend-change (changepoint) detection for a single timeseries.

Uses the ``ruptures`` PELT algorithm on the **seasonal residual** of the series
(value minus the hour-of-day + weekend baseline from :mod:`detectors`), so that
strong daily/weekly seasonality does not produce spurious changepoints every
day. Each detected changepoint boundaries a *trend segment*; segments whose mean
differs materially from the global residual mean are reported as trend changes.

Design notes
------------
* PELT is exact optimal-partitioning with a penalty; higher ``pen`` -> fewer,
  more significant changepoints. Default tuned on the project's test datasets.
* ``min_size`` guards against degenerate tiny segments (in samples).
* The detector returns a :class:`TrendChangeResult` with per-changepoint
  diagnostics: position, timestamp, segment means, slope direction and
  significance vs. the global residual distribution.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from anomaly_det_api.core.detectors import seasonal_baseline

logger = logging.getLogger(__name__)


def _strong_baseline(index: pd.DatetimeIndex, values: np.ndarray) -> np.ndarray:
    """Hour-of-day + day-of-week median baseline.

    Stronger than the seasonal ensemble's (hour, weekend) baseline: it also
    removes day-of-week effects, which matters for datasets with weekly
    periodicity. Falls back to the global median for empty bins.
    """
    df = pd.DataFrame({"hour": index.hour.to_numpy(), "dow": index.dayofweek.to_numpy(),
                       "val": np.asarray(values, dtype=float)})
    valid = ~np.isnan(df["val"].to_numpy())
    if not valid.any():
        return np.zeros(len(values))
    per = df.loc[valid].groupby(["hour", "dow"])["val"].median()
    gmed = float(np.median(df.loc[valid, "val"]))
    per_map = {(int(h), int(d)): v for (h, d), v in per.items()}
    out = np.array(
        [per_map.get((int(h), int(d)), gmed) for h, d in zip(df["hour"], df["dow"])],
        dtype=float,
    )
    return out

# ---------------------------------------------------------------------------
# Defaults (tuned on art_*_collective_anomaly datasets)
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "rbf"          # ruptures cost model: rbf | l2 | normal | ...
DEFAULT_PENALTY = 15.0         # PELT penalty (higher = fewer changepoints)
DEFAULT_MIN_SIZE = 48          # minimum segment length in samples
MIN_POINTS_FIT = 60            # below this, PELT is not run
SEGMENT_SIGNIFICANCE_Z = 2.0   # |segment mean - global mean| / robust sigma


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class Changepoint:
    position: int                       # index into the (sorted) series
    timestamp: pd.Timestamp
    segment_start: pd.Timestamp         # start of the segment this cp ends
    segment_end: pd.Timestamp           # end of the segment (next cp or series end)
    segment_mean_before: float          # residual mean of the segment before cp
    segment_mean_after: float           # residual mean of the segment after cp
    delta_mean: float                   # after - before
    direction: str                      # "up" | "down" | "flat"
    significant: bool                   # passes the significance gate


@dataclass
class TrendChangeResult:
    kpi: str
    index: pd.DatetimeIndex
    values: np.ndarray
    residual: np.ndarray                # values - seasonal baseline
    global_mean: float                  # mean of residual
    robust_sigma: float                 # 1.4826 * MAD of residual
    changepoints: List[Changepoint] = field(default_factory=list)
    n_changepoints: int = 0
    model: str = DEFAULT_MODEL
    penalty: float = DEFAULT_PENALTY
    min_size: int = DEFAULT_MIN_SIZE
    failed: Optional[str] = None        # error message if PELT could not run

    @property
    def significant_changepoints(self) -> List[Changepoint]:
        return [cp for cp in self.changepoints if cp.significant]

    def segments(self) -> pd.DataFrame:
        """DataFrame describing each trend segment between changepoints."""
        rows = []
        bounds = [0] + [cp.position for cp in self.changepoints] + [len(self.index)]
        for i in range(len(bounds) - 1):
            lo, hi = bounds[i], bounds[i + 1]
            seg_res = self.residual[lo:hi]
            rows.append(
                {
                    "segment": i,
                    "start": self.index[lo],
                    "end": self.index[hi - 1] if hi > lo else self.index[lo],
                    "n_points": hi - lo,
                    "mean_value": float(self.values[lo:hi].mean()),
                    "mean_residual": float(seg_res.mean()) if len(seg_res) else 0.0,
                    "slope": _segment_slope(self.values[lo:hi], self.index[lo:hi]),
                }
            )
        return pd.DataFrame(rows)


def _segment_slope(values: np.ndarray, index: pd.DatetimeIndex) -> float:
    """Least-squares slope of the segment (per hour), 0.0 if too short."""
    if len(values) < 3:
        return 0.0
    t = (index - index[0]).total_seconds().to_numpy() / 3600.0
    if t.max() == t.min():
        return 0.0
    slope, _ = np.polyfit(t, values, 1)
    return float(slope)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def _has_daily_seasonality(index: pd.DatetimeIndex, values: np.ndarray) -> bool:
    """Heuristic: does the series show a meaningful hour-of-day pattern?

    Compares the spread of per-hour medians against the within-hour noise.
    Returns False for flat/noisy series (where an artificial baseline would
    create spurious changepoints).
    """
    if len(values) < 48:
        return False
    df = pd.DataFrame({"hour": index.hour.to_numpy(), "val": np.asarray(values, float)})
    hour_medians = df.groupby("hour")["val"].median()
    if len(hour_medians) < 12:
        return False
    # spread between hour medians vs typical within-hour deviation
    spread = float(hour_medians.max() - hour_medians.min())
    within = float(df["val"].sub(df["hour"].map(hour_medians)).abs().median())
    if within <= 0:
        return spread > 0
    return spread / within > 2.0


def detect_trend_changes(
    df: pd.DataFrame,
    value_col: str,
    datetime_col: str = "DATETIME_KEY",
    kpi: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    penalty: float = DEFAULT_PENALTY,
    min_size: int = DEFAULT_MIN_SIZE,
    significance_z: float = SEGMENT_SIGNIFICANCE_Z,
    remove_seasonality: bool = True,
) -> TrendChangeResult:
    """Run PELT changepoint detection on the seasonal residual of a series.

    Parameters
    ----------
    df : DataFrame with ``datetime_col`` and numeric ``value_col``.
    value_col / datetime_col : column names.
    kpi : label for the series.
    model : ruptures cost model (``rbf``, ``l2``, ``normal``, ...).
    penalty : PELT penalty — higher means fewer/more-significant changepoints.
    min_size : minimum segment length in samples.
    significance_z : a changepoint is *significant* when the mean shift between
        adjacent segments exceeds ``significance_z`` robust sigmas of the
        residual. Non-significant ones are still reported (flagged False).
    remove_seasonality : subtract the hour-of-day + weekend baseline before
        running PELT (recommended for series with daily/weekly cycles; set
        False for already-detrended or non-seasonal series). When True and the
        series shows no measurable hour-of-day pattern, seasonality removal is
        skipped automatically (logged in ``failed`` as a note).

    Returns
    -------
    TrendChangeResult
        ``res.changepoints`` lists every detected changepoint with segment
        diagnostics; ``res.segments()`` describes the trend segments.
    """
    kpi = kpi or value_col

    if df is None or len(df) == 0 or value_col not in df.columns:
        return TrendChangeResult(
            kpi=kpi,
            index=pd.DatetimeIndex([]),
            values=np.zeros(0),
            residual=np.zeros(0),
            global_mean=0.0,
            robust_sigma=0.0,
            failed="empty input",
        )

    d = df[[datetime_col, value_col]].copy()
    d[datetime_col] = pd.to_datetime(d[datetime_col])
    d = d.dropna(subset=[value_col]).sort_values(datetime_col)
    index = pd.DatetimeIndex(d[datetime_col])
    values = d[value_col].astype(float).to_numpy()

    if len(values) < MIN_POINTS_FIT:
        return TrendChangeResult(
            kpi=kpi,
            index=index,
            values=values,
            residual=np.zeros(len(values)),
            global_mean=float(values.mean()) if len(values) else 0.0,
            robust_sigma=0.0,
            failed=f"need at least {MIN_POINTS_FIT} points (got {len(values)})",
        )

    # Seasonal residual removes daily/weekly cycles, so PELT only sees the trend.
    # Skipped when remove_seasonality=False, or automatically when the series
    # shows no measurable hour-of-day pattern (an artificial baseline on a flat
    # series would create spurious changepoints).
    seasonality_note = None
    if remove_seasonality and not _has_daily_seasonality(index, values):
        remove_seasonality = False
        seasonality_note = "no daily seasonality detected; PELT run on raw values"

    if remove_seasonality:
        baseline = _strong_baseline(index, values)
        residual = values - baseline
    else:
        baseline = np.full(len(values), float(np.mean(values)))
        residual = values - baseline

    med = float(np.median(residual))
    mad = float(np.median(np.abs(residual - med)))
    global_mean = float(np.mean(residual))

    # Robust noise scale estimated from first differences: level shifts cancel
    # out in diff(), so sigma reflects the local noise, not the trend itself.
    if len(residual) > 2:
        diffs = np.diff(residual)
        d_med = float(np.median(diffs))
        d_mad = float(np.median(np.abs(diffs - d_med)))
        robust_sigma = 1.4826 * d_mad * np.sqrt(2) if d_mad > 0 else 0.0
    else:
        robust_sigma = 0.0
    if robust_sigma <= 0:
        robust_sigma = float(np.std(residual)) or 1.0

    try:
        import ruptures as rpt

        algo = rpt.Pelt(model=model, min_size=min_size).fit(residual)
        bkps = algo.predict(pen=penalty)
    except Exception as e:  # PELT failure must not crash the caller
        logger.exception("PELT failed for KPI '%s': %s", kpi, e)
        return TrendChangeResult(
            kpi=kpi,
            index=index,
            values=values,
            residual=residual,
            global_mean=global_mean,
            robust_sigma=robust_sigma,
            model=model,
            penalty=penalty,
            min_size=min_size,
            failed=str(e),
        )

    # ruptures returns segment-end indices; last element is always len(signal)
    positions = [int(b) for b in bkps if b < len(values)]

    changepoints: List[Changepoint] = []
    seg_bounds = [0] + positions  # segment start positions (end excluded)
    for i, pos in enumerate(positions):
        # segment before the changepoint: [seg_bounds[i], pos)
        before = residual[seg_bounds[i]:pos]
        # segment after: [pos, next boundary)
        nxt = positions[i + 1] if i + 1 < len(positions) else len(residual)
        after = residual[pos:nxt]

        mean_before = float(before.mean()) if len(before) else global_mean
        mean_after = float(after.mean()) if len(after) else global_mean
        delta = mean_after - mean_before

        significant = abs(delta) > significance_z * robust_sigma
        direction = "up" if delta > 0 else ("down" if delta < 0 else "flat")

        changepoints.append(
            Changepoint(
                position=pos,
                timestamp=index[pos],
                segment_start=index[seg_bounds[i]],
                segment_end=index[nxt - 1] if nxt > pos else index[pos],
                segment_mean_before=mean_before,
                segment_mean_after=mean_after,
                delta_mean=delta,
                direction=direction,
                significant=significant,
            )
        )

    return TrendChangeResult(
        kpi=kpi,
        index=index,
        values=values,
        residual=residual,
        global_mean=global_mean,
        robust_sigma=robust_sigma,
        changepoints=changepoints,
        n_changepoints=len(changepoints),
        model=model,
        penalty=penalty,
        min_size=min_size,
        failed=seasonality_note,
    )