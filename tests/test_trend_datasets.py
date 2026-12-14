"""Evaluate the PELT trend-change detector on downloaded datasets with known
ground-truth anomaly windows, and produce visual reports.

Run:  uv run pytest tests/test_trend_datasets.py -v -s
Plots land in data/plots/trend_*.png; summary in data/plots/trend_report.html.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomaly_det_api.functions import detect_trend_changes_from_df
from scripts.download_data import DATA_DIR, GROUND_TRUTH

PLOT_DIR = DATA_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Files with sustained (collective) anomalies — the trend detector's target case.
TREND_FILES = [
    "art_monday_collective_anomaly_down.csv",
    "art_wednesday_collective_anomaly_up.csv",
]


def _load(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / name, parse_dates=["timestamp"])
    return df.rename(columns={"timestamp": "DATETIME_KEY", "value": "kpi"})


def _plot_trend(name: str, df, res) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    ts = df["DATETIME_KEY"]
    vals = df["kpi"]

    ax = axes[0]
    ax.plot(ts, vals, lw=0.6, color="steelblue", label="series")

    # ground-truth windows (green)
    for start, end in GROUND_TRUTH[name]:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="green",
                   alpha=0.25, label="ground truth anomaly")

    # changepoints: significant = red vertical lines, others = grey dashed
    for cp in res.changepoints:
        color = "red" if cp.significant else "grey"
        ls = "-" if cp.significant else "--"
        ax.axvline(cp.timestamp, color=color, ls=ls, lw=1.2, alpha=0.8)

    # annotate significant changepoints with direction + delta
    for cp in res.significant_changepoints:
        arrow = "↑" if cp.direction == "up" else "↓"
        ax.annotate(
            f"{arrow} {cp.delta_mean:+.0f}",
            xy=(cp.timestamp, vals.max()),
            xytext=(0, 8), textcoords="offset points",
            ha="center", fontsize=9, color="red", fontweight="bold",
        )

    ax.set_title(
        f"{name} — {res.n_changepoints} changepoints "
        f"({len(res.significant_changepoints)} significant) | "
        f"model={res.model} pen={res.penalty}"
    )
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylabel("value")

    # bottom: residual with segment means
    ax2 = axes[1]
    ax2.plot(ts, res.residual, lw=0.5, color="gray", label="residual (value - baseline)")
    segs = res.segments()
    if len(segs):
        for _, r in segs.iterrows():
            ax2.hlines(r["mean_residual"], r["start"], r["end"],
                       color="darkorange", lw=1.5, alpha=0.8)
    ax2.axhline(0, color="black", lw=0.5)
    ax2.set_title("residual + per-segment means (orange)", fontsize=9)
    ax2.legend(loc="upper left", fontsize=8)

    fig.autofmt_xdate()
    out = PLOT_DIR / f"trend_{name.replace('.csv', '')}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def _write_html_report(results: list[dict]) -> Path:
    rows = []
    for r in results:
        m = r["res"]
        cps = "\n".join(
            f"<li>{cp.timestamp} — {cp.direction} Δ{cp.delta_mean:+.1f} "
            f"{'✅ significant' if cp.significant else '(not significant)'}</li>"
            for cp in m.changepoints
        ) or "<li>none</li>"
        rows.append(f"""
        <div class="card">
          <h2>{r['name']}</h2>
          <p>{m.n_changepoints} changepoints, {len(m.significant_changepoints)} significant
             | model={m.model}, penalty={m.penalty}, min_size={m.min_size}</p>
          <ul>{cps}</ul>
          <img src="{r['plot'].name}" style="max-width:100%"/>
        </div>""")
    html = f"""<html><head><title>AnomalyDetAPI trend-change report</title>
    <style>body{{font-family:sans-serif;margin:24px}} .card{{margin-bottom:40px;
    border:1px solid #ddd;border-radius:8px;padding:16px}}</style></head>
    <body><h1>AnomalyDetAPI — trend-change (PELT) evaluation</h1>{''.join(rows)}</body></html>"""
    out = PLOT_DIR / "trend_report.html"
    out.write_text(html)
    return out


@pytest.mark.parametrize("name", TREND_FILES)
def test_trend_dataset(name):
    df = _load(name)
    res = detect_trend_changes_from_df(df, value_col="kpi", min_size=48, penalty=15)
    plot_path = _plot_trend(name, df, res)

    print(f"\n=== {name} ===")
    print(f"  changepoints={res.n_changepoints} significant={len(res.significant_changepoints)}")
    for cp in res.changepoints:
        print(f"   {cp.timestamp} Δ={cp.delta_mean:+.1f} {cp.direction} sig={cp.significant}")

    assert res.failed is None
    # The known anomaly window must contain at least one significant changepoint
    gt_windows = GROUND_TRUTH[name]
    hit = any(
        cp.significant and any(
            pd.Timestamp(s) <= cp.timestamp <= pd.Timestamp(e) for s, e in gt_windows
        )
        for cp in res.changepoints
    )
    assert hit, f"{name}: no significant changepoint inside the GT anomaly window"


def test_normal_week_no_false_trends():
    """A clean week must not produce significant changepoints."""
    df = _load("art_normal_week.csv")
    res = detect_trend_changes_from_df(df, value_col="kpi", min_size=48, penalty=15)
    assert res.failed is None
    assert len(res.significant_changepoints) == 0, (
        f"false trends on clean data: {res.significant_changepoints}"
    )


def test_trend_report():
    results = []
    for name in TREND_FILES:
        df = _load(name)
        res = detect_trend_changes_from_df(df, value_col="kpi", min_size=48, penalty=15)
        plot_path = _plot_trend(name, df, res)
        results.append({"name": name, "res": res, "plot": plot_path})
    report = _write_html_report(results)
    print(f"\nTrend report written to {report}")
    assert report.exists()