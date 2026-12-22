"""Run the whole Data Center Alley study.

    python main.py              # real data (downloads into ./dc_load)
    python main.py --smoke      # simulated data with planted effects, no downloads
    python main.py --root DIR   # keep data and outputs in DIR

Environment variables DC_SMOKE_TEST=1 and DC_ROOT=DIR do the same as the flags.
"""
import argparse
import os
from pathlib import Path

from dcload import data, figures, forecast, headroom, measure, report, weather
from dcload.synthetic import make_synthetic


def paths(root):
    """Output, figure and cache folders under root (created if missing)."""
    root = Path(root)
    out, fig, cache = root / "outputs", root / "outputs" / "figures", root / "cache"
    for d in (out, fig, cache):
        d.mkdir(parents=True, exist_ok=True)
    return out, fig, cache


def run(smoke=False, root=None):
    """Load data, run Parts A-C, draw figures and write the memo; return each part's results."""
    root = root or ("dc_load_smoke" if smoke else "dc_load")
    out, fig, cache = paths(root)
    print(f"SMOKE={smoke}  ROOT={root}")

    syn = make_synthetic() if smoke else None
    zone_hourly, pjm_hourly = data.load_demand(syn, cache)
    zones = sorted(zone_hourly["zone"].unique())
    print(f"{len(zones)} zones: {zones}")
    print(f"Zone data {zone_hourly['ts_utc'].min():%Y-%m-%d} to {zone_hourly['ts_utc'].max():%Y-%m-%d}; "
          f"PJM data to {pjm_hourly['ts_utc'].max():%Y-%m-%d}")
    wx_daily = weather.load_weather(zones, syn, cache)
    print(f"Daily temperatures: {len(wx_daily):,} zone-days")

    print("\n=== Part A: extra load ===")
    A = measure.run(zone_hourly, wx_daily, out, smoke)

    print("\n=== Part B: day-ahead forecast ===")
    wx_fc, source = weather.load_forecast_weather(syn, cache)
    print(f"Forecast temperatures: {len(wx_fc):,} rows, source = {source}")
    B = forecast.run(A, pjm_hourly, wx_fc, source, out, months=4 if smoke else 12, n_trees=200 if smoke else 400)

    print("\n=== Part C: headroom ===")
    C = headroom.run(A, B["pjm_series"], out)

    figures.make_all(A, B, C, fig, smoke)
    report.write(A, B, C, out, smoke)
    return {"A": A, "B": B, "C": C}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="simulated data, no downloads")
    ap.add_argument("--root", help="folder for downloads and outputs")
    args = ap.parse_args()
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")  # save figures without opening windows
    run(smoke=args.smoke or os.environ.get("DC_SMOKE_TEST", "0") == "1",
        root=args.root or os.environ.get("DC_ROOT"))
