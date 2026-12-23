"""Figures for all three parts (static PNGs; the dashboard is the interactive version)."""

from pathlib import Path

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .config import BASE_YEAR, CONTROLS, TREATED, TZ
from .headroom import thresholds

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, DARK, LIGHT_BLUE = "#9c9c9c", "#191919", "#b6d5f8"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cccccc", "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#444444",
})


def save(fig, name, fig_dir):
    """Save a figure into outputs/figures and show it."""
    fig.tight_layout()
    fig.savefig(Path(fig_dir) / f"{name}.png", bbox_inches="tight")
    plt.show()
    plt.close(fig)


def end_label(ax, x, y, text, color):
    """Write a series name at the end of its line."""
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=DARK, fontsize=9)


def make_all(A, B, C, fig_dir, smoke=False):
    """Draw the 10 figures into fig_dir."""
    annual, controls, eg, eg_night = A["annual"], A["controls"], A["eg"], A["eg_night"]
    rd, pl, last_year, dom_series = A["rd"], A["pl"], A["last_year"], A["dom_series"]
    fmonthly, fsample = B["fmonthly"], B["fsample"]
    hroom, hroom_year, events, ref_years = C["hroom"], C["hroom_year"], C["events"], C["ref_years"]
    SIM = " (SIMULATED DATA)" if smoke else ""
    SMOKE = smoke
    # 1. weather-normalized load, indexed to 2019
    idx = annual[annual["full_year"]].pivot_table(index="year", columns="zone", values="norm_mw")
    idx = 100 * idx / idx.loc[BASE_YEAR]
    pooled = annual[annual["full_year"] & annual["zone"].isin(controls)].groupby("year")["norm_mw"].sum()
    pooled = 100 * pooled / pooled.loc[BASE_YEAR]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in controls:
        ax.plot(idx.index, idx[c], color=GRAY, lw=0.8, alpha=0.6)
    series = [(TREATED, BLUE)] + [(z, col) for z, col in (("AEP", ORANGE), ("CE", AQUA)) if z in idx]
    for z, col in series:
        ax.plot(idx.index, idx[z], color=col, marker="o", ms=4)
        end_label(ax, idx.index[-1], idx[z].iloc[-1], z, col)
    ax.plot(pooled.index, pooled, color=DARK, lw=2)
    end_label(ax, pooled.index[-1], pooled.iloc[-1], "controls (pooled)", DARK)
    ax.set(title=f"Weather-normalized load, {BASE_YEAR} = 100{SIM}", ylabel="index")
    ax.text(0.01, 0.02, "thin gray lines: each control zone", transform=ax.transAxes, color="#666666", fontsize=8)
    save(fig, "01_normalized_trends", fig_dir)

    # 2. Dominion extra load with uncertainty and the outside check
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(eg["year"], eg["lo"], eg["hi"], color=LIGHT_BLUE, lw=0, label="95% range (resampled controls)")
    ax.plot(eg["year"], eg["excess_mw"], color=BLUE, marker="o", ms=5, label=f"{TREATED} extra load, all hours (ours)")
    ax.plot(eg_night["year"], eg_night["excess_mw"], color=ORANGE, marker="o", ms=4, lw=1.5,
            label="overnight only (1-5 am, mild days): no rooftop-solar effect")
    if not SMOKE and 2025 in set(eg["year"]):
        ax.errorbar([2025.15], [2650], yerr=[[150], [150]], fmt="s", color=DARK, ms=5, capsize=4,
                    label="Dominion's own data-center customers, 2019→2025")
    ax.set(title=f"{TREATED}: load added beyond the control zones' trend{SIM}", ylabel="MW vs 2019")
    ax.legend(loc="upper left")
    save(fig, "02_excess_mw", fig_dir)

    # 3. zone ranking
    r = rd.sort_values("excess_pct_last")
    colors = [BLUE if z == TREATED else (GRAY if z in CONTROLS else ORANGE) for z in r["zone"]]
    labels = [f"{z} *" if g else z for z, g in zip(r["zone"], r["gaps"])]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(labels, r["excess_pct_last"], color=colors, height=0.7)
    if r["gaps"].any():
        ax.text(0.99, 0.02, "* missing full years (data gaps): treat with care", transform=ax.transAxes,
                ha="right", color="#666666", fontsize=8)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.legend(handles=[Patch(color=BLUE, label=TREATED), Patch(color=ORANGE, label="other zones"),
                       Patch(color=GRAY, label="control zones")], loc="center right")
    ax.set(title=f"Extra load in {last_year} vs controls, % of {BASE_YEAR} load{SIM}", xlabel="%")
    ax.grid(axis="y", visible=False)
    save(fig, "03_zone_ranking", fig_dir)

    # 4. placebo check
    pl_last = pl[pl["year"] == last_year]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.scatter(pl_last["excess_pct"], np.zeros(len(pl_last)), s=60, color=GRAY, label="control zones (fake treatment)", zorder=3)
    dom_pct = float(rd.set_index("zone").loc[TREATED, "excess_pct_last"])
    ax.scatter([dom_pct], [0], s=90, color=BLUE, label=TREATED, zorder=3)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.set(title=f"Placebo check, {last_year}: 'extra' load each zone shows vs the others{SIM}",
           xlabel=f"% of the zone's own {BASE_YEAR} load")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2)
    save(fig, "04_placebo", fig_dir)

    # 5. mild-night (flat) load
    mn = annual[annual["full_year"]].pivot_table(index="year", columns="zone", values="mild_night_mw")
    mn_ctrl = mn[controls].sum(axis=1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for vals, col, name in ((mn[TREATED], BLUE, TREATED), (mn_ctrl, DARK, "controls (pooled)")):
        v = 100 * vals / vals.loc[BASE_YEAR]
        ax.plot(v.index, v, color=col, marker="o", ms=4)
        end_label(ax, v.index[-1], v.iloc[-1], name, col)
    ax.set(title=f"Overnight load on mild days (1-5 am, 13-21 °C), {BASE_YEAR} = 100{SIM}", ylabel="index")
    save(fig, "05_mild_night_load", fig_dir)

    # 6. forecast bias by month (Dominion)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    dm = fmonthly[fmonthly["target"] == "DOM"]
    for model, col, name in (("ratio", BLUE, "growth-aware (ours)"), ("level", ORANGE, "same model on raw MW"),
                             ("naive", AQUA, "same hour last week")):
        g = dm[dm["model"] == model]
        ax.plot(g["month"], g["bias_pct"], color=col, marker="o", ms=4)
        end_label(ax, len(g) - 1, g["bias_pct"].iloc[-1], name, col)
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set(title=f"{TREATED} day-ahead forecast bias by month{SIM}", ylabel="% over (+) / under (−)")
    ax.tick_params(axis="x", rotation=45)
    save(fig, "06_forecast_bias", fig_dir)

    # 7. forecast range, last two weeks (Dominion)
    fs = fsample[fsample["target"] == "DOM"].copy()
    fs["ts"] = pd.to_datetime(fs["ts_utc"], utc=True).dt.tz_convert(TZ)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(fs["ts"], fs["p10"], fs["p90"], color=LIGHT_BLUE, lw=0, label="10th-90th percentile")
    ax.plot(fs["ts"], fs["p50"], color=BLUE, lw=1.5, label="forecast (median)")
    ax.plot(fs["ts"], fs["actual"], color=DARK, lw=1, label="actual")
    ax.set(title=f"{TREATED} day-ahead forecast, last 14 days of the test{SIM}", ylabel="MW")
    ax.legend(loc="upper left", ncol=3)
    save(fig, "07_forecast_range", fig_dir)

    # 8. headroom vs curtailment rate
    hs = hroom[hroom["mode"] == "seasonal"]
    wmax = hroom_year.groupby(["system", "rate"])["headroom_mw"].max()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (name, col) in zip(axes, (("DOM", BLUE), ("PJM", ORANGE))):
        g = hs[hs["system"] == name]
        x = np.arange(len(g))
        hi = [wmax[(name, rt)] for rt in g["rate"]]
        ax.vlines(x, g["weather_min_mw"] / 1000, np.array(hi) / 1000, color=GRAY, lw=6, alpha=0.5,
                  label="range over weather years")
        ax.plot(x, g["headroom_mw"] / 1000, color=col, marker="o", ms=7, label=f"{last_year} load")
        for xi, v in zip(x, g["headroom_mw"] / 1000):
            ax.annotate(f"{v:.1f}", (xi, v), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_xticks(x, [f"{100 * v:g}%" for v in g["rate"]])
        ax.set(title=name, xlabel="share of the new load's energy curtailed", ylabel="GW of new flat load")
        ax.legend(loc="upper left")
    fig.suptitle(f"Headroom for flexible new load{SIM}", fontweight="bold")
    save(fig, "08_headroom_curve", fig_dir)

    # 9. how long curtailments last
    ev = events[(events["system"] == "DOM") & (events["rate"] == 0.005)]
    fig, ax = plt.subplots(figsize=(8, 4))
    if len(ev):
        ax.hist(ev["event_len_h"], bins=range(1, int(ev["event_len_h"].max()) + 2), color=BLUE, rwidth=0.85, align="left")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set(title=f"{TREATED} at 0.5% curtailment: length of each curtailment event, {last_year}{SIM}",
           xlabel="hours in a row", ylabel="events")
    save(fig, "09_event_lengths", fig_dir)

    # 10. top hours of the year: why a little flexibility buys a lot
    latest = dom_series[np.asarray(dom_series.index.tz_convert(TZ).year) == last_year].dropna()
    thr_l = thresholds(dom_series[np.isin(np.asarray(dom_series.index.tz_convert(TZ).year), ref_years)].dropna(),
                       ref_years)[latest.index]
    l05 = float(hs[(hs["system"] == "DOM") & (hs["rate"] == 0.005)]["headroom_mw"].iloc[0])
    order = np.argsort(-(latest.to_numpy() - thr_l.to_numpy()))[:400]
    gap = (latest.to_numpy() - thr_l.to_numpy())[order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(len(gap)), gap / 1000, color=GRAY, label=f"{last_year} load")
    ax.plot(np.arange(len(gap)), (gap + l05) / 1000, color=BLUE, label=f"+ {l05 / 1000:.1f} GW new flat load")
    ax.axhline(0, color=DARK, lw=1)
    ax.annotate("system limit (highest load served)", (len(gap) * 0.55, 0), xytext=(0, 6),
                textcoords="offset points", fontsize=9)
    ax.set(title=f"{TREATED}: the 400 tightest hours of {last_year}{SIM}", xlabel="hours, tightest first",
           ylabel="GW above (+) / below (−) the limit")
    ax.legend(loc="lower left")
    save(fig, "10_tightest_hours", fig_dir)
