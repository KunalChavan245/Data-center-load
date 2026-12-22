"""Streamlit dashboard for the Data Center Alley load study. Reads the notebook's outputs/ folder."""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(os.environ.get("DC_OUTPUTS", Path(__file__).parent / "outputs"))
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, DARK, LIGHT_BLUE = "#9c9c9c", "#191919", "rgba(37,125,224,0.22)"
MODEL_NAMES = {"ratio": "growth-aware (ours)", "level": "same model on raw MW",
               "naive": "same hour last week", "official": "PJM's own forecast",
               "official_lean_removed": "PJM's own forecast, lean removed"}
MODEL_COLORS = {"ratio": BLUE, "level": ORANGE, "naive": AQUA, "official": YELLOW, "official_lean_removed": GRAY}

st.set_page_config(page_title="Data Center Alley load study", layout="wide")


@st.cache_data
def _read_csv(path, mtime):
    return pd.read_csv(path)


def load_csv(name):
    """Read an output CSV (cached until the file changes); None if missing."""
    path = OUT / name
    return _read_csv(str(path), path.stat().st_mtime) if path.exists() else None


def style(fig, title, y_title, height=380):
    """Shared chart look: light grid, no clutter."""
    fig.update_layout(title=title, height=height, template="plotly_white", hovermode="x unified",
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15),
                      yaxis_title=y_title)
    return fig


def table(df, label="Table"):
    """Expandable table view under a chart."""
    with st.expander(label):
        st.dataframe(df, width="stretch", hide_index=True)


if not (OUT / "summary.json").exists():
    st.error(f"No results found in {OUT}. Run the notebook, then put its outputs/ folder next to app.py "
             "or start the app with the DC_OUTPUTS environment variable pointing to it.")
    st.stop()

S = json.loads((OUT / "summary.json").read_text())
annual, eg, rd, pl = load_csv("zone_annual.csv"), load_csv("excess_growth.csv"), load_csv("radar.csv"), load_csv("placebo.csv")
val, fm, fmon, fs = load_csv("validation.csv"), load_csv("forecast_metrics.csv"), load_csv("forecast_monthly.csv"), load_csv("forecast_sample.csv")
hr, hry, ev, q = load_csv("headroom.csv"), load_csv("headroom_by_year.csv"), load_csv("events.csv"), load_csv("quality.csv")
last = S["last_full_year"]

st.title("Data Center Alley: how much load, how well can we forecast it, how much more fits?")
if S["smoke"]:
    st.warning("These results come from SIMULATED data (smoke test), not the real grid.")

t_over, t_meas, t_fc, t_head, t_qual = st.tabs(["Overview", "A. Measure", "B. Forecast", "C. Headroom", "Data quality"])

with t_over:
    c1, c2, c3, c4 = st.columns(4)
    lo, hi = S["dom_excess_control_range"]
    c1.metric(f"Dominion extra load, 2019→{last}", f"{S['dom_excess_mw_last'] / 1000:.2f} GW",
              help=f"Range from resampling the control zones {lo / 1000:.2f}–{hi / 1000:.2f} GW (choice of controls only); "
                   f"about {S['dom_growth_mw_per_year']:.0f} MW per year")
    c2.metric("Rank among PJM zones", f"#{S['dom_rank']}")
    c3.metric("Dominion day-ahead error (MAPE)", f"{S['forecast']['DOM']['ratio']:.2f}%",
              delta=f"{S['forecast']['DOM']['ratio'] - S['forecast']['DOM']['level']:+.2f} pts vs raw-MW model",
              delta_color="inverse")
    c4.metric("Headroom at 0.5% curtailment", f"{S['headroom']['DOM']['0.5%'] / 1000:.1f} GW",
              help=f"≈ {S['headroom_years_of_growth_0.5%']:.1f} years of Dominion's growth at the 2019 onward "
                   f"average pace, {S['headroom_years_latest_pace_0.5%']:.1f} years at the {last} pace")
    memo = OUT / "memo_draft.md"
    if memo.exists():
        st.markdown(memo.read_text())

with t_meas:
    st.subheader("Weather-normalized load, indexed to 2019")
    full = annual[annual["full_year"]]
    idx = full.pivot_table(index="year", columns="zone", values="norm_mw")
    idx = 100 * idx / idx.loc[2019]
    fig = go.Figure()
    named = {"DOM": BLUE, "AEP": ORANGE, "CE": AQUA}
    for z in idx.columns:
        if z not in named:
            fig.add_scatter(x=idx.index, y=idx[z], name=z, mode="lines", line=dict(color=GRAY, width=1),
                            opacity=0.6, legendgroup="other", showlegend=False)
    for z, col in named.items():
        if z in idx:
            fig.add_scatter(x=idx.index, y=idx[z], name=z, mode="lines+markers", line=dict(color=col, width=2))
    st.plotly_chart(style(fig, "Gray: all other zones", "index (2019 = 100)"), width="stretch")
    table(idx.round(2).reset_index())

    st.subheader("Dominion: load added beyond the control zones' trend")
    fig = go.Figure()
    fig.add_scatter(x=eg["year"], y=eg["hi"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=eg["year"], y=eg["lo"], fill="tonexty", fillcolor=LIGHT_BLUE, line=dict(width=0),
                    name="95% range")
    fig.add_scatter(x=eg["year"], y=eg["excess_mw"], name="extra load, all hours (MW)", mode="lines+markers",
                    line=dict(color=BLUE, width=2))
    st.caption(f"Overnight only (1-5 am on mild days, no rooftop-solar effect): {S['dom_excess_overnight_mw']:,.0f} MW "
               f"in {last}. Controls used: {', '.join(S['controls_used'])}."
               + (f" Dropped for missing years: {', '.join(S['controls_dropped'])}." if S['controls_dropped'] else ""))
    st.plotly_chart(style(fig, "", "MW vs 2019"), width="stretch")
    table(eg.round(1))

    left, right = st.columns(2)
    with left:
        r = rd.sort_values("excess_pct_last")
        controls = set(pl["zone"])
        colors = [BLUE if z == "DOM" else (GRAY if z in controls else ORANGE) for z in r["zone"]]
        fig = go.Figure(go.Bar(x=r["excess_pct_last"], y=r["zone"], orientation="h", marker_color=colors))
        fig.update_layout(hovermode="closest")
        st.plotly_chart(style(fig, f"Extra load in {last}, % of 2019 (gray = control zones)", "", 520), width="stretch")
        table(rd.round(2))
    with right:
        p = pl[pl["year"] == last]
        fig = go.Figure()
        fig.add_scatter(x=p["excess_pct"], y=[0] * len(p), mode="markers", text=p["zone"],
                        marker=dict(size=12, color=GRAY), name="control zones (fake treatment)")
        fig.add_scatter(x=[S["dom_excess_pct_of_2019"]], y=[0], mode="markers", marker=dict(size=16, color=BLUE),
                        name="Dominion")
        fig.update_yaxes(visible=False)
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title="% of the zone's own 2019 load")
        st.plotly_chart(style(fig, f"Placebo check, {last}", "", 260), width="stretch")
        table(p.round(1))
        st.markdown("**Outside checks**")
        st.dataframe(val.round(1), width="stretch", hide_index=True)

with t_fc:
    target = st.radio("Forecast for", ["DOM", "PJM"], horizontal=True)
    m = fm[fm["target"] == target].copy()
    m["model"] = m["model"].map(MODEL_NAMES)
    st.dataframe(m.round(3), width="stretch", hide_index=True)
    g = fmon[fmon["target"] == target]
    fig = go.Figure()
    for model, grp in g.groupby("model"):
        fig.add_scatter(x=grp["month"], y=grp["bias_pct"], name=MODEL_NAMES[model], mode="lines+markers",
                        line=dict(color=MODEL_COLORS[model], width=2))
    fig.add_hline(y=0, line_color="#888888", line_width=1)
    st.plotly_chart(style(fig, "Bias by month: + over-forecast, − under-forecast", "%"), width="stretch")
    table(g.round(2))
    dm = load_csv("forecast_dm.csv")
    if dm is not None:
        d = dm[dm["target"] == target].copy()
        d["other"] = d["other"].map(MODEL_NAMES)
        st.markdown("**Is the difference real?** Diebold–Mariano test on daily errors "
                    "(negative stat = ours better; p < 0.05 = unlikely to be luck)")
        st.dataframe(d.drop(columns=["ours"]).round(4), width="stretch", hide_index=True)
    lean = load_csv("pjm_forecast_lean.csv")
    if target == "PJM" and lean is not None:
        st.markdown(f"**PJM's own forecast vs actual demand, by year** (negative = too low). "
                    f"The fair comparison removes the {S['pjm_official_lean_prior_pct']:.2f}% lean "
                    "from the year before the test.")
        st.dataframe(lean.round(2), width="stretch", hide_index=True)
    s = fs[fs["target"] == target].copy()
    s["ts"] = pd.to_datetime(s["ts_utc"], utc=True).dt.tz_convert("America/New_York")
    fig = go.Figure()
    fig.add_scatter(x=s["ts"], y=s["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=s["ts"], y=s["p10"], fill="tonexty", fillcolor=LIGHT_BLUE, line=dict(width=0), name="10th–90th percentile")
    fig.add_scatter(x=s["ts"], y=s["p50"], name="forecast (median)", line=dict(color=BLUE, width=1.5))
    fig.add_scatter(x=s["ts"], y=s["actual"], name="actual", line=dict(color=DARK, width=1))
    if s["official"].notna().any():
        fig.add_scatter(x=s["ts"], y=s["official"], name="PJM's own forecast", line=dict(color=YELLOW, width=1))
    st.plotly_chart(style(fig, "Last 14 days of the test", "MW", 420), width="stretch")

with t_head:
    mode = st.radio("System limit", ["seasonal", "annual"], horizontal=True,
                    help="seasonal: highest load served in summer (Apr–Oct) / winter (Nov–Mar); annual: one limit")
    h = hr[hr["mode"] == mode].copy()
    h["rate_label"] = (100 * h["rate"]).map(lambda v: f"{v:g}%")
    cols = st.columns(2)
    for col, system, color in ((cols[0], "DOM", BLUE), (cols[1], "PJM", ORANGE)):
        g = h[h["system"] == system]
        wy = hry[hry["system"] == system].groupby("rate")["headroom_mw"].agg(["min", "max"]).reindex(g["rate"])
        fig = go.Figure()
        fig.add_bar(x=g["rate_label"], y=(wy["max"] - wy["min"]).to_numpy() / 1000, base=wy["min"].to_numpy() / 1000,
                    marker_color=GRAY, opacity=0.4, width=0.15, name="range over weather years")
        fig.add_scatter(x=g["rate_label"], y=g["headroom_mw"] / 1000, mode="lines+markers",
                        line=dict(color=color, width=2), marker=dict(size=10), name=f"{last} load")
        with col:
            st.plotly_chart(style(fig, system, "GW of new flat load"), width="stretch")
    show = h[["system", "rate_label", "headroom_mw", "weather_min_mw", "weather_median_mw", "hours_per_year",
              "events_per_year", "mean_event_h", "max_event_h", "share_half_kept", "battery_mwh",
              "years_of_growth", "years_latest_pace"]]
    st.dataframe(show.round(2), width="stretch", hide_index=True)
    rate = st.select_slider("Curtailment rate for the event chart", options=sorted(ev["rate"].unique()) or [0.005],
                            value=0.005 if 0.005 in set(ev["rate"]) else None, format_func=lambda v: f"{100 * v:g}%")
    e = ev[(ev["rate"] == rate) & (ev["system"] == "DOM")]
    fig = go.Figure(go.Histogram(x=e["event_len_h"], marker_color=BLUE, xbins=dict(size=1)))
    fig.update_layout(hovermode="closest", bargap=0.1)
    st.plotly_chart(style(fig, f"Dominion: length of each curtailment event, {last}", "events"), width="stretch")
    table(hry.round(0), "Headroom by weather year")

with t_qual:
    st.markdown("Share of hours filled in by PUDL (imputed) and hours present, per zone and year. "
                "Flagged: more than 10% imputed or under 95% of hours present.")
    st.dataframe(q[q["flag"]].round(2), width="stretch", hide_index=True)
    table(q.round(2), "All zone-years")
