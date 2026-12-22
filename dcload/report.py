"""Summary numbers (summary.json) and the draft memo (memo_draft.md)."""

import json
from pathlib import Path

import numpy as np

from .config import BASE_YEAR, RATES, TREATED


def _rate_row(hs, system, rate):
    """Seasonal headroom row for one system and rate."""
    return hs[(hs["system"] == system) & (hs["rate"] == rate)].iloc[0]


def _dm_line(dm, target, other, label):
    """One sentence for a Diebold-Mariano result, saying which forecast is better."""
    if (target, other) not in dm.index:
        return f"no {label} to compare"
    r = dm.loc[(target, other)]
    who = "ours has the smaller error" if r["stat"] < 0 else f"{label} has the smaller error"
    sure = "unlikely to be luck (p < 0.05)" if r["p_value"] < 0.05 else "could be luck (p >= 0.05)"
    return f"{who}, {sure}: p = {r['p_value']:.3g} over {int(r['n_days'])} days"


def write(A, B, C, out_dir, smoke=False):
    """Write summary.json and memo_draft.md; return the summary."""
    out_dir = Path(out_dir)
    eg, rd, validation, controls, dropped = A["eg"], A["rd"], A["validation"], A["controls"], A["dropped"]
    last_year, night_last, dom_base = A["last_year"], A["night_last"], A["dom_base"]
    pl_last = A["pl"][A["pl"]["year"] == last_year]
    fmetrics, source, months = B["fmetrics"], B["wx_fc_source"], B["months"]
    hroom, hroom_year, ref_years, duke = C["hroom"], C["hroom_year"], C["ref_years"], C["duke"]
    dom_growth, dom_growth_latest = C["dom_growth"], C["dom_growth_latest"]
    hs = hroom[hroom["mode"] == "seasonal"]
    wmax = hroom_year.groupby(["system", "rate"])["headroom_mw"].max()
    eg_last = eg.set_index("year").loc[last_year]
    fm = fmetrics.set_index(["target", "model"])
    dom_pct = 100 * eg_last["excess_mw"] / dom_base
    summary = {
        "smoke": bool(smoke),
        "last_full_year": last_year,
        "dom_excess_mw_last": round(float(eg_last["excess_mw"]), 1),
        "dom_excess_control_range": [round(float(eg_last["lo"]), 1), round(float(eg_last["hi"]), 1)],
        "dom_excess_pct_of_2019": round(float(dom_pct), 2),
        "dom_growth_mw_per_year": round(dom_growth, 1),
        "dom_growth_latest_mw": round(dom_growth_latest, 1),
        "dom_excess_overnight_mw": round(night_last, 1),
        "controls_used": controls,
        "controls_dropped": dropped,
        "dom_rank": int(rd.set_index("zone").loc[TREATED, "rank"]),
        "placebo_range_mw": [round(float(pl_last["excess_mw"].min()), 1), round(float(pl_last["excess_mw"].max()), 1)],
        "placebo_range_pct": [round(float(pl_last["excess_pct"].min()), 2), round(float(pl_last["excess_pct"].max()), 2)],
        "validation": validation[["check", "ours", "ref_low", "ref_high", "rule", "status"]].round(2).to_dict("records"),
        "weather_fc_source": source,
        "forecast": {t: {m: round(float(fm.loc[(t, m), "mape"]), 3) for m in fmetrics.loc[fmetrics["target"] == t, "model"]}
                     | {"coverage80": round(float(fm.loc[(t, "ratio"), "coverage80"]), 3)} for t in ("DOM", "PJM")},
        "headroom": {s: {f"{100 * rt:g}%": round(float(_rate_row(hs, s, rt)["headroom_mw"]), 0) for rt in RATES} for s in ("DOM", "PJM")},
        "headroom_duke_style": {s: {f"{100 * r.rate:g}%": round(float(r.headroom_mw), 0)
                                    for r in duke[duke["system"] == s].itertuples()} for s in ("DOM", "PJM")},
        "headroom_years_of_growth_0.5%": round(float(_rate_row(hs, "DOM", 0.005)["years_of_growth"]), 2),
        "headroom_years_latest_pace_0.5%": round(float(_rate_row(hs, "DOM", 0.005)["years_latest_pace"]), 2),
        "pjm_official_lean_prior_pct": round(100 * B["lean_prior"], 2),
        "pjm_official_lean_by_year": {int(r.year): round(float(r.lean_pct), 2) for r in B["lean"].itertuples()},
        "forecast_dm": B["dm"].round(4).to_dict("records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    dm = B["dm"].set_index(["target", "other"])
    lean_years = B["lean"]["lean_pct"]
    h05, p05 = _rate_row(hs, "DOM", 0.005), _rate_row(hs, "PJM", 0.005)
    duke05 = duke[(duke["rate"] == 0.005)].set_index("system")["headroom_mw"]
    fair = source in ("gfs_issue_safe", "simulated")
    b_title = ("made at 10:00 the day before, with weather forecasts published by then" if fair else
               f"WEATHER INPUTS NOT ISSUE-SAFE ({source}): errors are optimistic and the PJM comparison is not fair")
    checks = []
    for c in summary["validation"]:
        status = "not applicable (simulated data)" if smoke else c["status"]
        kind = "the extra-load estimate" if c["rule"] == "at_least" else "the data handling (EIA uses the same EIA-930 data)"
        checks.append(f"  - {c['check']}: ours {c['ours']:,.1f} vs {c['ref_low']:,}–{c['ref_high']:,} → {status}. "
                      f"Checks {kind}.")
    memo = f"""# Data Center Alley load study: draft memo{' — SIMULATED DATA (smoke test)' if smoke else ''}

**Data:** EIA-930 hourly demand by PJM zone and PJM's day-ahead forecast (PUDL), Open-Meteo weather
(forecast weather source: {source}). Reference years {ref_years[0]}–{last_year}.

## A. How much extra load has Dominion added?
- Weather-normalized, Dominion's load grew **{eg_last['growth_pct']:.1f}%** from {BASE_YEAR} to {last_year}; the
  control zones grew **{eg_last['control_growth_pct']:.1f}%**.
- That gap is **{eg_last['excess_mw']:,.0f} MW** of extra load ({dom_pct:.1f}% of Dominion's {BASE_YEAR} load), about
  **{dom_growth:,.0f} MW per year** on average and {dom_growth_latest:,.0f} MW in {last_year} alone. Dominion ranks
  #{summary['dom_rank']} of {len(rd)} PJM zones.
- Range from resampling the control zones: {eg_last['lo']:,.0f}–{eg_last['hi']:,.0f} MW.
  It reflects the choice of control zones only, not the weather adjustment or year-to-year noise.
- Placebo: each control zone tested the same way shows {pl_last['excess_pct'].min():.1f}% to
  {pl_last['excess_pct'].max():.1f}% of their own load as "extra" ({dom_base * pl_last['excess_pct'].min() / 100:,.0f} to
  {dom_base * pl_last['excess_pct'].max() / 100:,.0f} MW at Dominion's size), against Dominion's {dom_pct:.1f}%.
- Overnight only (1–5 am on mild days, no rooftop-solar effect): **{night_last:,.0f} MW**.
- This counts all extra load in the zone, not only data centers (co-op-served data centers, Virginia's
  faster general growth). If control zones also added data centers, it understates Dominion's.
- Controls used ({len(controls)}): {', '.join(controls)}{f"; dropped for missing years: {', '.join(dropped)}" if dropped else ''}.
- Outside checks:
{chr(10).join(checks)}

## B. Day-ahead forecast (last {months} months, {b_title})
- Dominion: MAPE **{fm.loc[('DOM', 'ratio'), 'mape']:.2f}%** with the growth-aware model vs
  {fm.loc[('DOM', 'level'), 'mape']:.2f}% for the same model on raw MW and {fm.loc[('DOM', 'naive'), 'mape']:.2f}% for "same hour last week".
  The calibrated 10–90% range caught {100 * fm.loc[('DOM', 'ratio'), 'coverage80']:.0f}% of hours (target 80%).
  Diebold–Mariano on daily errors vs the raw-MW model: {_dm_line(dm, 'DOM', 'level', 'the raw-MW model')}.
- PJM: **{fm.loc[('PJM', 'ratio'), 'mape']:.2f}%** vs PJM's own day-ahead forecast {fm.loc[('PJM', 'official'), 'mape']:.2f}%
  (range caught {100 * fm.loc[('PJM', 'ratio'), 'coverage80']:.0f}% of hours).
- PJM's own forecast leans {lean_years.min():.1f}% to {lean_years.max():.1f}% vs actual demand across the years. With
  the lean from the year before the test ({100 * B['lean_prior']:.2f}%) removed, its error is
  {fm.loc[('PJM', 'official_lean_removed'), 'mape']:.2f}%. Diebold–Mariano, ours vs that forecast:
  {_dm_line(dm, 'PJM', 'official_lean_removed', "PJM's forecast")}.
- EIA does not say when PJM makes its forecast (it is typically available by 11 a.m. Eastern), so
  the comparison with PJM is indicative, not like-for-like.

## C. Headroom for flexible new load ({last_year} load, limit = highest seasonal load served)
- Dominion: **{h05['headroom_mw'] / 1000:.1f} GW** of new flat load fits if it accepts 0.5% curtailment
  (about **{h05['years_of_growth']:.1f} years** of growth at the {BASE_YEAR}–{last_year} average pace, or
  **{h05['years_latest_pace']:.1f} years** at the {last_year} pace); curtailed
  {h05['hours_per_year']:.0f} hours a year, events average {h05['mean_event_h']:.1f} h (longest {h05['max_event_h']} h),
  and in {100 * h05['share_half_kept']:.0f}% of curtailed hours at least half the new load stays on.
  A battery covering the largest single event would need about {h05['battery_mwh'] / 1000:.1f} GWh (back-to-back
  events would also need time to recharge).
- Across weather years (today's load replayed through {ref_years[0]}–{last_year} weather):
  {h05['weather_min_mw'] / 1000:.1f}–{wmax.get(('DOM', 0.005), np.nan) / 1000:.1f} GW.
- PJM as a whole: **{p05['headroom_mw'] / 1000:.1f} GW** at 0.5%.
- Outside check (Duke method, all {duke['years'].iloc[0]} hours pooled): PJM {duke05.get('PJM', np.nan) / 1000:.1f} GW
  at 0.5%, against Duke's 18 GW for 2016–2024. Dominion pooled the same way: {duke05.get('DOM', np.nan) / 1000:.1f} GW.
  The headline above uses only the latest year on purpose: pooling older, smaller years overstates today's room.

## Limitations
- Trend comparison, not a before/after: zone data starts July 2018, when data centers were already growing.
- Extra load includes any large new load in the zone, not only data centers.
- Headroom is system-level: it ignores transmission limits inside the zone and assumes the highest
  load already served is deliverable again. Dominion is a zone inside PJM, not a balancing authority:
  its highest load served depends on imports from the rest of PJM, so it is not a physical capacity.
"""
    (out_dir / "memo_draft.md").write_text(memo)
    print(memo)
    print("Outputs written to", out_dir)
    return summary
