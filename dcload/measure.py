"""Part A: weather-normalized load per zone and Dominion's extra load beyond the controls."""

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from .config import BASE_YEAR, N_BOOT, TZ
from .weather import daily_normals


KNOTS = [5, 10, 15, 20, 25]  # temperature curve bends (°C)


def daily_panel(zone_hourly, wx_daily):
    """Local-day mean load per zone with temperature, normals and calendar fields."""
    d = zone_hourly.assign(date=zone_hourly["ts_utc"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize())
    g = d.groupby(["zone", "date"])["mw"].agg(mw="mean", n_hours="count").reset_index()
    g = g[g["n_hours"] >= 20]
    g = g.merge(wx_daily[["zone", "date", "tmean"]], on=["zone", "date"], how="inner")
    g = g.merge(daily_normals(wx_daily), on=["zone", "date"], how="left")
    years = range(int(g["date"].dt.year.min()), int(g["date"].dt.year.max()) + 1)
    g["holiday"] = g["date"].isin(pd.to_datetime(list(holidays.US(years=years))))
    g["dow"] = g["date"].dt.dayofweek
    g["year"] = g["date"].dt.year
    g["ym"] = g["date"].dt.strftime("%Y-%m")
    return g.dropna(subset=["mw", "tmean", "tmean_normal"]).reset_index(drop=True)


def _tbasis(t):
    """Piecewise-linear temperature curve: T and max(0, T - k) for each knot."""
    t = np.asarray(t, dtype=float)
    return np.column_stack([t] + [np.clip(t - k, 0, None) for k in KNOTS])


def _design(d, temp):
    """Month levels, weekday, holiday and a temperature curve per year."""
    ym = pd.get_dummies(d["ym"]).to_numpy(dtype=float)
    dow = pd.get_dummies(pd.Categorical(d["dow"], categories=range(7))).to_numpy(dtype=float)[:, 1:]
    hol = d["holiday"].to_numpy(dtype=float)[:, None]
    yrs = pd.get_dummies(d["year"]).to_numpy(dtype=float)
    tb = _tbasis(temp)
    inter = (tb[:, :, None] * yrs[:, None, :]).reshape(len(d), -1)
    return np.hstack([ym, dow, hol, inter])


def normalize_zone(d):
    """Weather-normalized daily load: the fitted model re-run with normal temperatures."""
    d = d.reset_index(drop=True)
    beta = np.linalg.lstsq(_design(d, d["tmean"]), d["mw"].to_numpy(dtype=float), rcond=None)[0]
    return pd.DataFrame({"date": d["date"].to_numpy(), "norm_mw": _design(d, d["tmean_normal"]) @ beta})


def _hours_in_year(y):
    """8760 or 8784."""
    return pd.Timestamp(year=int(y), month=12, day=31).dayofyear * 24


def zone_annual(pn, zone_hourly):
    """Yearly normalized and raw load, peak, load factor, mild-night load and coverage per zone."""
    loc = zone_hourly["ts_utc"].dt.tz_convert(TZ)
    h = zone_hourly.assign(year=loc.dt.year, date=loc.dt.tz_localize(None).dt.normalize(), hour=loc.dt.hour)
    out = h.groupby(["zone", "year"])["mw"].agg(raw_mean_mw="mean", peak_mw="max", n="count").reset_index()
    out["coverage"] = out["n"] / out["year"].map(_hours_in_year)
    mild = pn.loc[pn["tmean"].between(13, 21), ["zone", "date"]]
    night = h[h["hour"].between(1, 4)].merge(mild, on=["zone", "date"])
    out = out.merge(night.groupby(["zone", "year"])["mw"].mean().rename("mild_night_mw").reset_index(),
                    on=["zone", "year"], how="left")
    out = out.merge(pn.groupby(["zone", "year"])["norm_mw"].mean().reset_index(), on=["zone", "year"], how="left")
    out["load_factor"] = out["raw_mean_mw"] / out["peak_mw"]
    last_day = h.dropna(subset=["mw"]).groupby("zone")["date"].max()
    year_end = pd.to_datetime(out["year"].astype(str) + "-12-31")
    out["full_year"] = (out["coverage"] >= 0.95) & (year_end <= out["zone"].map(last_day)).to_numpy()
    return out[["zone", "year", "norm_mw", "raw_mean_mw", "peak_mw", "load_factor",
                "mild_night_mw", "coverage", "full_year"]]


def _excess(a, treated, ctrl, base, years):
    """Extra MW per year: treated base load × (treated growth − pooled control growth)."""
    t0 = a.loc[base, treated]
    c0 = a.loc[base, ctrl].sum()
    return np.array([t0 * ((a.loc[y, treated] / t0 - 1) - (a.loc[y, ctrl].sum() / c0 - 1)) for y in years])


def excess_growth(annual, treated, controls, base=BASE_YEAR, n_boot=N_BOOT, seed=0, col="norm_mw"):
    """Treated zone's growth beyond the controls' (weather-normalized by default), in MW, with a bootstrap range."""
    cols = ["excess_mw", "lo", "hi", "growth_pct", "control_growth_pct"]
    a = annual[annual["full_year"]].pivot_table(index="year", columns="zone", values=col)
    if base not in a.index or treated not in a or pd.isna(a.loc[base, treated]):
        return pd.DataFrame(columns=["year", *cols])
    a = a.loc[a.index >= base]
    ctrl = [c for c in controls if c in a and c != treated and a[c].notna().all()]
    years = [int(y) for y in a.index if pd.notna(a.loc[y, treated])]
    if not ctrl or not years:
        return pd.DataFrame(columns=["year", *cols])
    est = _excess(a, treated, ctrl, base, years)
    lo = hi = np.full(len(years), np.nan)
    if n_boot:
        rng = np.random.default_rng(seed)
        boots = np.array([_excess(a, treated, list(rng.choice(ctrl, len(ctrl))), base, years) for _ in range(n_boot)])
        lo, hi = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
    growth = [100 * (a.loc[y, treated] / a.loc[base, treated] - 1) for y in years]
    cgrowth = [100 * (a.loc[y, ctrl].sum() / a.loc[base, ctrl].sum() - 1) for y in years]
    return pd.DataFrame({"year": years, "excess_mw": est, "lo": lo, "hi": hi,
                         "growth_pct": growth, "control_growth_pct": cgrowth})


def complete_controls(annual, controls, treated, base=BASE_YEAR):
    """Split controls into those with every full year the treated zone has, and those with gaps."""
    full = annual[annual["full_year"]]
    years = sorted(full.loc[(full["zone"] == treated) & (full["year"] >= base), "year"])
    kept, dropped = [], {}
    for c in controls:
        have = set(full.loc[full["zone"] == c, "year"])
        missing = [int(y) for y in years if y not in have]
        if missing:
            dropped[c] = missing
        else:
            kept.append(c)
    return kept, dropped


def check_row(check, ours, low, high, rule, source):
    """One outside check: 'range' = ours within [low, high]; 'at_least' = ours >= low (one-sided)."""
    ok = bool(np.isfinite(ours)) and (low <= ours <= high if rule == "range" else ours >= low)
    if not np.isfinite(ours):
        status = "not available"
    elif low <= ours <= high:
        status = "within the reference range"
    elif rule == "at_least" and ours > high:
        status = f"consistent (one-sided): {ours - high:,.0f} above the reference range"
    else:
        status = f"outside the reference range ({'above' if ours > high else 'below'})"
    return {"check": check, "ours": ours, "ref_low": low, "ref_high": high, "rule": rule,
            "passed": ok, "status": status, "source": source}


def growth_paces(eg):
    """Extra-load growth in MW per year: straight-line average and the latest year's step."""
    avg = float(np.polyfit(eg["year"], eg["excess_mw"], 1)[0])
    latest = float(eg["excess_mw"].iloc[-1] - eg["excess_mw"].iloc[-2])
    return avg, latest


def placebo(annual, controls):
    """Fake-treatment check: each control zone against the other controls."""
    rows = []
    cols = ["zone", "year", "excess_mw", "excess_pct"]
    base = annual[annual["year"] == BASE_YEAR].set_index("zone")["norm_mw"]
    for z in controls:
        e = excess_growth(annual, z, [c for c in controls if c != z], n_boot=0)
        e = e.assign(zone=z, excess_pct=100 * e["excess_mw"].astype(float) / base.get(z, np.nan))
        rows.append(e[cols])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


def radar(annual, zones, controls, last_year=None):
    """Every zone's extra MW in the last full year vs the controls, ranked."""
    rows = []
    for z in zones:
        e = excess_growth(annual, z, [c for c in controls if c != z], n_boot=0)
        if len(e) < 2 or (last_year is not None and last_year not in set(e["year"])):
            print(f"Ranking skips {z}: no full {last_year or 'later'} year to compare")
            continue
        base_mw = annual.loc[(annual["zone"] == z) & (annual["year"] == BASE_YEAR), "norm_mw"].iloc[0]
        last = e.set_index("year").loc[last_year] if last_year is not None else e.iloc[-1]
        rows.append((z, float(last["excess_mw"]), float(100 * last["excess_mw"] / base_mw)))
    r = pd.DataFrame(rows, columns=["zone", "excess_mw_last", "excess_pct_last"])
    r = r.sort_values("excess_mw_last", ascending=False).reset_index(drop=True)
    r["rank"] = np.arange(1, len(r) + 1)
    return r


def quality_table(zone_hourly):
    """Hours, coverage and share imputed per zone and year; flags weak zone-years."""
    h = zone_hourly.assign(year=zone_hourly["ts_utc"].dt.tz_convert(TZ).dt.year)
    q = h.groupby(["zone", "year"]).agg(n_hours=("mw", "count"), pct_imputed=("imputed", "mean")).reset_index()
    q["pct_imputed"] *= 100
    q["coverage"] = q["n_hours"] / q["year"].map(_hours_in_year)
    q["flag"] = (q["pct_imputed"] > 10) | (q["coverage"] < 0.95)
    return q


def season_peak(s, season, year):
    """Max hourly load: summer = Jun-Sep of year, winter = Dec of year to Feb of next year."""
    loc = s.index.tz_convert(TZ)
    yr, mo = np.asarray(loc.year), np.asarray(loc.month)
    if season == "summer":
        m = (yr == year) & np.isin(mo, [6, 7, 8, 9])
        expected = 122 * 24
    else:
        m = ((yr == year) & (mo == 12)) | ((yr == year + 1) & np.isin(mo, [1, 2]))
        expected = 90 * 24
    v = s[m].dropna()
    return float(v.max()) if len(v) >= 0.9 * expected else float("nan")


def pct_change(a, b):
    """Percent change from a to b."""
    return 100 * (b / a - 1) if a and np.isfinite(a) and np.isfinite(b) else float("nan")


def run(zone_hourly, wx_daily, out_dir, smoke=False):
    """Run Part A: print results, write its tables, return what later parts need."""
    from .config import CONTROLS, TREATED
    out_dir = Path(out_dir)
    zones = sorted(zone_hourly["zone"].unique())
    panel = daily_panel(zone_hourly, wx_daily)
    norm = pd.concat([normalize_zone(g).assign(zone=z) for z, g in panel.groupby("zone")], ignore_index=True)
    pn = panel.merge(norm, on=["zone", "date"])
    annual = zone_annual(pn, zone_hourly)
    quality = quality_table(zone_hourly)

    has_base = annual[(annual["year"] == BASE_YEAR) & annual["full_year"]]["zone"]
    usable = [z for z in zones if z in set(has_base)]
    if set(zones) - set(usable):
        print("Skipped in Part A (no full base year):", sorted(set(zones) - set(usable)))
    controls, dropped = complete_controls(annual, [c for c in CONTROLS if c in usable], TREATED)
    gap_zones = complete_controls(annual, usable, TREATED)[1]
    inner = quality[(quality["year"] > quality["year"].min()) & (quality["year"] < quality["year"].max())]
    flagged = inner[inner["flag"]].groupby("zone")["year"].apply(lambda y: sorted(int(v) for v in y)).to_dict()
    print("Zone-years with >10% filled-in hours or <95% of hours present (first/last partial years not shown):",
          flagged or "none")
    if dropped:
        print("Controls dropped (missing full years):", dropped)
    print(f"Controls used ({len(controls)}): {controls}")
    if not controls:
        raise RuntimeError("No control zone has every full year since the base year; check quality.csv.")

    eg = excess_growth(annual, TREATED, controls)
    eg_night = excess_growth(annual, TREATED, controls, n_boot=0, col="mild_night_mw")
    pl = placebo(annual, controls)
    last_year = int(eg["year"].max())
    rd = radar(annual, usable, controls, last_year)
    rd["gaps"] = rd["zone"].isin(list(gap_zones))
    loo = pd.DataFrame([
        {"dropped": c, "excess_mw": excess_growth(annual, TREATED, [x for x in controls if x != c], n_boot=0)
         .set_index("year").loc[last_year, "excess_mw"]} for c in controls])

    print(f"\n{TREATED} extra load vs controls (MW; lo/hi = 95% range from resampling the control zones,"
          " which reflects the choice of controls only):")
    print(eg.round(1).to_string(index=False))
    pl_last = pl[pl["year"] == last_year]
    dom_base = annual.loc[(annual["zone"] == TREATED) & (annual["year"] == BASE_YEAR), "norm_mw"].iloc[0]
    print(f"\nPlacebo ({last_year}): control zones show {pl_last['excess_pct'].min():.1f}% to "
          f"{pl_last['excess_pct'].max():.1f}% of their own load as 'extra' "
          f"({dom_base * pl_last['excess_pct'].min() / 100:,.0f} to {dom_base * pl_last['excess_pct'].max() / 100:,.0f} MW "
          f"at {TREATED}'s size; {TREATED} shows {100 * eg.iloc[-1]['excess_mw'] / dom_base:.1f}%)")
    print(f"Dropping one control at a time: {loo['excess_mw'].min():.0f} to {loo['excess_mw'].max():.0f} MW")
    night_last = float(eg_night.set_index("year").loc[last_year, "excess_mw"])
    print(f"Overnight-only check (1-5 am on mild days, so no rooftop-solar effect): {night_last:,.0f} MW")
    print("\nZone ranking (extra MW in", last_year, "; gaps = missing full years, treat with care):")
    print(rd.round(1).to_string(index=False))

    dom_series = zone_hourly[zone_hourly["zone"] == TREATED].set_index("ts_utc")["mw"]
    validation = pd.DataFrame([
        check_row("DOM extra load 2019 to 2025 (MW), at least Dominion's own data-center growth",
                  eg.set_index("year")["excess_mw"].get(2025, np.nan), 2500, 2800, "at_least",
                  "Dominion: ~1.4 GW data-center demand 2019 (PJM LAS 2021); 4.2 GW forecast 2025 at ~90% load factor (Dominion 2025)"),
        check_row("DOM summer peak growth 2019 to 2025 (%)",
                  pct_change(season_peak(dom_series, "summer", 2019), season_peak(dom_series, "summer", 2025)), 20, 26,
                  "range", "EIA Today in Energy, May 2026 (+23%)"),
        check_row("DOM winter peak growth 2019-20 to 2025-26 (%)",
                  pct_change(season_peak(dom_series, "winter", 2019), season_peak(dom_series, "winter", 2025)), 40, 50,
                  "range", "EIA Today in Energy, May 2026 (+45%)"),
    ])
    if smoke:
        validation["source"] = "simulated data: reference values do not apply"
    print()
    print(validation[["check", "ours", "ref_low", "ref_high", "status"]].round(1).to_string(index=False))

    annual.to_csv(out_dir / "zone_annual.csv", index=False)
    eg.assign(zone=TREATED).to_csv(out_dir / "excess_growth.csv", index=False)
    pl.to_csv(out_dir / "placebo.csv", index=False)
    rd.to_csv(out_dir / "radar.csv", index=False)
    loo.to_csv(out_dir / "leave_one_out.csv", index=False)
    validation.to_csv(out_dir / "validation.csv", index=False)
    quality.to_csv(out_dir / "quality.csv", index=False)
    return {"zones": zones, "annual": annual, "quality": quality, "usable": usable, "controls": controls,
            "dropped": dropped, "eg": eg, "eg_night": eg_night, "pl": pl, "rd": rd, "loo": loo,
            "last_year": last_year, "night_last": night_last, "validation": validation, "dom_series": dom_series,
            "dom_base": dom_base}
