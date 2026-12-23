"""Part C: curtailment-enabled headroom for new flat load (Duke, Rethinking Load Growth, 2025)."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import TZ


def thresholds(load, years, mode="seasonal", reserve=0.0):
    """Per-hour limit: highest load in that season (or year) over the reference years, times (1 + reserve)."""
    loc = load.index.tz_convert(TZ)
    ref = np.isin(np.asarray(loc.year), list(years))
    summer = np.isin(np.asarray(loc.month), range(4, 11))
    if mode == "annual":
        thr = np.full(len(load), load[ref].max())
    else:
        thr = np.where(summer, load[ref & summer].max(), load[ref & ~summer].max())
    return pd.Series(thr * (1 + reserve), index=load.index)


def curtailment(load, thr, L):
    """MW cut from a new flat load L in each hour."""
    return (load + L - thr).clip(lower=0, upper=L)


def curtail_rate(load, thr, L):
    """Share of the new load's energy that is cut."""
    return float(curtailment(load, thr, L).sum() / (L * len(load))) if L > 0 else 0.0


def headroom(load, thr, rate, tol=1.0):
    """Largest flat load (MW) whose curtailment rate stays at or below `rate` (bisection)."""
    lo, hi = 0.0, 2 * float(load.mean())
    if curtail_rate(load, thr, hi) <= rate:
        return hi
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if curtail_rate(load, thr, mid) <= rate:
            lo = mid
        else:
            hi = mid
    return lo


def _events(curt):
    """Length (hours) and energy (MWh) of each run of consecutive curtailed hours."""
    c = curt[curt > 0]
    if c.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    run = (c.index.to_series().diff() != pd.Timedelta("1h")).cumsum().to_numpy()
    return c.groupby(run).size(), c.groupby(run).sum()


def event_stats(curt, L, n_years):
    """Curtailed hours, event lengths, share of hours keeping half the load, battery size."""
    lengths, energy = _events(curt)
    c = curt[curt > 0]
    if c.empty:
        return {"hours_per_year": 0.0, "events_per_year": 0.0, "mean_event_h": 0.0, "max_event_h": 0,
                "share_half_kept": 1.0, "battery_mwh": 0.0, "battery_mw": 0.0}
    return {
        "hours_per_year": len(c) / n_years,
        "events_per_year": len(lengths) / n_years,
        "mean_event_h": float(lengths.mean()),
        "max_event_h": int(lengths.max()),
        "share_half_kept": float((c <= 0.5 * L).mean()),
        "battery_mwh": float(energy.max()),
        "battery_mw": float(c.max()),
    }


def pooled_headroom(series, years, rate, mode="seasonal"):
    """Duke-style headroom: all hours of the given years pooled against their seasonal peaks."""
    year = np.asarray(series.index.tz_convert(TZ).year)
    s = series[np.isin(year, list(years))].dropna()
    return headroom(s, thresholds(s, years, mode), rate)


def relevel(series, levels, target_year):
    """Shift each year's hourly load by (target-year level − that year's level)."""
    year = np.asarray(series.index.tz_convert(TZ).year)
    shift = np.array([levels[target_year] - levels.get(y, np.nan) for y in year])
    return series + shift


def system_levels(annual, zones, years):
    """Summed weather-normalized load per year over zones that are full in every year."""
    full = annual[annual["full_year"] & annual["zone"].isin(zones) & annual["year"].isin(years)]
    complete = [z for z, g in full.groupby("zone") if set(years) <= set(g["year"])]
    return full[full["zone"].isin(complete)].groupby("year")["norm_mw"].sum().to_dict()


def run(A, pjm_series, out_dir):
    """Run Part C for Dominion and PJM; write the headroom tables and return them."""
    from .config import BASE_YEAR, RATES, TREATED
    from .measure import growth_paces
    out_dir = Path(out_dir)
    annual, eg, usable, last_year, dom_series = A["annual"], A["eg"], A["usable"], A["last_year"], A["dom_series"]
    ref_years = list(range(BASE_YEAR, last_year + 1))
    dom_growth, dom_growth_latest = growth_paces(eg)
    print(f"Reference years {ref_years[0]}-{ref_years[-1]}; {TREATED} extra-load growth ≈ {dom_growth:,.0f} MW/yr "
          f"on average, {dom_growth_latest:,.0f} MW in {last_year} alone")

    levels = {"DOM": system_levels(annual, [TREATED], ref_years), "PJM": system_levels(annual, usable, ref_years)}
    rows, by_year, ev_rows = [], [], []
    for name, series in {"DOM": dom_series, "PJM": pjm_series}.items():
        s = series[np.isin(np.asarray(series.index.tz_convert(TZ).year), ref_years)].dropna()
        s_year = np.asarray(s.index.tz_convert(TZ).year)
        replay = relevel(s, levels[name], last_year)  # every weather year at today's load level
        latest = s[s_year == last_year]
        for mode in ("seasonal", "annual"):
            thr = thresholds(s, ref_years, mode)  # highest load actually served
            for rate in RATES:
                L = headroom(latest, thr[latest.index], rate)
                curt = curtailment(latest, thr[latest.index], L)
                wx = [headroom(replay[s_year == y].dropna(), thr[s_year == y][replay[s_year == y].notna()], rate)
                      for y in ref_years if y in levels[name]] if last_year in levels[name] else []
                rows.append({"system": name, "mode": mode, "rate": rate, "headroom_mw": L,
                             **event_stats(curt, L, 1),
                             "years_of_growth": L / dom_growth if name == "DOM" else np.nan,
                             "years_latest_pace": L / dom_growth_latest if name == "DOM" else np.nan,
                             "weather_min_mw": min(wx) if wx else np.nan,
                             "weather_median_mw": float(np.median(wx)) if wx else np.nan})
                if mode == "seasonal":
                    lengths, _ = _events(curt)
                    ev_rows += [{"system": name, "rate": rate, "event_len_h": int(x)} for x in lengths]
                    by_year += [{"system": name, "weather_year": y, "rate": rate, "headroom_mw": h}
                                for y, h in zip([y for y in ref_years if y in levels[name]], wx)]

    duke_years = [y for y in ref_years if y <= 2024]  # Duke pooled 2016-2024; our zone data starts mid-2018
    duke = pd.DataFrame([{"system": n, "rate": rate, "headroom_mw": pooled_headroom(ser, duke_years, rate),
                          "years": f"{duke_years[0]}-{duke_years[-1]}"}
                         for n, ser in {"DOM": dom_series, "PJM": pjm_series}.items() for rate in RATES])
    print(f"Duke-style check (all {duke_years[0]}-{duke_years[-1]} hours pooled; Duke: PJM about 18 GW at 0.5%, 2016-2024):")
    print(duke.assign(rate=(100 * duke["rate"]).map(lambda v: f"{v:g}%")).round(0).to_string(index=False))

    hroom = pd.DataFrame(rows)
    hroom_year = pd.DataFrame(by_year)
    events = pd.DataFrame(ev_rows, columns=["system", "rate", "event_len_h"])
    show = hroom[hroom["mode"] == "seasonal"].copy()
    show["rate"] = (100 * show["rate"]).map(lambda x: f"{x:g}%")
    print(f"Headroom with {last_year} load (weather_* = today's load replayed through each year's weather):")
    print(show[["system", "rate", "headroom_mw", "weather_min_mw", "weather_median_mw", "hours_per_year",
                "mean_event_h", "max_event_h", "share_half_kept", "battery_mwh", "years_of_growth",
                "years_latest_pace"]].round(2).to_string(index=False))

    hroom.to_csv(out_dir / "headroom.csv", index=False)
    hroom_year.to_csv(out_dir / "headroom_by_year.csv", index=False)
    events.to_csv(out_dir / "events.csv", index=False)
    duke.to_csv(out_dir / "headroom_duke_style.csv", index=False)
    return {"hroom": hroom, "hroom_year": hroom_year, "events": events, "ref_years": ref_years, "duke": duke,
            "dom_growth": dom_growth, "dom_growth_latest": dom_growth_latest}
