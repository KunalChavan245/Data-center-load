"""Simulated grid data with planted effects, for the smoke test."""

import holidays
import numpy as np
import pandas as pd

from .config import BASE_YEAR, SMOKE_END, START, TZ, ZONE_POINTS


BASE_MW = {
    "AE": 1100, "AEP": 15000, "AP": 5500, "ATSI": 7500, "BC": 3500, "CE": 11000, "DAY": 1900,
    "DEOK": 3000, "DOM": 11500, "DPL": 2100, "DUQ": 1500, "EKPC": 1600, "JC": 2600, "ME": 1700,
    "PE": 4300, "PEP": 3300, "PL": 4500, "PN": 1800, "PS": 5000, "RECO": 170,
}

PLANTED = {  # zone: (MW added by 2025-12-31, ramp start)
    "DOM": (3000, "2018-07-01"),
    "AEP": (800, "2021-01-01"),
    "CE": (500, "2022-01-01"),
}


def _ramp(idx, mw, start, end="2025-12-31"):
    """Linear ramp from 0 at start to mw at end, continuing at the same slope."""
    t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    frac = ((idx - t0) / (t1 - t0)).to_numpy(dtype=float)
    return mw * np.clip(frac, 0, None)


def make_synthetic(seed=0):
    """Simulated zone loads, PJM total, weather and the planted truths."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(START, SMOKE_END + " 23:00", freq="h", tz="UTC")
    loc = idx.tz_convert(TZ)
    hour, doy = np.asarray(loc.hour), np.asarray(loc.dayofyear)
    wkend = np.asarray(loc.dayofweek >= 5)
    hol = np.asarray(loc.normalize().tz_localize(None).isin(pd.to_datetime(list(holidays.US(years=range(2018, 2027))))))
    days = np.asarray((loc.normalize().tz_localize(None) - pd.Timestamp(START)).days)
    n_days = days.max() + 1
    yrs = ((idx - pd.Timestamp(START, tz="UTC")) / pd.Timedelta("365.25D")).to_numpy()
    trend = 1 - 0.003 * yrs

    def ar1(n, phi, sd):
        e = rng.normal(0, sd, n)
        for i in range(1, n):
            e[i] += phi * e[i - 1]
        return e

    common = ar1(n_days, 0.7, 2.5)
    shape = 1 + 0.10 * np.sin(2 * np.pi * (hour - 8) / 24)
    zone_rows, wx_rows, extra = [], [], {}
    pjm_total = np.zeros(len(idx))
    for z, base in BASE_MW.items():
        lat = np.mean([p[0] for p in ZONE_POINTS[z]])
        anom = (0.8 * common + ar1(n_days, 0.6, 1.5))[days]
        temp = (13 - 0.6 * (lat - 39) - 12 * np.cos(2 * np.pi * (doy - 20) / 365.25)
                + 5 * np.sin(2 * np.pi * (hour - 9) / 24) + anom + rng.normal(0, 0.8, len(idx)))
        temp_fc = temp + rng.normal(0, 1.5, len(idx))
        r = rng.uniform(0.8, 1.2)
        weather = 1 + r * (0.025 * np.clip(temp - 18, 0, None) + 0.012 * np.clip(12 - temp, 0, None))
        zt = trend if z == "DOM" else 1 + (trend - 1) + rng.normal(0, 0.002) * yrs  # own random trend
        mw = base * zt * shape * np.where(wkend, 0.93, 1) * np.where(hol, 0.92, 1) * weather
        mw *= 1 + rng.normal(0, 0.01, len(idx))
        add = _ramp(idx, *PLANTED[z]) if z in PLANTED else np.zeros(len(idx))
        extra[z] = add
        mw = mw + add
        pjm_total += mw
        imputed = rng.random(len(idx)) < 0.005
        mw_obs = mw.copy()
        mw_obs[rng.random(len(idx)) < 0.0005] = np.nan  # a few gaps
        if z == "RECO":
            mw_obs[np.asarray(idx.tz_convert(TZ).year) == 2021] = np.nan  # a missing year, like real data
        zone_rows.append(pd.DataFrame({"zone": z, "ts_utc": idx, "mw": mw_obs, "imputed": imputed}))
        wx_rows.append(pd.DataFrame({"zone": z, "ts_utc": idx, "temp_c": temp, "temp_fc": temp_fc}))
    official = pjm_total * (1 + rng.normal(0, 0.025, len(idx)))
    pjm = pd.DataFrame({"ts_utc": idx, "mw": pjm_total, "official_fc": official})

    years = pd.Series(idx.year, index=idx)
    f_mean = pd.Series(trend, index=idx).groupby(years.values).mean()

    def excess_truth(z):
        e = pd.Series(extra[z], index=idx).groupby(years.values).mean()
        return {int(y): float(e[y] - e[BASE_YEAR] * f_mean[y] / f_mean[BASE_YEAR]) for y in range(BASE_YEAR, 2026)}

    truth = {
        "dom_excess_by_year": excess_truth("DOM"),
        "aep_extra_mw_2025": excess_truth("AEP")[2025],
        "ce_extra_mw_2025": excess_truth("CE")[2025],
    }
    return {
        "zone_hourly": pd.concat(zone_rows, ignore_index=True),
        "pjm_hourly": pjm,
        "weather": pd.concat(wx_rows, ignore_index=True),
        "truth": truth,
    }
