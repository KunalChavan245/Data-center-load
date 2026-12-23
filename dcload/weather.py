"""Weather from Open-Meteo: daily actual temperatures and issue-safe day-ahead forecasts."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import FC_START, FORECAST_ZONES, START, TZ, ZONE_POINTS


ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

HIST_FC_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


class RateLimited(RuntimeError):
    """Open-Meteo hourly or daily limit reached."""


class NotAvailable(RuntimeError):
    """Open-Meteo says the requested data does not exist (HTTP 400)."""


def year_chunks(start, end):
    """Split a date range into calendar-year pieces."""
    cur, stop = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    while cur <= stop:
        last = min(pd.Timestamp(year=cur.year, month=12, day=31), stop)
        out.append((cur.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")))
        cur = last + pd.Timedelta("1D")
    return out


def _om_get(url, params, tries=4):
    """GET from Open-Meteo with retries; RateLimited on hourly/daily limits."""
    err = ""
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=120)
        except requests.RequestException as e:
            err = str(e)
            time.sleep(5 * 2 ** i)
            continue
        if r.status_code == 200:
            return r.json()
        try:
            reason = str(r.json().get("reason", r.text))
        except Exception:
            reason = r.text
        if r.status_code == 429 and "minut" not in reason.lower():
            when = "tomorrow" if "daily" in reason.lower() else "in about an hour"
            raise RateLimited(f"Open-Meteo limit hit ({reason}); rerun this cell {when}, cached years are kept.")
        err = f"HTTP {r.status_code}: {reason}"
        if r.status_code == 400:
            raise NotAvailable(err)
        time.sleep(60 if r.status_code == 429 else 5 * 2 ** i)
    raise RuntimeError(f"Open-Meteo request failed after {tries} tries ({err}); "
                       "wait a few minutes and rerun this cell, cached years are kept.")


def fetch_point(lat, lon, start, end, kind, cache_dir, url=None):
    """Daily mean temperature ('actual') or day-ahead forecast ('forecast') for one point."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = {"actual": "actual"}.get(kind, "fcraw" if url is None else "forecast_hist")
    settled = pd.Timestamp.now().normalize() - pd.Timedelta("10D")
    frames = []
    for a, b in year_chunks(start, end):
        path = cache_dir / f"{tag}_{lat:.2f}_{lon:.2f}_{a}_{b}.parquet"
        if path.exists():
            frames.append(_issue_safe(pd.read_parquet(path)))
            continue
        base = {"latitude": lat, "longitude": lon, "start_date": a, "end_date": b}
        if kind == "actual":
            js = _om_get(ARCHIVE_URL, {**base, "daily": "temperature_2m_mean", "timezone": TZ})
            df = pd.DataFrame({"date": pd.to_datetime(js["daily"]["time"]),
                               "tmean": pd.to_numeric(pd.Series(js["daily"]["temperature_2m_mean"]), errors="coerce")})
        else:
            var = "temperature_2m_previous_day1,temperature_2m_previous_day2" if url is None else "temperature_2m"
            js = _om_get(url or PREV_RUNS_URL, {**base, "hourly": var, "models": "gfs_seamless", "timezone": "GMT"})
            h = js["hourly"]
            ts = pd.to_datetime(h["time"]).tz_localize("UTC")
            col = lambda tag: pd.to_numeric(pd.Series(h[next(k for k in h if k.startswith(tag))]), errors="coerce")
            if url is None:  # keep both raw values in the cache; pick per hour below
                df = pd.DataFrame({"ts_utc": ts, "d1": col("temperature_2m_previous_day1"),
                                   "d2": col("temperature_2m_previous_day2")})
            else:
                df = pd.DataFrame({"ts_utc": ts, "temp_fc": col("temperature_2m")})
        if pd.Timestamp(b) < settled:
            df.to_parquet(path)
        frames.append(_issue_safe(df))
        time.sleep(0.3)
    return pd.concat(frames, ignore_index=True)


def _issue_safe(df):
    """Pick the forecast that was published by 10:00 the day before each target hour."""
    if "d1" not in df:
        return df
    # a 24h-old run started at most ~05:00 local is published (~4-5 h later) before 10:00 the day before
    late = np.asarray(df["ts_utc"].dt.tz_convert(TZ).dt.hour) >= 6
    return pd.DataFrame({"ts_utc": df["ts_utc"], "temp_fc": np.where(late, df["d2"], df["d1"])})


def zone_weather(points, kind, start, end, cache_dir, url=None):
    """Average of each zone's points: daily actuals or hourly forecasts."""
    out = []
    n = sum(len(p) for p in points.values())
    print(f"Fetching {kind} weather for {n} points, {start} to {end} ...")
    for z, pts in points.items():
        frames = [fetch_point(lat, lon, start, end, kind, Path(cache_dir) / "weather", url) for lat, lon in pts]
        key = "date" if kind == "actual" else "ts_utc"
        df = pd.concat(frames).groupby(key, as_index=False).mean(numeric_only=True)
        df.insert(0, "zone", z)
        out.append(df)
    return pd.concat(out, ignore_index=True)


def daily_from_hourly(wx):
    """Local-date daily mean temperature from hourly rows (days with 20+ hours)."""
    d = wx.assign(date=wx["ts_utc"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize())
    g = d.groupby(["zone", "date"])["temp_c"].agg(["mean", "count"]).reset_index()
    g = g[(g["count"] >= 20) & (g["date"] >= pd.Timestamp(START))]
    return g.rename(columns={"mean": "tmean"})[["zone", "date", "tmean"]].reset_index(drop=True)


def load_weather(zones, syn=None, cache_dir="cache"):
    """Daily actual mean temperature per zone (simulated when syn is given)."""
    if syn is not None:
        wx = syn["weather"]
        return daily_from_hourly(wx[wx["zone"].isin(list(zones))])
    end = (pd.Timestamp.now() - pd.Timedelta("7D")).strftime("%Y-%m-%d")
    return zone_weather({z: ZONE_POINTS[z] for z in zones}, "actual", START, end, cache_dir)


def load_forecast_weather(syn=None, cache_dir="cache"):
    """Hourly day-ahead forecast temperature for FORECAST_ZONES, and its source."""
    if syn is not None:
        wx = syn["weather"]
        keep = wx["zone"].isin(FORECAST_ZONES) & (wx["ts_utc"] >= pd.Timestamp(FC_START, tz="UTC"))
        return wx.loc[keep, ["zone", "ts_utc", "temp_fc"]].reset_index(drop=True), "simulated"
    end = (pd.Timestamp.now() - pd.Timedelta("2D")).strftime("%Y-%m-%d")
    pts = {z: ZONE_POINTS[z] for z in FORECAST_ZONES}
    try:
        return zone_weather(pts, "forecast", FC_START, end, cache_dir), "gfs_issue_safe"
    except NotAvailable as e:
        print(f"Previous Runs API has no data for this request ({e}).\n"
              "Using the Historical Forecast API instead: close to actual weather, so Part B is optimistic.")
        return zone_weather(pts, "forecast", FC_START, end, cache_dir, url=HIST_FC_URL), "historical_forecast"


def daily_normals(daily):
    """Normal temperature per zone and date: that calendar day's average over all years."""
    d = daily[["zone", "date", "tmean"]].copy()
    md = d["date"].dt.strftime("%m-%d").replace("02-29", "02-28")
    d["doy"] = pd.to_datetime("2001-" + md.astype(str)).dt.dayofyear.to_numpy()
    clim = d.groupby(["zone", "doy"])["tmean"].mean()
    parts = []
    for z, s in clim.groupby(level=0):
        s = s.droplevel(0).reindex(range(1, 366)).interpolate(limit_direction="both")
        ext = pd.concat([s.iloc[-3:], s, s.iloc[:3]])
        smooth = ext.rolling(7, center=True).mean().iloc[3:-3].to_numpy()
        parts.append(pd.DataFrame({"zone": z, "doy": range(1, 366), "tmean_normal": smooth}))
    norm = pd.concat(parts, ignore_index=True)
    return d.merge(norm, on=["zone", "doy"], how="left")[["zone", "date", "tmean_normal"]]
