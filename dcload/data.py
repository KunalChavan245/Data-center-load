"""Download and clean hourly demand: PJM zones and PJM as a whole (EIA-930 via PUDL)."""

import os
import time
from pathlib import Path

import pandas as pd
import requests

from .config import EIA_CSV, PUDL_BASES, REFRESH_DAYS, START, ZONE_ALIASES, ZONE_POINTS


def fresh(path, days=REFRESH_DAYS):
    """True if the file exists and is newer than `days`."""
    p = Path(path)
    return p.exists() and (time.time() - p.stat().st_mtime) < days * 86400


def download_first(urls, dest):
    """Download the first URL that works to dest; raise listing every URL tried."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                done = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if done % (100 << 20) < (1 << 20):
                            print(f"  {dest.name}: {done / 1e6:,.0f} MB")
            os.replace(tmp, dest)
            return dest
        except Exception as e:
            errors.append(f"{url} -> {e}")
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError("All downloads failed:\n  " + "\n  ".join(errors))


def read_pudl(table, cache_dir):
    """Download (cached) a PUDL parquet table and keep only PJM rows."""
    path = Path(cache_dir) / "pudl" / f"{table}.parquet"
    if not fresh(path):
        print(f"Downloading {table} ...")
        try:
            download_first([b + f"{table}.parquet" for b in PUDL_BASES], path)
        except RuntimeError:
            if not path.exists():
                raise
            print(f"Refresh of {table} failed; using the cached copy from "
                  f"{pd.Timestamp(path.stat().st_mtime, unit='s'):%Y-%m-%d}.")
    try:
        return pd.read_parquet(path, filters=[("balancing_authority_code_eia", "==", "PJM")])
    except Exception:
        df = pd.read_parquet(path)
        return df[df["balancing_authority_code_eia"].astype(str) == "PJM"]


def read_eia_csv(kind, cache_dir):
    """Fallback: EIA six-month CSV files (kind = 'SUBREGION' or 'BALANCE')."""
    frames, now = [], pd.Timestamp.now()
    for year in range(2018, now.year + 1):
        for half, first, last in (("Jan_Jun", 1, 6), ("Jul_Dec", 7, 12)):
            if (year == 2018 and half == "Jan_Jun") or pd.Timestamp(year=year, month=first, day=1) > now:
                continue
            ended = pd.Timestamp(year=year, month=last, day=1) + pd.offsets.MonthEnd(0) < now.normalize()
            path = Path(cache_dir) / "eia" / f"{kind}_{year}_{half}.csv"
            url = EIA_CSV.format(kind=kind, year=year, half=half)
            if not path.exists() or year >= now.year - 1:
                try:
                    download_first([url], path)
                except RuntimeError as e:
                    if path.exists():
                        print(f"Refresh of {path.name} failed; using the cached copy.")
                    elif ended:
                        raise RuntimeError(f"EIA file for a finished half-year could not be downloaded: {url}") from e
                    else:
                        continue  # current half-year not published yet
            frames.append(pd.read_csv(path, low_memory=False))
    if not frames:
        raise RuntimeError(f"No EIA {kind} files could be downloaded.")
    return pd.concat(frames, ignore_index=True)


def _eia_time(s):
    """Parse EIA 'UTC Time at End of Hour' strings."""
    try:
        return pd.to_datetime(s, format="%m/%d/%Y %I:%M:%S %p", utc=True)
    except (ValueError, TypeError):
        return pd.to_datetime(s, format="mixed", utc=True)


def _num(s):
    """Numbers that may contain thousands separators."""
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce").astype(float)


def normalize_subregion(df):
    """Zone-hour PJM demand from PUDL or EIA CSV columns."""
    if "datetime_utc" in df.columns:
        d = df[df["balancing_authority_code_eia"].astype(str) == "PJM"]
        mw_col = "demand_imputed_pudl_mwh" if "demand_imputed_pudl_mwh" in d else "demand_reported_mwh"
        code = "demand_imputed_pudl_mwh_imputation_code"
        out = pd.DataFrame({
            "zone": d["balancing_authority_subregion_code_eia"].astype(str).to_numpy(),
            "ts_utc": pd.to_datetime(d["datetime_utc"], utc=True).to_numpy(),
            "mw": _num(d[mw_col]).to_numpy(),
            "imputed": d[code].notna().to_numpy() if code in d else False,
        })
    else:
        d = df.rename(columns=lambda c: str(c).strip())
        d = d[d["Balancing Authority"].astype(str).str.strip() == "PJM"]
        utc_col = next(c for c in d.columns if "UTC Time" in c)
        dem = "Demand (MW)" if "Demand (MW)" in d else next(
            c for c in d.columns if "Demand" in c and "Forecast" not in c)
        out = pd.DataFrame({
            "zone": d["Sub-Region"].astype(str).to_numpy(),
            "ts_utc": _eia_time(d[utc_col]).to_numpy(),
            "mw": _num(d[dem]).to_numpy(),
            "imputed": False,
        })
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True) - pd.Timedelta("1h")
    out["zone"] = out["zone"].str.strip().str.upper().replace(ZONE_ALIASES)
    out["imputed"] = out["imputed"].astype(bool)
    return out[["zone", "ts_utc", "mw", "imputed"]].reset_index(drop=True)


def normalize_ops(df):
    """PJM-wide hourly demand and PJM's day-ahead forecast."""
    if "datetime_utc" in df.columns:
        d = df[df["balancing_authority_code_eia"].astype(str) == "PJM"]
        mw_col = "demand_imputed_pudl_mwh" if "demand_imputed_pudl_mwh" in d else "demand_reported_mwh"
        out = pd.DataFrame({
            "ts_utc": pd.to_datetime(d["datetime_utc"], utc=True).to_numpy(),
            "mw": _num(d[mw_col]).to_numpy(),
            "official_fc": _num(d["demand_forecast_mwh"]).to_numpy(),
        })
    else:
        d = df.rename(columns=lambda c: str(c).strip())
        d = d[d["Balancing Authority"].astype(str).str.strip() == "PJM"]
        utc_col = next(c for c in d.columns if "UTC Time" in c)
        out = pd.DataFrame({
            "ts_utc": _eia_time(d[utc_col]).to_numpy(),
            "mw": _num(d["Demand (MW)"]).to_numpy(),
            "official_fc": _num(d[next(c for c in d.columns if "Forecast" in c)]).to_numpy(),
        })
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True) - pd.Timedelta("1h")
    return out.reset_index(drop=True)


def clean_hourly(df, key):
    """Drop duplicate hours (keep first) and give each series a full hourly index."""
    df = df.sort_values([key, "ts_utc"] if key else "ts_utc", kind="stable")
    df = df.drop_duplicates([key, "ts_utc"] if key else ["ts_utc"], keep="first")
    parts = []
    groups = df.groupby(key, sort=True) if key else [(None, df)]
    for k, g in groups:
        full = pd.date_range(g["ts_utc"].min(), g["ts_utc"].max(), freq="h")
        g = g.set_index("ts_utc").reindex(full)
        g.index.name = "ts_utc"
        if key:
            g[key] = k
        if "imputed" in g:
            g["imputed"] = g["imputed"].fillna(False).astype(bool)
        parts.append(g.reset_index())
    cols = list(df.columns)
    return pd.concat(parts, ignore_index=True)[cols]


def load_demand(syn=None, cache_dir="cache"):
    """Zone-hour and PJM-hour demand (simulated when syn is given)."""
    if syn is not None:
        zh, pjm = syn["zone_hourly"], syn["pjm_hourly"]
    else:
        try:
            zh = normalize_subregion(read_pudl("out_eia930__hourly_subregion_demand", cache_dir))
            pjm = normalize_ops(read_pudl("out_eia930__hourly_operations", cache_dir))
        except RuntimeError as e:
            print(f"PUDL unavailable ({e}); falling back to EIA CSV files.")
            zh = normalize_subregion(read_eia_csv("SUBREGION", cache_dir))
            pjm = normalize_ops(read_eia_csv("BALANCE", cache_dir))
    zh = zh[zh["ts_utc"] >= pd.Timestamp(START, tz="UTC")]
    pjm = pjm[pjm["ts_utc"] >= pd.Timestamp(START, tz="UTC")]
    unknown = sorted(set(zh["zone"]) - set(ZONE_POINTS))
    if unknown:
        print("Skipping zones with no weather points:", unknown)
    zh = zh[zh["zone"].isin(list(ZONE_POINTS))]
    return clean_hourly(zh, "zone"), clean_hourly(pjm, None)
