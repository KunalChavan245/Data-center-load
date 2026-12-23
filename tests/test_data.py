import numpy as np
import pytest
import pandas as pd

from conftest import nbfunc


def test_synthetic_shapes():
    ns = nbfunc("make_synthetic")
    s = ns["make_synthetic"](seed=0)
    zh, pjm, wx, truth = s["zone_hourly"], s["pjm_hourly"], s["weather"], s["truth"]
    assert set(zh["zone"].unique()) == set(ns["ZONE_POINTS"])
    assert list(zh.columns) == ["zone", "ts_utc", "mw", "imputed"]
    dom = zh[zh["zone"] == "DOM"].sort_values("ts_utc")
    assert dom["ts_utc"].iloc[0] == pd.Timestamp("2018-07-01", tz="UTC")
    assert dom["ts_utc"].iloc[-1] == pd.Timestamp("2026-11-30 23:00", tz="UTC")
    assert (dom["ts_utc"].diff().dropna() == pd.Timedelta("1h")).all()
    assert list(pjm.columns) == ["ts_utc", "mw", "official_fc"]
    assert list(wx.columns) == ["zone", "ts_utc", "temp_c", "temp_fc"]
    assert {"dom_excess_by_year", "aep_extra_mw_2025", "ce_extra_mw_2025"} <= set(truth)
    # planted DOM excess grows to roughly 3000 MW minus its 2019 level
    assert 2300 < truth["dom_excess_by_year"][2025] < 2900


def test_normalize_subregion_pudl_and_eia_match():
    ns = nbfunc("normalize_subregion")
    pudl = pd.DataFrame({
        "datetime_utc": pd.to_datetime(["2024-01-01 06:00", "2024-01-01 07:00", "2024-01-01 06:00"]),
        "balancing_authority_code_eia": ["PJM", "PJM", "MISO"],
        "balancing_authority_subregion_code_eia": ["DOM", "DOM", "X"],
        "demand_reported_mwh": [100.0, np.nan, 5.0],
        "demand_imputed_pudl_mwh": [100.0, 110.0, 5.0],
        "demand_imputed_pudl_mwh_imputation_code": [None, "missing", None],
    })
    eia = pd.DataFrame({
        "Balancing Authority": ["PJM", "PJM", "MISO"],
        "Sub-Region": ["DOM", "DOM", "X"],
        "UTC Time at End of Hour": ["01/01/2024 6:00:00 AM", "01/01/2024 7:00:00 AM", "01/01/2024 6:00:00 AM"],
        "Demand (MW)": ["100", "110", "5"],
    })
    a = ns["normalize_subregion"](pudl).reset_index(drop=True)
    b = ns["normalize_subregion"](eia).reset_index(drop=True)
    assert list(a.columns) == ["zone", "ts_utc", "mw", "imputed"]
    pd.testing.assert_frame_equal(a[["zone", "ts_utc", "mw"]], b[["zone", "ts_utc", "mw"]])
    # both sources stamp the END of the hour; output is the START of the hour
    assert a["ts_utc"].iloc[0] == pd.Timestamp("2024-01-01 05:00", tz="UTC")
    assert a["imputed"].tolist() == [False, True]


def test_normalize_subregion_maps_zone_aliases():
    ns = nbfunc("normalize_subregion")
    eia = pd.DataFrame({
        "Balancing Authority": ["PJM", "PJM"],
        "Sub-Region": ["AECO", "COMED"],
        "UTC Time at End of Hour": ["01/01/2024 6:00:00 AM"] * 2,
        "Demand (MW)": ["1,000", "2,000"],
    })
    out = ns["normalize_subregion"](eia)
    assert sorted(out["zone"]) == ["AE", "CE"]
    assert sorted(out["mw"]) == [1000.0, 2000.0]


def test_normalize_ops_reads_forecast():
    ns = nbfunc("normalize_ops")
    pudl = pd.DataFrame({
        "datetime_utc": pd.to_datetime(["2024-01-01 06:00", "2024-01-01 06:00"]),
        "balancing_authority_code_eia": ["PJM", "MISO"],
        "demand_imputed_pudl_mwh": [90000.0, 1.0],
        "demand_reported_mwh": [90000.0, 1.0],
        "demand_forecast_mwh": [91000.0, 1.0],
    })
    out = ns["normalize_ops"](pudl)
    assert list(out.columns) == ["ts_utc", "mw", "official_fc"]
    assert out.iloc[0].tolist()[1:] == [90000.0, 91000.0]


def test_clean_hourly_dedupes_and_fills_gaps():
    ns = nbfunc("clean_hourly")
    ts = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 02:00"], utc=True)
    df = pd.DataFrame({"zone": "DOM", "ts_utc": ts, "mw": [1.0, 1.5, 3.0], "imputed": False})
    out = ns["clean_hourly"](df, "zone")
    assert len(out) == 3
    assert out["ts_utc"].tolist() == list(pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"))
    assert np.isnan(out["mw"].iloc[1])
    assert out["mw"].iloc[0] == 1.0  # first duplicate kept


def test_download_first_lists_all_urls_on_failure(tmp_path, monkeypatch):
    ns = nbfunc("download_first")

    class Resp:
        status_code = 404
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def raise_for_status(self): raise ns["requests"].HTTPError("404")

    monkeypatch.setattr(ns["requests"], "get", lambda *a, **k: Resp())
    try:
        ns["download_first"](["https://a/x.parquet", "https://b/x.parquet"], tmp_path / "x.parquet")
    except RuntimeError as e:
        assert "https://a/x.parquet" in str(e) and "https://b/x.parquet" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_importing_modules_creates_no_folders(tmp_path, monkeypatch):
    import importlib
    import sys
    monkeypatch.chdir(tmp_path)
    for m in [m for m in list(sys.modules) if m.startswith("dcload")]:
        del sys.modules[m]
    from conftest import ROOT
    for f in sorted((ROOT / "dcload").glob("*.py")):
        importlib.import_module(f"dcload.{f.stem}")
    assert list(tmp_path.iterdir()) == []  # paths are only made by main.run / the notebook


def test_read_eia_csv_raises_for_a_missing_past_half_year(tmp_path, monkeypatch):
    ns = nbfunc("read_eia_csv")
    tried = []

    def fake_download(urls, dest):
        tried.extend(urls)
        if "2021_Jan_Jun" in urls[0]:
            raise RuntimeError("All downloads failed:\n  " + urls[0] + " -> 404")
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_text("Balancing Authority,Demand (MW)\nPJM,1\n")
        return dest

    from pathlib import Path
    monkeypatch.setitem(ns["read_eia_csv"].__globals__, "download_first", fake_download)
    with pytest.raises(RuntimeError, match="2021_Jan_Jun"):
        ns["read_eia_csv"]("SUBREGION", tmp_path)


def test_read_eia_csv_reuses_cache_when_refresh_fails(tmp_path, monkeypatch):
    ns = nbfunc("read_eia_csv")
    from pathlib import Path
    now = pd.Timestamp.now()
    cached = tmp_path / "eia" / f"SUBREGION_{now.year - 1}_Jul_Dec.csv"
    cached.parent.mkdir(parents=True)
    cached.write_text("Balancing Authority,Demand (MW)\nPJM,7\n")

    def fake_download(urls, dest):
        if f"{now.year - 1}_Jul_Dec" in urls[0] or f"{now.year}_Jul_Dec" in urls[0]:
            raise RuntimeError("All downloads failed:\n  " + urls[0] + " -> timeout")
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_text("Balancing Authority,Demand (MW)\nPJM,1\n")
        return dest

    monkeypatch.setitem(ns["read_eia_csv"].__globals__, "download_first", fake_download)
    df = ns["read_eia_csv"]("SUBREGION", tmp_path)
    assert 7 in df["Demand (MW)"].tolist()  # stale-but-cached half-year kept


def test_read_pudl_uses_cached_copy_when_refresh_fails(tmp_path, monkeypatch, capsys):
    ns = nbfunc("read_pudl")
    from pathlib import Path
    import os
    path = tmp_path / "pudl" / "t.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"balancing_authority_code_eia": ["PJM", "MISO"], "x": [1, 2]}).to_parquet(path)
    old = path.stat().st_mtime - 40 * 86400
    os.utime(path, (old, old))  # older than REFRESH_DAYS

    def fail(urls, dest):
        raise RuntimeError("All downloads failed")

    monkeypatch.setitem(ns["read_pudl"].__globals__, "download_first", fail)
    df = ns["read_pudl"]("t", tmp_path)
    assert df["x"].tolist() == [1]
    assert "cached copy" in capsys.readouterr().out
