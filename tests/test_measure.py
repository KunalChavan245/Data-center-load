import numpy as np
import pandas as pd
import pytest

from conftest import nbfunc


def _annual(rows):
    return pd.DataFrame(rows, columns=["zone", "year", "norm_mw", "full_year"])


def test_daily_panel_local_days_and_min_hours():
    ns = nbfunc("daily_panel")
    ts = pd.date_range("2024-01-01 05:00", periods=48, freq="h", tz="UTC")  # = two local days
    zh = pd.DataFrame({"zone": "DOM", "ts_utc": ts, "mw": 100.0, "imputed": False})
    zh.loc[30:, "mw"] = np.nan  # second local day keeps only 6 hours
    wx = pd.DataFrame({"zone": "DOM", "date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "tmean": [1.0, 2.0]})
    p = ns["daily_panel"](zh, wx)
    assert p["date"].tolist() == [pd.Timestamp("2024-01-01")]
    row = p.iloc[0]
    assert row["mw"] == 100.0 and row["tmean"] == 1.0 and row["year"] == 2024 and row["dow"] == 0
    assert {"tmean_normal", "holiday", "ym"} <= set(p.columns)
    assert bool(row["holiday"])  # New Year's Day


def test_normalize_recovers_flat_step():
    ns = nbfunc("normalize_zone")
    rng = np.random.default_rng(1)
    dates = pd.date_range("2019-01-01", "2021-12-31", freq="D")
    doy = dates.dayofyear.to_numpy()
    normal = 13 - 12 * np.cos(2 * np.pi * (doy - 20) / 365.25)
    t = normal + rng.normal(0, 4, len(dates))
    step = np.where(dates >= "2020-07-01", 500.0, 0.0)
    mw = 1000 + 30 * np.clip(t - 18, 0, None) + 20 * np.clip(12 - t, 0, None) + step + rng.normal(0, 10, len(dates))
    d = pd.DataFrame({"date": dates, "mw": mw, "tmean": t, "tmean_normal": normal,
                      "dow": dates.dayofweek, "holiday": False, "year": dates.year,
                      "ym": dates.strftime("%Y-%m")})
    out = ns["normalize_zone"](d)
    assert list(out.columns) == ["date", "norm_mw"] and len(out) == len(d)
    annual = out.groupby(out["date"].dt.year)["norm_mw"].mean()
    assert annual[2021] - annual[2019] == pytest.approx(500, abs=25)


def test_excess_growth_formula():
    ns = nbfunc("excess_growth")
    a = _annual([("T", 2019, 1000, True), ("T", 2020, 1100, True),
                 ("C1", 2019, 100, True), ("C1", 2020, 102, True),
                 ("C2", 2019, 300, True), ("C2", 2020, 309, True)])
    e = ns["excess_growth"](a, "T", ["C1", "C2"], base=2019, n_boot=200, seed=0).set_index("year")
    assert list(e.columns) == ["excess_mw", "lo", "hi", "growth_pct", "control_growth_pct"]
    assert e.loc[2019, "excess_mw"] == pytest.approx(0)
    assert e.loc[2020, "excess_mw"] == pytest.approx(72.5)
    assert e.loc[2020, "control_growth_pct"] == pytest.approx(2.75)
    assert e.loc[2020, "lo"] <= 72.5 <= e.loc[2020, "hi"]


def test_excess_growth_uses_full_years_only():
    ns = nbfunc("excess_growth")
    a = _annual([("T", 2019, 1000, True), ("T", 2020, 1100, False),
                 ("C1", 2019, 100, True), ("C1", 2020, 102, False)])
    e = ns["excess_growth"](a, "T", ["C1"], base=2019, n_boot=0)
    assert e["year"].tolist() == [2019]


def test_placebo_one_row_per_zone_year():
    ns = nbfunc("placebo")
    rows = []
    for z, base in [("A", 100), ("B", 200), ("C", 300)]:
        for i, y in enumerate([2019, 2020, 2021]):
            rows.append((z, y, base * (1 + 0.01 * i), True))
    p = ns["placebo"](_annual(rows), ["A", "B", "C"])
    assert list(p.columns) == ["zone", "year", "excess_mw", "excess_pct"] and len(p) == 9
    assert p["excess_mw"].abs().max() < 1e-9


def test_radar_skips_zone_without_base_year():
    ns = nbfunc("radar")
    rows = [("T", 2019, 1000, True), ("T", 2020, 1200, True),
            ("NEW", 2020, 500, True),
            ("C1", 2019, 100, True), ("C1", 2020, 101, True),
            ("C2", 2019, 200, True), ("C2", 2020, 202, True)]
    r = ns["radar"](_annual(rows), ["T", "NEW", "C1", "C2"], ["C1", "C2"])
    assert list(r.columns) == ["zone", "excess_mw_last", "excess_pct_last", "rank"]
    assert "NEW" not in set(r["zone"])
    top = r.iloc[0]
    assert top["zone"] == "T" and top["rank"] == 1
    assert top["excess_mw_last"] == pytest.approx(1000 * (0.2 - 0.01))


def test_zone_annual_flags_partial_year_and_mild_nights():
    ns = nbfunc("zone_annual")
    ts = pd.date_range("2019-01-01 05:00", "2020-07-01 04:00", freq="h", tz="UTC")
    zh = pd.DataFrame({"zone": "DOM", "ts_utc": ts, "mw": 100.0, "imputed": False})
    local = ts.tz_convert("America/New_York")
    zh.loc[np.asarray(local.hour) == 2, "mw"] = 50.0
    days = pd.date_range("2019-01-01", "2020-06-30", freq="D")
    pn = pd.DataFrame({"zone": "DOM", "date": days, "tmean": 15.0, "norm_mw": 98.0, "year": days.year})
    a = ns["zone_annual"](pn, zh).set_index("year")
    assert bool(a.loc[2019, "full_year"]) and not bool(a.loc[2020, "full_year"])
    assert a.loc[2019, "peak_mw"] == 100.0 and a.loc[2019, "norm_mw"] == 98.0
    assert a.loc[2019, "mild_night_mw"] == pytest.approx((3 * 100 + 50) / 4, abs=0.1)  # DST days shift it slightly
    assert a.loc[2019, "load_factor"] == pytest.approx(a.loc[2019, "raw_mean_mw"] / 100.0)


def test_load_demand_skips_unknown_zone(capsys):
    ns = nbfunc("load_demand")
    ts = pd.date_range("2019-01-01", periods=3, freq="h", tz="UTC")
    zh = pd.DataFrame({"zone": ["DOM"] * 3 + ["XYZ"] * 3, "ts_utc": list(ts) * 2, "mw": 1.0, "imputed": False})
    pjm = pd.DataFrame({"ts_utc": ts, "mw": 2.0, "official_fc": 2.0})
    z, p = ns["load_demand"]({"zone_hourly": zh, "pjm_hourly": pjm})
    assert set(z["zone"]) == {"DOM"}
    assert "XYZ" in capsys.readouterr().out


def test_quality_flags_heavily_imputed():
    ns = nbfunc("quality_table")
    ts = pd.date_range("2019-01-01 05:00", "2020-01-01 04:00", freq="h", tz="UTC")
    zh = pd.DataFrame({"zone": "DOM", "ts_utc": ts, "mw": 1.0, "imputed": False})
    zh.loc[: int(len(ts) * 0.2), "imputed"] = True
    q = ns["quality_table"](zh)
    row = q[(q["zone"] == "DOM") & (q["year"] == 2019)].iloc[0]
    assert row["pct_imputed"] == pytest.approx(20, abs=0.1)
    assert bool(row["flag"])


def test_season_peaks():
    ns = nbfunc("season_peak")
    ts = pd.date_range("2019-01-01", "2020-12-31 23:00", freq="h", tz="UTC")
    s = pd.Series(1.0, index=ts)
    s[pd.Timestamp("2019-07-10 18:00", tz="UTC")] = 9.0
    s[pd.Timestamp("2020-01-15 12:00", tz="UTC")] = 7.0  # winter 2019-20
    s[pd.Timestamp("2019-01-15 12:00", tz="UTC")] = 8.0  # winter 2018-19, not 2019-20
    assert ns["season_peak"](s, "summer", 2019) == 9.0
    assert ns["season_peak"](s, "winter", 2019) == 7.0


def test_excess_growth_on_overnight_column():
    ns = nbfunc("excess_growth")
    a = _annual([("T", 2019, 0, True), ("T", 2020, 0, True), ("C1", 2019, 0, True), ("C1", 2020, 0, True)])
    a["mild_night_mw"] = [500.0, 600.0, 100.0, 100.0]
    e = ns["excess_growth"](a, "T", ["C1"], n_boot=0, col="mild_night_mw").set_index("year")
    assert e.loc[2020, "excess_mw"] == pytest.approx(100.0)


def test_complete_controls_drops_zones_with_gaps():
    ns = nbfunc("complete_controls")
    a = _annual([("A", 2019, 1, True), ("A", 2020, 1, True), ("A", 2021, 1, True),
                 ("B", 2019, 1, True), ("B", 2020, 1, False), ("B", 2021, 1, True),
                 ("T", 2019, 1, True), ("T", 2020, 1, True), ("T", 2021, 1, True)])
    kept, dropped = ns["complete_controls"](a, ["A", "B"], "T")
    assert kept == ["A"] and dropped == {"B": [2020]}


def test_check_row_rules():
    ns = nbfunc("check_row")
    r = ns["check_row"]("x", 3955.0, 2500, 2800, "at_least", "src")
    assert r["passed"] and r["rule"] == "at_least"
    assert r["status"] == "consistent (one-sided): 1,155 above the reference range"
    assert not ns["check_row"]("y", 30.0, 20, 26, "range", "src")["passed"]
    assert ns["check_row"]("z", 22.7, 20, 26, "range", "src")["passed"]


def test_growth_paces():
    ns = nbfunc("growth_paces")
    eg = pd.DataFrame({"year": [2019, 2020, 2021], "excess_mw": [0.0, 100.0, 400.0]})
    avg, latest = ns["growth_paces"](eg)
    assert avg == pytest.approx(200.0) and latest == pytest.approx(300.0)


def test_zone_annual_year_not_full_until_its_last_day():
    ns = nbfunc("zone_annual")
    ts = pd.date_range("2025-01-01 05:00", "2026-12-20 23:00", freq="h", tz="UTC")
    zh = pd.DataFrame({"zone": "DOM", "ts_utc": ts, "mw": 100.0, "imputed": False})
    days = pd.date_range("2025-01-01", "2026-12-20", freq="D")
    pn = pd.DataFrame({"zone": "DOM", "date": days, "tmean": 15.0, "norm_mw": 98.0, "year": days.year})
    a = ns["zone_annual"](pn, zh).set_index("year")
    assert a.loc[2026, "coverage"] > 0.95
    assert bool(a.loc[2025, "full_year"]) and not bool(a.loc[2026, "full_year"])


def test_placebo_reports_share_of_own_load():
    ns = nbfunc("placebo")
    rows = [("A", 2019, 100.0, True), ("A", 2020, 110.0, True),
            ("B", 2019, 1000.0, True), ("B", 2020, 1000.0, True)]
    p = ns["placebo"](_annual(rows), ["A", "B"]).set_index(["zone", "year"])
    assert p.loc[("A", 2020), "excess_mw"] == pytest.approx(10.0)
    assert p.loc[("A", 2020), "excess_pct"] == pytest.approx(10.0)  # 10 MW of a 100 MW zone


def test_radar_skips_zone_missing_the_final_year(capsys):
    ns = nbfunc("radar")
    rows = [("T", 2019, 1000, True), ("T", 2020, 1100, True), ("T", 2021, 1200, True),
            ("OLD", 2019, 500, True), ("OLD", 2020, 520, True), ("OLD", 2021, 540, False),
            ("C1", 2019, 100, True), ("C1", 2020, 101, True), ("C1", 2021, 102, True),
            ("C2", 2019, 200, True), ("C2", 2020, 202, True), ("C2", 2021, 204, True)]
    r = ns["radar"](_annual(rows), ["T", "OLD", "C1", "C2"], ["C1", "C2"], last_year=2021)
    assert "OLD" not in set(r["zone"])
    assert "OLD" in capsys.readouterr().out
