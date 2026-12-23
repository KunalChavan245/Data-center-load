import numpy as np
import pandas as pd
import pytest

from conftest import nbfunc

IDX = pd.date_range("2024-07-01", periods=4, freq="h", tz="UTC")
LOAD = pd.Series([90.0, 100.0, 95.0, 80.0], index=IDX)
THR = pd.Series(100.0, index=IDX)


def test_curtailment_values():
    ns = nbfunc("curtailment")
    assert ns["curtailment"](LOAD, THR, 10).tolist() == [0, 10, 5, 0]


def test_curtail_rate():
    ns = nbfunc("curtail_rate")
    assert ns["curtail_rate"](LOAD, THR, 10) == pytest.approx(15 / 40)


def test_headroom_bisection():
    ns = nbfunc("headroom")
    # L = 5 curtails only the 100 MW hour: 5 / (5 * 4) = 0.25; any more also hits the 95 MW hour
    assert ns["headroom"](LOAD, THR, 0.25) == pytest.approx(5, abs=1)


def test_zero_rate_gives_zero_headroom_at_the_peak():
    ns = nbfunc("headroom")
    assert ns["headroom"](LOAD, THR, 0.0) == pytest.approx(0, abs=1)
    assert ns["headroom"](LOAD - 10, THR, 0.0) == pytest.approx(10, abs=1)  # 10 MW of firm room


def test_headroom_grows_with_rate():
    ns = nbfunc("headroom")
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=2000, freq="h", tz="UTC")
    load = pd.Series(1000 + 200 * np.sin(np.arange(2000) / 24 * 2 * np.pi) + rng.normal(0, 30, 2000), index=idx)
    thr = pd.Series(load.max(), index=idx)
    h = [ns["headroom"](load, thr, r) for r in (0.0025, 0.005, 0.01, 0.05)]
    assert all(a < b for a, b in zip(h, h[1:]))


def test_event_stats_runs():
    ns = nbfunc("event_stats")
    curt = pd.Series([0, 3, 4, 0, 2], index=pd.date_range("2024-07-01", periods=5, freq="h", tz="UTC"), dtype=float)
    s = ns["event_stats"](curt, 4, n_years=1)
    assert s["max_event_h"] == 2 and s["mean_event_h"] == 1.5 and s["events_per_year"] == 2
    assert s["battery_mwh"] == 7 and s["battery_mw"] == 4 and s["hours_per_year"] == 3
    assert s["share_half_kept"] == pytest.approx(1 / 3)  # only the 2 MW hour keeps half of L=4 online


def test_event_stats_gap_splits_events():
    ns = nbfunc("event_stats")
    idx = pd.to_datetime(["2024-07-01 00:00", "2024-07-01 01:00", "2024-07-01 05:00"], utc=True)
    s = ns["event_stats"](pd.Series([1.0, 1.0, 1.0], index=idx), 2, n_years=1)
    assert s["events_per_year"] == 2 and s["max_event_h"] == 2


def test_thresholds_seasonal_annual_reserve():
    ns = nbfunc("thresholds")
    idx = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    load = pd.Series(50.0, index=idx)
    load[pd.Timestamp("2023-07-15 18:00", tz="UTC")] = 120.0  # summer peak
    load[pd.Timestamp("2024-01-20 12:00", tz="UTC")] = 90.0  # winter peak
    t = ns["thresholds"](load, [2023, 2024], "seasonal")
    assert t[pd.Timestamp("2024-06-01", tz="UTC")] == 120.0
    assert t[pd.Timestamp("2024-12-01", tz="UTC")] == 90.0
    a = ns["thresholds"](load, [2023, 2024], "annual", reserve=0.1)
    assert a.nunique() == 1 and a.iloc[0] == pytest.approx(132.0)
    only24 = ns["thresholds"](load, [2024], "seasonal")
    assert only24[pd.Timestamp("2024-06-01", tz="UTC")] == 50.0  # 2023 peak not in the reference years


def test_relevel_brings_every_year_to_target_level():
    ns = nbfunc("relevel")
    idx = pd.date_range("2024-01-01 05:00", "2026-01-01 04:00", freq="h", tz="UTC")  # local 2024 and 2025
    year = np.asarray(idx.tz_convert("America/New_York").year)
    s = pd.Series(np.where(year == 2024, 100.0, 150.0) + np.arange(len(idx)) % 3, index=idx)
    out = ns["relevel"](s, {2024: 100.0, 2025: 150.0}, 2025)
    assert np.allclose(out[year == 2024].to_numpy(), s[year == 2024].to_numpy() + 50)
    assert np.allclose(out[year == 2025].to_numpy(), s[year == 2025].to_numpy())


def test_system_levels_skip_zones_missing_a_year():
    ns = nbfunc("system_levels")
    a = pd.DataFrame({
        "zone": ["A", "A", "A", "B", "B", "B"],
        "year": [2019, 2020, 2021] * 2,
        "norm_mw": [100.0, 110.0, 120.0, 50.0, 55.0, 60.0],
        "full_year": [True, True, True, True, True, False],  # B's last year is weak
    })
    lv = ns["system_levels"](a, ["A", "B"], [2019, 2020, 2021])
    assert lv == {2019: 100.0, 2020: 110.0, 2021: 120.0}  # B dropped, every year kept


def test_pooled_headroom_duke_style():
    ns = nbfunc("pooled_headroom")
    idx = pd.date_range("2022-01-01", "2023-12-31 23:00", freq="h", tz="UTC")
    load = pd.Series(50.0, index=idx)
    load[pd.Timestamp("2022-07-01 18:00", tz="UTC")] = 100.0
    load[pd.Timestamp("2023-01-10 18:00", tz="UTC")] = 80.0
    # pooled over both years, the limit is each season's max; 0% curtailment leaves the gap to the season max
    h = ns["pooled_headroom"](load, [2022, 2023], 0.0)
    assert h == pytest.approx(0.0, abs=1)
    assert ns["pooled_headroom"](load, [2022, 2023], 0.05) > 0
