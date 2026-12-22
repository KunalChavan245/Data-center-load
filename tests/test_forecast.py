import numpy as np
import pandas as pd
import pytest

from conftest import nbfunc


def _series(start="2021-03-01", end="2023-12-31", growth=0.04, seed=0):
    """Hourly load with daily/weekly/seasonal shape, temperature effect and steady growth."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end + " 23:00", freq="h", tz="UTC")
    loc = idx.tz_convert("America/New_York")
    h, doy = np.asarray(loc.hour), np.asarray(loc.dayofyear)
    temp = 13 - 12 * np.cos(2 * np.pi * (doy - 20) / 365.25) + 5 * np.sin(2 * np.pi * (h - 9) / 24) + rng.normal(0, 3, len(idx))
    yrs = ((idx - idx[0]) / pd.Timedelta("365.25D")).to_numpy()
    base = 10000 * (1 + growth) ** yrs
    mw = base * (1 + 0.1 * np.sin(2 * np.pi * (h - 8) / 24)) * np.where(np.asarray(loc.dayofweek) >= 5, 0.93, 1)
    mw = mw * (1 + 0.02 * np.clip(temp - 18, 0, None) + 0.01 * np.clip(12 - temp, 0, None)) * (1 + rng.normal(0, 0.01, len(idx)))
    return pd.Series(mw, index=idx), pd.Series(temp + rng.normal(0, 1, len(idx)), index=idx)


FEATURE_COLS = ["hour", "dow", "month", "holiday", "temp_fc", "level", "level_temp", "lag48", "lag168", "lag48_ratio", "lag168_ratio"]


def test_features_have_no_leak():
    ns = nbfunc("make_features")
    load, temp = _series(end="2021-06-30")
    f1 = ns["make_features"](load, temp)
    assert set(FEATURE_COLS + ["y", "y_ratio"]) <= set(f1.columns)
    day = pd.Timestamp("2021-05-20")
    issue = (day - pd.Timedelta("1D") + pd.Timedelta("10h")).tz_localize("America/New_York").tz_convert("UTC")
    load2 = load.copy()
    load2[load2.index >= issue] *= 3  # change everything after the forecast is made
    f2 = ns["make_features"](load2, temp)
    in_day = f1.index.tz_convert("America/New_York").normalize().tz_localize(None) == day
    assert in_day.sum() == 24
    pd.testing.assert_frame_equal(f1.loc[in_day, FEATURE_COLS], f2.loc[in_day, FEATURE_COLS])
    assert not np.allclose(f1.loc[in_day, "y"], f2.loc[in_day, "y"])  # targets did change


def test_pinball_known_values():
    ns = nbfunc("pinball")
    assert ns["pinball"](np.array([10.0]), np.array([8.0]), 0.9) == pytest.approx(1.8)
    assert ns["pinball"](np.array([10.0]), np.array([8.0]), 0.1) == pytest.approx(0.2)
    assert ns["pinball"](np.array([10.0]), np.array([12.0]), 0.9) == pytest.approx(0.2)


def test_backtest_columns_and_quantile_order():
    ns = nbfunc("make_features", "backtest")
    load, temp = _series(end="2022-06-30")
    bt = ns["backtest"](ns["make_features"](load, temp), months=2, model="ratio", n_trees=50)
    assert list(bt.columns) == ["ts_utc", "actual", "p10", "p50", "p90"]
    months = bt["ts_utc"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m").unique().tolist()
    assert months == ["2022-05", "2022-06"]
    assert (bt["p10"] <= bt["p50"]).all() and (bt["p50"] <= bt["p90"]).all()


def test_backtest_skips_partial_last_month():
    ns = nbfunc("make_features", "backtest")
    load, temp = _series(end="2022-06-10")
    bt = ns["backtest"](ns["make_features"](load, temp), months=1, model="naive")
    assert bt["ts_utc"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m").unique().tolist() == ["2022-05"]


def test_ratio_beats_level_under_growth():
    ns = nbfunc("make_features", "backtest", "forecast_metrics")
    load, temp = _series(growth=0.06)
    f = ns["make_features"](load, temp)
    res = {("X", m): ns["backtest"](f, months=4, model=m, n_trees=150) for m in ("ratio", "level")}
    met = ns["forecast_metrics"](res).set_index("model")
    assert met.loc["ratio", "mape"] < met.loc["level", "mape"]


def test_forecast_metrics_values():
    ns = nbfunc("forecast_metrics")
    ts = pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")
    df = pd.DataFrame({"ts_utc": ts, "actual": [100.0, 200.0], "p10": [90.0, 210.0],
                       "p50": [110.0, 180.0], "p90": [120.0, 230.0]})
    m = ns["forecast_metrics"]({("DOM", "ratio"): df}).iloc[0]
    assert list(ns["forecast_metrics"]({("DOM", "ratio"): df}).columns) == [
        "target", "model", "mape", "mae", "pinball10", "pinball90", "coverage80", "n_hours"]
    assert m["mape"] == pytest.approx(10.0)  # (10% + 10%) / 2
    assert m["mae"] == pytest.approx(15.0)
    assert m["coverage80"] == pytest.approx(0.5)  # second hour falls below p10


def test_ratio_competitive_without_growth():
    ns = nbfunc("make_features", "backtest", "forecast_metrics")
    load, temp = _series(growth=0.0, seed=3)
    f = ns["make_features"](load, temp)
    res = {("X", m): ns["backtest"](f, months=4, model=m, n_trees=150) for m in ("ratio", "level")}
    met = ns["forecast_metrics"](res).set_index("model")
    assert met.loc["ratio", "mape"] <= 1.15 * met.loc["level", "mape"]


def test_calibration_narrows_too_wide_ranges_toward_80():
    ns = nbfunc("make_features", "backtest")
    load, temp = _series(end="2023-06-30", seed=5)
    temp = temp + np.random.default_rng(9).normal(0, 4, len(temp))
    f = ns["make_features"](load, temp)
    cov = lambda r: ((r["actual"] >= r["p10"]) & (r["actual"] <= r["p90"])).mean()
    raw = ns["backtest"](f, months=4, model="ratio", n_trees=60, calibrate=False)
    cal = ns["backtest"](f, months=4, model="ratio", n_trees=60, calibrate=True)
    assert abs(cov(cal) - 0.8) < abs(cov(raw) - 0.8)


def test_cqr_margin_quantile():
    ns = nbfunc("cqr_margin")
    level = np.ones(10)
    actual = np.arange(1, 11) / 10 + 1.0  # scores 0.1 .. 1.0 above p90 = 1.0
    m = ns["cqr_margin"](np.zeros(10), np.ones(10), actual, level, alpha=0.2)
    assert m == pytest.approx(0.9)  # ceil((10 + 1) * 0.8) = 9th smallest score


def test_backtest_calibration_widens_too_narrow_ranges():
    ns = nbfunc("make_features", "backtest", "forecast_metrics")
    load, temp = _series(end="2023-06-30", seed=5)
    rng = np.random.default_rng(9)
    late = load.index >= pd.Timestamp("2022-12-01", tz="UTC")
    load[late] *= 1 + rng.normal(0, 0.04, late.sum())  # recent misses bigger than in training
    f = ns["make_features"](load, temp)
    raw = ns["backtest"](f, months=4, model="ratio", n_trees=60, calibrate=False)
    cal = ns["backtest"](f, months=4, model="ratio", n_trees=60, calibrate=True)
    assert raw["ts_utc"].tolist() == cal["ts_utc"].tolist()  # same 4 test months
    cov = lambda r: ((r["actual"] >= r["p10"]) & (r["actual"] <= r["p90"])).mean()
    assert cov(raw) < 0.7  # raw range too narrow
    assert abs(cov(cal) - 0.8) < abs(cov(raw) - 0.8)
    assert (cal["p10"] <= cal["p50"]).all() and (cal["p50"] <= cal["p90"]).all()


def test_official_lean_by_year():
    ns = nbfunc("official_lean")
    ts = pd.date_range("2023-01-01 05:00", "2025-01-01 04:00", freq="h", tz="UTC")  # local 2023-2024
    year = np.asarray(ts.tz_convert("America/New_York").year)
    pjm = pd.DataFrame({"ts_utc": ts, "mw": 100.0, "official_fc": np.where(year == 2023, 99.0, 98.0)})
    lean = ns["official_lean"](pjm)
    assert list(lean.columns) == ["year", "lean_pct"]
    assert lean.set_index("year")["lean_pct"].round(6).to_dict() == {2023: -1.0, 2024: -2.0}


def test_lean_removed_uses_only_the_year_before_the_test():
    ns = nbfunc("remove_lean")
    ts = pd.date_range("2023-01-01", "2025-06-30 23:00", freq="h", tz="UTC")
    actual = pd.Series(100.0, index=ts)
    official = pd.Series(np.where(ts < pd.Timestamp("2025-01-01", tz="UTC"), 98.0, 90.0), index=ts)
    test_index = ts[ts >= pd.Timestamp("2025-01-01", tz="UTC")]
    fixed, lean = ns["remove_lean"](official, actual, test_index)
    assert lean == pytest.approx(-0.02)  # learned from 2024 only; the test period's -10% is not used
    assert fixed.iloc[0] == pytest.approx(90.0 / 0.98)


def test_dm_test_signs_and_equal_losses():
    ns = nbfunc("dm_test")
    rng = np.random.default_rng(0)
    days = pd.date_range("2025-01-01", periods=200, freq="D")
    base = pd.Series(rng.gamma(2.0, 1.0, 200), index=days)
    same = ns["dm_test"](base, base.copy())
    assert same["stat"] == 0 and same["p_value"] == pytest.approx(1.0)
    better = ns["dm_test"](base * 0.8, base)  # first forecast has 20% smaller daily losses
    assert better["stat"] < 0 and better["p_value"] < 0.01 and better["mean_diff"] < 0


def test_dm_newey_west_variance_lag0_is_plain_variance():
    ns = nbfunc("_newey_west_var")
    d = np.array([1.0, -1.0, 2.0, 0.0])
    assert ns["_newey_west_var"](d, lag=0) == pytest.approx(np.var(d))


def test_full_months_requires_every_day_with_most_hours():
    ns = nbfunc("_full_months")
    idx = pd.date_range("2024-03-01 05:00", "2024-05-01 03:00", freq="h", tz="UTC")  # local March and April
    local_day = idx.tz_convert("America/New_York").normalize()
    keep = local_day != pd.Timestamp("2024-03-15", tz="America/New_York")  # March misses a day
    thin = (local_day == pd.Timestamp("2024-04-10", tz="America/New_York")) & (np.asarray(idx.tz_convert("America/New_York").hour) > 0)
    idx2 = idx[keep & ~thin]  # April 10 keeps a single hour
    assert ns["_full_months"](idx2) == []
    assert [str(m) for m in ns["_full_months"](idx)] == ["2024-03", "2024-04"]
