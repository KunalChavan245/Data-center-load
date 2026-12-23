import numpy as np
import pandas as pd
import pytest

from conftest import nbfunc


def test_year_chunks_cover_range_without_overlap():
    ns = nbfunc("year_chunks")
    assert ns["year_chunks"]("2018-07-01", "2020-03-15") == [
        ("2018-07-01", "2018-12-31"), ("2019-01-01", "2019-12-31"), ("2020-01-01", "2020-03-15")]


class FakeResp:
    def __init__(self, status, payload):
        self.status_code, self._p = status, payload
        self.text = str(payload)

    def json(self):
        return self._p


def _daily_payload(params):
    days = pd.date_range(params["start_date"], params["end_date"], freq="D")
    return {"daily": {"time": [d.strftime("%Y-%m-%d") for d in days],
                      "temperature_2m_mean": [10.0] * len(days)}}


def test_fetch_point_uses_cache(tmp_path, monkeypatch):
    ns = nbfunc("fetch_point")
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(params)
        return FakeResp(200, _daily_payload(params))

    monkeypatch.setattr(ns["requests"], "get", fake_get)
    monkeypatch.setattr(ns["time"], "sleep", lambda s: None)
    a = ns["fetch_point"](39.0, -77.5, "2019-01-01", "2020-06-30", "actual", tmp_path)
    assert len(calls) == 2
    assert list(a.columns) == ["date", "tmean"] and len(a) == 365 + 182
    b = ns["fetch_point"](39.0, -77.5, "2019-01-01", "2020-06-30", "actual", tmp_path)
    assert len(calls) == 2  # all chunks served from cache
    pd.testing.assert_frame_equal(a, b)


def test_fetch_point_forecast_never_uses_weather_made_after_issue_time(tmp_path, monkeypatch):
    ns = nbfunc("fetch_point")
    seen = {}

    def fake_get(url, params=None, timeout=None):
        assert "previous-runs" in url
        seen["hourly"] = params["hourly"]
        hrs = pd.date_range(params["start_date"], params["end_date"] + " 23:00", freq="h")
        return FakeResp(200, {"hourly": {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hrs],
                                         "temperature_2m_previous_day1": [1.0] * len(hrs),
                                         "temperature_2m_previous_day2": [2.0] * len(hrs)}})

    monkeypatch.setattr(ns["requests"], "get", fake_get)
    monkeypatch.setattr(ns["time"], "sleep", lambda s: None)
    f = ns["fetch_point"](39.0, -77.5, "2022-01-01", "2022-01-03", "forecast", tmp_path)
    assert seen["hourly"] == "temperature_2m_previous_day1,temperature_2m_previous_day2"
    assert list(f.columns) == ["ts_utc", "temp_fc"] and len(f) == 72
    hour = f["ts_utc"].dt.tz_convert("America/New_York").dt.hour
    # forecast issued 10:00 the day before; a 24h-old run must also be PUBLISHED by then (~4-5 h after its start)
    assert (f.loc[hour <= 5, "temp_fc"] == 1.0).all()
    assert (f.loc[hour >= 6, "temp_fc"] == 2.0).all()


def test_fetch_point_raises_clear_error_on_hourly_limit(tmp_path, monkeypatch):
    ns = nbfunc("fetch_point")
    payload = {"error": True, "reason": "Hourly API request limit exceeded. Please try again in the next hour."}
    monkeypatch.setattr(ns["requests"], "get", lambda *a, **k: FakeResp(429, payload))
    monkeypatch.setattr(ns["time"], "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="rerun this cell in about an hour"):
        ns["fetch_point"](39.0, -77.5, "2019-01-01", "2019-12-31", "actual", tmp_path)


def test_daily_normals_leap_day():
    ns = nbfunc("daily_normals")
    dates = pd.date_range("2019-01-01", "2020-12-31", freq="D")
    t = np.where(dates.month == 2, 0.0, 10.0)
    d = pd.DataFrame({"zone": "DOM", "date": dates, "tmean": t})
    n = ns["daily_normals"](d)
    assert list(n.columns) == ["zone", "date", "tmean_normal"] and len(n) == len(d)
    feb28 = n.loc[n["date"] == "2020-02-28", "tmean_normal"].item()
    feb29 = n.loc[n["date"] == "2020-02-29", "tmean_normal"].item()
    assert feb29 == feb28
    jul = n.loc[n["date"] == "2019-07-15", "tmean_normal"].item()
    assert jul == pytest.approx(10.0)


def test_load_weather_smoke_shapes():
    ns = nbfunc("make_synthetic", "load_weather", "load_forecast_weather", "daily_from_hourly")
    syn = ns["make_synthetic"](seed=0)
    daily = ns["load_weather"](sorted(ns["ZONE_POINTS"]), syn=syn)
    fc, source = ns["load_forecast_weather"](syn=syn)
    assert list(daily.columns) == ["zone", "date", "tmean"]
    assert daily["date"].min() == pd.Timestamp("2018-07-01")
    assert list(fc.columns) == ["zone", "ts_utc", "temp_fc"]
    assert set(fc["zone"]) == set(ns["FORECAST_ZONES"])
    assert fc["ts_utc"].min() >= pd.Timestamp(ns["FC_START"], tz="UTC")
    assert source == "simulated"


def test_forecast_weather_brief_errors_raise_instead_of_switching_source(tmp_path, monkeypatch):
    ns = nbfunc("load_forecast_weather")
    urls = []

    def fake_get(url, params=None, timeout=None):
        urls.append(url)
        return FakeResp(429, {"error": True, "reason": "Minutely API request limit exceeded"})

    monkeypatch.setattr(ns["requests"], "get", fake_get)
    monkeypatch.setattr(ns["time"], "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="rerun"):
        ns["load_forecast_weather"](cache_dir=tmp_path)
    assert not any("historical-forecast" in u for u in urls)


def test_forecast_weather_falls_back_only_when_data_not_available(tmp_path, monkeypatch):
    ns = nbfunc("load_forecast_weather")

    def fake_get(url, params=None, timeout=None):
        if "previous-runs" in url:
            return FakeResp(400, {"error": True, "reason": "Data not available"})
        hrs = pd.date_range(params["start_date"], params["end_date"] + " 23:00", freq="h")
        return FakeResp(200, {"hourly": {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hrs],
                                         "temperature_2m": [3.0] * len(hrs)}})

    monkeypatch.setattr(ns["requests"], "get", fake_get)
    monkeypatch.setattr(ns["time"], "sleep", lambda s: None)
    fc, source = ns["load_forecast_weather"](cache_dir=tmp_path)
    assert source == "historical_forecast" and (fc["temp_fc"] == 3.0).all()
