"""Part B: day-ahead hourly load forecast with a calibrated low/middle/high range."""

import math
import time
import warnings
from pathlib import Path

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import QUANTILES, TZ

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")


FEATS_RATIO = ["hour", "dow", "month", "holiday", "temp_fc", "level_temp", "lag48_ratio", "lag168_ratio"]

FEATS_LEVEL = ["hour", "dow", "month", "holiday", "temp_fc", "lag48", "lag168"]

CAL_MONTHS = 3  # earlier test months used to calibrate the low/high range


def make_features(load, temp_fc):
    """Day-ahead features per target hour; only data from day D-2 or earlier plus forecast weather."""
    s = load.sort_index()
    idx = s.index
    loc = idx.tz_convert(TZ)
    date = loc.tz_localize(None).normalize()
    daily = s.groupby(date).mean().asfreq("D")
    level_by_day = daily.rolling(7, min_periods=5).mean().shift(2)  # days D-8 .. D-2
    f = pd.DataFrame(index=idx)
    f["hour"] = np.asarray(loc.hour)
    f["dow"] = np.asarray(loc.dayofweek)
    f["month"] = np.asarray(loc.month)
    years = range(int(loc.year.min()), int(loc.year.max()) + 1)
    f["holiday"] = np.asarray(date.isin(pd.to_datetime(list(holidays.US(years=years))))).astype(int)
    f["temp_fc"] = temp_fc.reindex(idx).to_numpy()
    f["level"] = level_by_day.reindex(date).to_numpy()
    tday = temp_fc.reindex(idx).groupby(date).mean().asfreq("D")
    f["level_temp"] = tday.rolling(7, min_periods=5).mean().shift(2).reindex(date).to_numpy()  # weather behind the level
    f["lag48"] = s.shift(48, freq="h").reindex(idx).to_numpy()
    f["lag168"] = s.shift(168, freq="h").reindex(idx).to_numpy()
    f["lag48_ratio"] = f["lag48"] / f["level"]
    f["lag168_ratio"] = f["lag168"] / f["level"]
    f["y"] = s.to_numpy()
    f["y_ratio"] = f["y"] / f["level"]
    return f.dropna(subset=["level", "level_temp", "lag48", "lag168", "temp_fc", "y"])


def pinball(y, q, alpha):
    """Mean quantile (pinball) loss."""
    d = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def _fit(X, y, alpha, n_trees):
    """LightGBM quantile model."""
    m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=n_trees, learning_rate=0.05,
                          num_leaves=31, min_child_samples=50, verbose=-1)
    return m.fit(X, y)


def _full_months(index):
    """Local calendar months in which every day has at least 20 hours."""
    loc = index.tz_convert(TZ).tz_localize(None)
    hours = pd.Series(1, index=loc).groupby(loc.normalize()).size()
    good = hours[hours >= 20]
    per_month = pd.Series(good.index).groupby(good.index.to_period("M")).size()
    return [m for m, n in per_month.items() if n == m.days_in_month]


def cqr_margin(p10, p90, actual, level, alpha=0.2):
    """Conformal margin (share of level) that would have put 1 - alpha of past hours inside the range."""
    scores = np.sort(np.maximum(np.asarray(p10) - actual, np.asarray(actual) - p90) / np.asarray(level))
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return float(scores[min(k, len(scores)) - 1])


def backtest(feats, months=12, model="ratio", n_trees=400, calibrate=True):
    """Rolling-origin test: each of the last full months is forecast by a model trained on earlier data."""
    period = feats.index.tz_convert(TZ).tz_localize(None).to_period("M")
    extra = CAL_MONTHS if (calibrate and model == "ratio") else 0
    out = []
    for m in _full_months(feats.index)[-(months + extra):]:
        train, test = feats[period < m], feats[period == m]
        p10 = p90 = np.full(len(test), np.nan)
        if model == "naive":
            p50 = test["lag168"].to_numpy()
        elif model == "level":
            p50 = _fit(train[FEATS_LEVEL], train["y"], 0.5, n_trees).predict(test[FEATS_LEVEL])
        else:
            q = np.column_stack([_fit(train[FEATS_RATIO], train["y_ratio"], a, n_trees).predict(test[FEATS_RATIO])
                                 for a in QUANTILES])
            q = np.sort(q, axis=1) * test["level"].to_numpy()[:, None]  # no crossing
            p10, p50, p90 = q[:, 0], q[:, 1], q[:, 2]
        out.append(pd.DataFrame({"ts_utc": test.index, "actual": test["y"].to_numpy(),
                                 "p10": p10, "p50": p50, "p90": p90, "level": test["level"].to_numpy()}))
    if extra:  # widen/narrow each month's range using the misses of the months before it
        cal = []
        for i in range(extra, len(out)):
            past = pd.concat(out[i - extra:i])
            margin = cqr_margin(past["p10"], past["p90"], past["actual"], past["level"])
            f = out[i].copy()
            f["p10"] = np.minimum(f["p10"] - margin * f["level"], f["p50"])
            f["p90"] = np.maximum(f["p90"] + margin * f["level"], f["p50"])
            cal.append(f)
        out = cal
    return pd.concat(out, ignore_index=True)[["ts_utc", "actual", "p10", "p50", "p90"]]


def forecast_metrics(results):
    """Error table per (target, model): MAPE %, MAE, pinball losses and 80% range coverage."""
    rows = []
    for (target, model), r in results.items():
        a, p50 = r["actual"].to_numpy(), r["p50"].to_numpy()
        has_q = r["p10"].notna().all()
        rows.append({
            "target": target, "model": model,
            "mape": 100 * float(np.mean(np.abs(a - p50) / a)),
            "mae": float(np.mean(np.abs(a - p50))),
            "pinball10": pinball(a, r["p10"], 0.1) if has_q else np.nan,
            "pinball90": pinball(a, r["p90"], 0.9) if has_q else np.nan,
            "coverage80": float(np.mean((a >= r["p10"]) & (a <= r["p90"]))) if has_q else np.nan,
            "n_hours": len(r),
        })
    return pd.DataFrame(rows)


def forecast_monthly(results):
    """MAPE and bias (% over/under) per month for each (target, model)."""
    rows = []
    for (target, model), r in results.items():
        month = r["ts_utc"].dt.tz_convert(TZ).dt.strftime("%Y-%m")
        err = (r["p50"] - r["actual"]) / r["actual"]
        g = pd.DataFrame({"month": month, "ape": err.abs(), "err": err}).groupby("month")
        rows.append(pd.DataFrame({"target": target, "model": model, "month": g.size().index,
                                  "mape": 100 * g["ape"].mean().to_numpy(), "bias_pct": 100 * g["err"].mean().to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def official_lean(pjm_hourly):
    """PJM's own day-ahead forecast vs actual demand: average % difference per year (negative = too low)."""
    o = pjm_hourly.dropna(subset=["official_fc", "mw"])
    lean = 100 * (o["official_fc"] / o["mw"] - 1)
    year = o["ts_utc"].dt.tz_convert(TZ).dt.year.to_numpy()
    return lean.groupby(year).mean().rename_axis("year").reset_index(name="lean_pct")


def remove_lean(official, actual, test_index, window_days=365):
    """Official forecast with its average lean over the year before the test taken out; returns (forecast, lean)."""
    start = test_index.min()
    ratio = official / actual - 1
    prior = ratio[(ratio.index < start) & (ratio.index >= start - pd.Timedelta(days=window_days))]
    lean = float(prior.mean())
    return official.reindex(test_index) / (1 + lean), lean


def _newey_west_var(d, lag):
    """Long-run variance of a series (Newey-West, Bartlett weights)."""
    d = np.asarray(d, dtype=float) - np.mean(d)
    n = len(d)
    v = float(np.dot(d, d) / n)
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * float(np.dot(d[k:], d[:-k]) / n)
    return v


def dm_test(loss_a, loss_b, lag=7):
    """Diebold-Mariano test on daily losses; stat < 0 means forecast a has the smaller error."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    var = _newey_west_var(d, lag)
    if var <= 0:
        return {"stat": 0.0, "p_value": 1.0, "mean_diff": float(d.mean()), "n_days": len(d)}
    stat = float(d.mean() / math.sqrt(var / len(d)))
    return {"stat": stat, "p_value": math.erfc(abs(stat) / math.sqrt(2)), "mean_diff": float(d.mean()),
            "n_days": len(d)}


def _daily_ape(r):
    """Mean absolute % error of the median forecast per local day."""
    ape = 100 * (r["p50"] - r["actual"]).abs() / r["actual"]
    day = r["ts_utc"].dt.tz_convert(TZ).dt.strftime("%Y-%m-%d")
    return ape.groupby(day.to_numpy()).mean()


def compare(results, pairs):
    """Diebold-Mariano test for each (target, ours, other) pair, on the days both forecasts cover."""
    rows = []
    for target, a, b in pairs:
        if (target, a) not in results or (target, b) not in results:
            continue
        la, lb = _daily_ape(results[(target, a)]), _daily_ape(results[(target, b)])
        days = la.index.intersection(lb.index)
        t = dm_test(la[days], lb[days])
        rows.append({"target": target, "ours": a, "other": b, "mean_diff_pct_pts": t["mean_diff"],
                     "stat": t["stat"], "p_value": t["p_value"], "n_days": t["n_days"]})
    return pd.DataFrame(rows)


def run(A, pjm_hourly, wx_fc, wx_fc_source, out_dir, months=12, n_trees=400):
    """Run Part B for Dominion and PJM: backtest, error tables, sample week; return the results."""
    from .config import BASE_YEAR, FC_START, TREATED
    out_dir = Path(out_dir)
    annual, dom_series = A["annual"], A["dom_series"]
    fc_temp = wx_fc.pivot_table(index="ts_utc", columns="zone", values="temp_fc")
    size = annual[annual["year"] == BASE_YEAR].set_index("zone")["raw_mean_mw"]
    w = size.reindex(fc_temp.columns).fillna(0)
    temp_pjm = (fc_temp * w).sum(axis=1) / fc_temp.notna().mul(w).sum(axis=1)
    pjm_series = pjm_hourly.set_index("ts_utc")["mw"]
    start = pd.Timestamp(FC_START, tz="UTC")
    targets = {"DOM": (dom_series[dom_series.index >= start], fc_temp[TREATED]),
               "PJM": (pjm_series[pjm_series.index >= start], temp_pjm)}

    t0 = time.time()
    results = {}
    for name, (load, temp) in targets.items():
        feats = make_features(load, temp)
        for model in ("ratio", "level", "naive"):
            results[(name, model)] = backtest(feats, months=months, model=model, n_trees=n_trees)
        print(f"{name}: {len(feats):,} training hours, done in {time.time() - t0:.0f}s")
    official = pjm_hourly.set_index("ts_utc")["official_fc"]
    r = results[("PJM", "ratio")]
    results[("PJM", "official")] = pd.DataFrame({"ts_utc": r["ts_utc"], "actual": r["actual"],
                                                 "p10": np.nan, "p50": official.reindex(r["ts_utc"]).to_numpy(),
                                                 "p90": np.nan}).dropna(subset=["p50"])
    lean = official_lean(pjm_hourly)
    fixed, lean_prior = remove_lean(official, pjm_series, pd.DatetimeIndex(r["ts_utc"]))
    results[("PJM", "official_lean_removed")] = pd.DataFrame({
        "ts_utc": r["ts_utc"], "actual": r["actual"], "p10": np.nan, "p50": fixed.to_numpy(), "p90": np.nan,
    }).dropna(subset=["p50"])
    print("PJM's own forecast vs actual demand, average % difference by year (negative = too low):")
    print(lean.round(2).to_string(index=False))
    print(f"Lean in the year before the test: {100 * lean_prior:.2f}% (removed for the fair comparison)\n")

    fmetrics = forecast_metrics(results)
    fmonthly = forecast_monthly(results)
    print(fmetrics.round(3).to_string(index=False))
    dm = compare(results, [("DOM", "ratio", "level"), ("PJM", "ratio", "level"),
                           ("PJM", "ratio", "official"), ("PJM", "ratio", "official_lean_removed")])
    print("\nDiebold-Mariano tests on daily errors (negative stat = ours better; p < 0.05 = unlikely to be luck):")
    print(dm.round(4).to_string(index=False))

    sample = []
    for name in targets:
        r = results[(name, "ratio")]
        r = r[r["ts_utc"] >= r["ts_utc"].max() - pd.Timedelta("14D")].assign(target=name)
        r["official"] = official.reindex(r["ts_utc"]).to_numpy() if name == "PJM" else np.nan
        sample.append(r)
    fsample = pd.concat(sample, ignore_index=True)

    fmetrics.to_csv(out_dir / "forecast_metrics.csv", index=False)
    fmonthly.to_csv(out_dir / "forecast_monthly.csv", index=False)
    fsample.to_csv(out_dir / "forecast_sample.csv", index=False)
    lean.to_csv(out_dir / "pjm_forecast_lean.csv", index=False)
    dm.to_csv(out_dir / "forecast_dm.csv", index=False)
    return {"results": results, "fmetrics": fmetrics, "fmonthly": fmonthly, "fsample": fsample,
            "wx_fc_source": wx_fc_source, "months": months, "pjm_series": pjm_series,
            "lean": lean, "lean_prior": lean_prior, "dm": dm}
