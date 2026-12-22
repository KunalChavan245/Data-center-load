# Data Center Alley: how much load, how well can we forecast it, and how much more fits?

Northern Virginia (Dominion's zone in the PJM grid) is the world's largest data-center market.
This project uses free public data to answer three questions:

| Part | Question | Method |
|---|---|---|
| **A. Measure** | How much extra load has Dominion's zone added beyond weather and the normal economy? | Weather-normalized load per zone; Dominion's growth minus the pooled growth of low-data-center zones; placebo on every control zone; ranking of all 20 PJM zones |
| **B. Forecast** | Can we forecast tomorrow's hourly load, with a low/middle/high range, using only what is known the morning before? | LightGBM quantile models on load relative to its recent level (so growth doesn't break them), archived GFS weather forecasts, rolling monthly backtest vs PJM's own forecast |
| **C. Headroom** | How much new constant load fits if it accepts being curtailed in a few hours a year? | Curtailment-enabled headroom (Duke University, *Rethinking Load Growth*, 2025), with today's load replayed through every past weather year |

## Results (real data, run on December 21, 2026)

| | Result |
|---|---|
| **A. Extra load in Dominion's zone, 2019→2025** | **3.96 GW** beyond the control zones' trend, 35% of its 2019 load; about 635 MW a year on average and 1,052 MW in 2025 alone |
| How sure | Range from resampling the control zones 3.73–4.09 GW; dropping any one control 3.92–4.04 GW; overnight-only (no rooftop-solar effect) 3.81 GW |
| Placebo | Each control zone tested the same way shows −3.7% to +12.8% of its own load as "extra"; Dominion shows 35.2% |
| Data check | Dominion's peak growth matches EIA: summer +22.7% (EIA: +23%), winter +45.5% (EIA: +45%) |
| **B. Day-ahead forecast error** (12-month backtest) | Dominion **3.8%** vs 6.3% for the same model on raw MW (Diebold–Mariano p < 0.001) |
| | PJM **3.0%** vs 3.5% for PJM's own forecast (p < 0.001); 3.3% after removing that forecast's steady −1.5% lean (p = 0.05, borderline) |
| | The calibrated 10–90% range caught 80% (Dominion) and 79% (PJM) of hours |
| **C. Headroom at 0.5% curtailment** (2025 load) | Dominion **2.0 GW** (1.9–3.1 GW across weather years): about 112 curtailed hours a year, cuts averaging 4.9 h, longest 11 h |
| | PJM **15.6 GW** |
| Outside check for C | Duke's method on 2019–2024: PJM **18.9 GW** vs Duke's 18 GW for 2016–2024 |

Read with the limitations at the end: the extra load includes any large new load in the zone, the
comparison with PJM's forecast is indicative (its timing isn't published), and headroom ignores
transmission limits inside the zone.

![Dominion extra load](docs/figures/02_excess_mw.png)
*Dominion's load beyond the control zones' trend. The overnight-only line (orange) nearly matches, as
flat, always-on load would; the square is Dominion's own reported data-center growth, which covers
only its own customers.*

![Zone ranking](docs/figures/03_zone_ranking.png)
*Extra load in 2025 by PJM zone, as a share of 2019 load. RECO (starred) has data gaps.*

![Placebo](docs/figures/04_placebo.png)
*Placebo: each control zone treated as if it were Dominion.*

![Forecast bias](docs/figures/06_forecast_bias.png)
*The same model trained on raw MW under-forecasts Dominion by 4–8% every month because load keeps
growing; forecasting relative to the recent level removes the bias.*

![Forecast range](docs/figures/07_forecast_range.png)
*Dominion's day-ahead forecast and its calibrated 10–90% range over the last two weeks of the test.*

![Headroom](docs/figures/08_headroom_curve.png)
*How much new flat load fits for each curtailment rate. Gray bars: today's load replayed through each
past year's weather.*

![Tightest hours](docs/figures/10_tightest_hours.png)
*Why a little flexibility buys a lot: with 2.0 GW added, Dominion goes over its highest load served
in only about 112 hours of 2025.*

Every run writes these numbers to `outputs/summary.json` and a draft write-up to
`outputs/memo_draft.md`. Simulated (smoke-test) outputs are labeled as such everywhere.

---

## Data (all free, no API keys)

| Data | Source | Used for |
|---|---|---|
| Hourly demand by PJM zone, 2018-07 → | EIA-930 via PUDL: [`out_eia930__hourly_subregion_demand`](https://data.catalyst.coop/preview/pudl/out_eia930__hourly_subregion_demand) | A, C |
| PJM-wide hourly demand and PJM's day-ahead forecast | EIA-930 via PUDL: [`out_eia930__hourly_operations`](https://data.catalyst.coop/preview/pudl/out_eia930__hourly_operations) | B, C |
| Fallback if PUDL is down | [EIA-930 six-month CSV files](https://www.eia.gov/electricity/gridmonitor/about) | A–C |
| Daily mean temperature per zone | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5) | A |
| Day-ahead temperature forecasts (GFS, from March 2021) | [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) | B |

**Outside checks** the notebook compares against:
- Dominion: ~1.4 GW of connected data-center demand in 2019 ([PJM Load Analysis Subcommittee, Dec 2021](https://www.pjm.com/-/media/committees-groups/subcommittees/las/2021/20211206/20211206-item-03-dominion-energy-5-yr-data-center-plan.ashx)); 4.2 GW forecast 2025 billing demand at ~90% load factor ([Dominion, Sep 2025](https://www.in.gov/iurc/files/1.-Data-Center-Forecasting.pdf)); 4.8 GW billing peak by Aug 2026 ([PJM LAS, Sep 2026](https://www.pjm.com/-/media/DotCom/committees-groups/subcommittees/las/2026/20260929/20260929-item-5ai---dominion_energy.pdf)).
- EIA: Dominion-zone summer peak 2025 was 23% above 2019; winter peak 2025–26 was 45% above 2019–20 ([EIA Today in Energy, May 2026](https://www.eia.gov/todayinenergy/detail.php?id=67664)).

## Method in brief

**A. Measure.** For each zone, daily load is fit on a piecewise-linear temperature curve (allowed to
change each year), weekday, holidays and a separate level for every month. Each day is then
predicted again with *normal* temperatures (that calendar day's average over all years). Extra MW =
Dominion's 2019 load × (Dominion's growth − pooled control growth). Control zones missing any full
year are dropped and reported. The 95% range comes from resampling the control zones; the placebo
runs the same test on each control zone against the others; an overnight-only version (1–5 am on
mild days) rules out rooftop solar in the controls as the cause. The placebo is reported as a
share of each zone's own load, since the control zones are much smaller than Dominion. The result
counts all extra load in the zone, not only data centers, so we expect it to be above Dominion's own
reported data-center growth (a one-sided check). The EIA peak checks use the same EIA-930 data, so
they confirm the data handling rather than the extra-load method. The zone data starts July 2018, when data centers were already growing, so this is a
comparison of trends, not a before/after.

**B. Forecast.** Forecast for day D is made at 10:00 on day D−1, so every input comes from day D−2
or earlier plus weather forecasts published by 10:00 on D−1. A GFS run is published about 4–5 hours
after it starts, so the 24-hour-old forecast is used only for target hours up to 05:00 and the
48-hour-old one for later hours (a unit test checks the rule). Tree
models can't predict above their training range, so the target is load ÷ the mean of the last 7
full days; the model also sees that week's average temperature. Three quantile models give the
10th/50th/90th percentiles, and each month's range is calibrated on the misses of the previous
3 months (conformalized quantile regression) so it holds about 80% of hours. Each test month is
forecast by a model trained only on earlier months. PJM's own day-ahead forecast runs consistently
low against the demand EIA reports, so the fair comparison also removes that lean (measured in the
year before the test), and a Diebold–Mariano test on daily errors says whether each difference is
more than luck.

**C. Headroom.** A new load of L MW runs all year; in any hour where today's load + L exceeds the
highest load the system has served that season (summer Apr–Oct, winter Nov–Mar), it is cut back
by the excess. Headroom at rate r = the largest L whose curtailed energy is at most r of its total.
Also reported: curtailed hours, event lengths, share of curtailed hours keeping at least half the
load on, and the battery that would cover the largest single cut. The headline uses the latest full
year; Duke's own version (all years pooled) is run too, as an outside check against Duke's PJM figure.

## Project layout

```
main.py                    # runs everything: python main.py [--smoke] [--root DIR]
dcload/
  config.py                # zones, dates, curtailment rates, data sources
  synthetic.py             # simulated grid with planted effects (smoke test)
  data.py                  # download and clean EIA-930 demand (PUDL, EIA CSV fallback)
  weather.py               # Open-Meteo actual temperatures and issue-safe forecasts
  measure.py               # Part A: weather-normalized load, extra load, placebo, ranking
  forecast.py              # Part B: day-ahead quantile forecast, calibration, PJM comparison
  headroom.py              # Part C: curtailment-enabled headroom, events, battery size
  figures.py               # the 10 PNG figures
  report.py                # summary.json and the draft memo
Data_Center_Load.ipynb     # the same steps one at a time, for Colab / Jupyter
app.py                     # Streamlit dashboard (reads outputs/)
tests/                     # unit tests + end-to-end runs of main.py and the notebook
docs/figures/               # charts from the real-data run, used in this README
```

Everything is written to `<root>/outputs/`: CSV tables, `summary.json`, `memo_draft.md` and
`figures/*.png`. Root is `/content/drive/MyDrive/dc_load` on Colab, `./dc_load` locally.

---

## Run it on Google Colab (recommended)

1. Open [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** →
   `Data_Center_Load.ipynb`.
2. Get the code into the session: the first cell clones this repo; if it is private, upload the
   project zip in the Files panel first and the cell unpacks it. Build the zip from a clone with
   `git archive --prefix=data_center_load/ -o data_center_load.zip HEAD`.
3. **Runtime → Run all.** Allow Google Drive access when asked (downloads and results are cached
   in `MyDrive/dc_load`, so a rerun resumes instead of starting over).
4. Expect roughly 15–30 minutes the first time: PUDL downloads, ~300 weather requests, then the
   models. Reruns are much faster.
5. Results: `MyDrive/dc_load/outputs/` (start with `memo_draft.md` and `figures/`).

To try it without downloads first, set `SMOKE_TEST = True` in the Config cell (simulated data,
about a minute).

## Run it locally

```bash
git clone <this repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-notebook.txt
python main.py                 # real data: downloads into ./dc_load, results in ./dc_load/outputs
python main.py --smoke         # simulated data, no network, about a minute
jupyter lab Data_Center_Load.ipynb   # or step through it in the notebook
```

## Dashboard

```bash
pip install -r requirements.txt
DC_OUTPUTS=dc_load/outputs streamlit run app.py         # PowerShell: $env:DC_OUTPUTS="dc_load\outputs"; streamlit run app.py
```

If you ran the notebook on Colab, download `MyDrive/dc_load/outputs` and point `DC_OUTPUTS` at it,
or put it next to `app.py` as `outputs/`.

**Dashboard inside Colab:** upload `app.py` to `/content` (Files panel), then run this cell and
open the printed link:

```python
!pip -q install streamlit plotly
import os, re, subprocess
os.environ["DC_OUTPUTS"] = "/content/drive/MyDrive/dc_load/outputs"
subprocess.Popen(["streamlit", "run", "/content/app.py", "--server.port", "8501", "--server.headless", "true"])
!wget -q -O cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x cloudflared
tunnel = subprocess.Popen(["./cloudflared", "tunnel", "--url", "http://localhost:8501"], stderr=subprocess.PIPE, text=True)
for line in tunnel.stderr:
    if (m := re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)):
        print("Dashboard:", m.group(0)); break
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # unit tests + main.py and the notebook on simulated data (about 2 minutes)
```

The smoke test plants known effects (Dominion +3,000 MW of flat load by end-2025, AEP +800 MW,
ComEd +500 MW, random trends in every other zone, a missing year in RECO) and checks the notebook
recovers them, drops and flags the zone with the gap, keeps the placebo small, that the
growth-aware forecast beats the raw-MW model with a range holding 70–90% of hours, and that
headroom rises with the curtailment rate.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Open-Meteo limit hit ...` | The free API limits requests per minute, hour and day. Rerun the cell when the message says (in about an hour, or tomorrow for the daily limit); finished years are cached. |
| `All downloads failed` for PUDL | The notebook falls back to EIA's CSV files automatically; if those fail too, check the URLs it prints. |
| `Skipping zones with no weather points: [...]` | EIA used a zone code the notebook doesn't know. Add it to `ZONE_ALIASES` (if it's another spelling) or `ZONE_POINTS`. |
| `Previous Runs API has no data` | It switches to the Historical Forecast API (close to actual weather) and the memo marks Part B as not issue-safe. Brief network errors stop the cell instead; rerun it. |
| Dashboard: "No results found" | Point `DC_OUTPUTS` at the folder that contains `summary.json`. |

## Limitations

- Trend comparison, not a before/after; the "extra load" is any large new load in the zone, not only data centers.
- Headroom is system-level: it ignores transmission limits inside the zone and assumes the highest load already served can be served again.
- EIA-930 zone data is reported by PJM and filled by PUDL where missing; the notebook reports the share filled per zone and year. The EIA CSV fallback is not screened for bad hours.
- Dominion is a zone inside PJM, not a balancing authority: its highest load served depends on imports, so its "limit" is not a physical capacity.
- EIA does not say when PJM makes its day-ahead forecast, so the comparison with it is indicative.

## Author

Kunal Chavan
