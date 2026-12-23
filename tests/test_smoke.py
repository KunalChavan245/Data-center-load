"""End-to-end: main.py and the notebook on simulated data with planted effects."""
import json
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient

from conftest import nbfunc

ROOT = Path(__file__).resolve().parents[1]


def test_main_recovers_planted_effects(smoke_outputs):
    out = smoke_outputs
    s = json.loads((out / "summary.json").read_text())
    truth = nbfunc("make_synthetic")["make_synthetic"](seed=0)["truth"]["dom_excess_by_year"][s["last_full_year"]]

    # A: a zone with a missing year is dropped from the controls and flagged, not silently used
    assert s["controls_dropped"] == {"RECO": [2021]} and "RECO" not in s["controls_used"]
    assert pd.read_csv(out / "radar.csv").set_index("zone").loc["RECO", "gaps"]

    # A: planted Dominion load recovered, ranking and placebo behave
    assert abs(s["dom_excess_mw_last"] - truth) / truth < 0.12
    rd = pd.read_csv(out / "radar.csv")
    assert rd["zone"].iloc[0] == "DOM" and set(rd["zone"].iloc[1:3]) == {"AEP", "CE"}
    pl = pd.read_csv(out / "placebo.csv")
    assert pl.loc[pl["year"] == s["last_full_year"], "excess_mw"].abs().max() < 200

    # B: growth-aware model beats the raw-MW model; the 10-90% range is honest
    for t in ("DOM", "PJM"):
        f = s["forecast"][t]
        assert f["ratio"] < f["level"]
        assert 0.70 <= f["coverage80"] <= 0.90

    # B: fair comparison with PJM's forecast and significance tests are reported
    assert "official_lean_removed" in s["forecast"]["PJM"]
    assert {(d["target"], d["other"]) for d in s["forecast_dm"]} == {
        ("DOM", "level"), ("PJM", "level"), ("PJM", "official"), ("PJM", "official_lean_removed")}

    # C: more curtailment allowed -> more headroom
    for system in ("DOM", "PJM"):
        h = [s["headroom"][system][k] for k in ("0.25%", "0.5%", "1%", "5%")]
        assert all(a < b for a, b in zip(h, h[1:]))


def test_notebook_matches_main(smoke_outputs, tmp_path, monkeypatch):
    monkeypatch.setenv("DC_SMOKE_TEST", "1")
    monkeypatch.setenv("DC_ROOT", str(tmp_path))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(ROOT / "Data_Center_Load.ipynb", as_version=4)
    NotebookClient(nb, timeout=1500, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    a = json.loads((smoke_outputs / "summary.json").read_text())
    b = json.loads((tmp_path / "outputs" / "summary.json").read_text())
    assert a == b
