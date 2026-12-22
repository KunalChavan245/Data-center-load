import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_writes_summary_memo_and_figures(smoke_outputs):
    s = json.loads((smoke_outputs / "summary.json").read_text())
    for key in ["dom_excess_mw_last", "dom_excess_control_range", "last_full_year", "dom_rank", "validation", "controls_used", "dom_excess_overnight_mw", "headroom_years_latest_pace_0.5%",
                "forecast", "headroom", "weather_fc_source", "smoke"]:
        assert key in s, key
    assert s["smoke"] is True and s["dom_rank"] == 1
    assert {"DOM", "PJM"} <= set(s["forecast"]) and {"DOM", "PJM"} <= set(s["headroom"])
    assert len(list((smoke_outputs / "figures").glob("*.png"))) >= 8
    memo = (smoke_outputs / "memo_draft.md").read_text()
    assert "SIMULATED" in memo and "Dominion" in memo
    assert "upper bound" not in memo and "passed" not in memo  # claims the evidence does not support
    assert "choice of control zones only" in memo and "of their own load" in memo
    assert "Duke" in memo  # Part C has an outside check


def test_app_runs_on_smoke_outputs(smoke_outputs, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("DC_OUTPUTS", str(smoke_outputs))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert len(at.metric) >= 4


def test_app_message_without_outputs(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("DC_OUTPUTS", str(tmp_path / "missing"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("No results" in e.value for e in at.error)
