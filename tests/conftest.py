"""Test helpers: look up names across the dcload modules; run main.py once on simulated data."""
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODULES = ["config", "synthetic", "data", "weather", "measure", "forecast", "headroom", "figures", "report"]


def nbfunc(*names):
    """Every name defined in the dcload modules, in one dict; error if a requested name is missing."""
    ns = {}
    for m in MODULES:
        try:
            ns.update(vars(importlib.import_module(f"dcload.{m}")))
        except ModuleNotFoundError as e:
            if not (e.name or "").startswith("dcload"):
                raise  # a missing library, not a module that isn't written yet
    missing = [n for n in names if n not in ns]
    if missing:
        raise NameError(f"not defined in dcload: {missing}")
    return ns


@pytest.fixture(scope="session")
def smoke_outputs(tmp_path_factory):
    """Run main.py once on simulated data; return its outputs folder."""
    root = tmp_path_factory.mktemp("smoke")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    r = subprocess.run([sys.executable, str(ROOT / "main.py"), "--smoke", "--root", str(root)], env=env,
                       cwd=ROOT, capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stderr[-3000:]
    return root / "outputs"
