import subprocess
import sys

import pytest

from exofinder import catalog


def test_every_step_is_listed():
    out = subprocess.run([sys.executable, "-m", "exofinder.cli", "--help"], capture_output=True, text=True)
    assert out.returncode == 0
    assert all(step in out.stdout for step in ("build", "pack", "train", "evaluate", "compare", "export", "score"))


def test_planet_without_timing_gives_a_clear_error(monkeypatch):
    import pandas as pd
    row = pd.DataFrame({"pl_name": ["X b"], "pl_orbper": [3.0], "pl_tranmid": [float("nan")], "pl_trandur": [2.0]})
    monkeypatch.setattr(catalog, "query", lambda sql: row)
    with pytest.raises(LookupError, match="timing"):
        catalog.planet_by_name("X b")

# ﹏𓊝﹏
