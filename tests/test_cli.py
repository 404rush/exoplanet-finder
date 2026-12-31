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

def test_scoring_by_hand(monkeypatch, capsys, tmp_path):
    """Kepler-90 d from the three raw files in tests/data, with its timing typed in."""
    from pathlib import Path
    from exofinder import cli, score
    files = sorted((Path(__file__).parent / "data").glob("*_llc.fits"))
    monkeypatch.chdir(Path(__file__).parents[1])
    monkeypatch.setattr(score, "fetch_star", lambda kepid: files)
    monkeypatch.setattr(score, "draw", lambda result, title: tmp_path / "views.png")
    monkeypatch.setattr(score, "RESULTS", tmp_path)
    line = ["exofinder", "score", "test", "--kic", "11442793", "--period", "59.737", "--t0", "158.96", "--duration", "8"]
    monkeypatch.setattr(sys, "argv", line)
    cli.main()
    assert "called a planet" in capsys.readouterr().out
    assert (tmp_path / "test.json").exists()
    monkeypatch.setattr(sys, "argv", line[:-2])
    with pytest.raises(SystemExit):
        cli.main()


# ﹏𓊝﹏
