"""The committed data, model, results and page must belong together."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.fixture(autouse=True)
def at_root(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_results_and_page_come_from_this_model():
    from exofinder.train import model_id
    for name in ("test_report.json", "comparison.json"):
        assert json.loads((ROOT / "results" / name).read_text())["model"] == model_id()
    for name in ("model.js", "signals.js"):
        assert model_id() in (ROOT / "web" / name).read_text(encoding="utf-8")


def test_scores_can_be_reproduced(tmp_path):
    from exofinder.evaluate import evaluate
    fresh, stored = evaluate(out=tmp_path), json.loads((ROOT / "results/test_report.json").read_text())
    for key, item in stored["headline"].items():
        assert fresh["headline"][key]["value"] == pytest.approx(item["value"], abs=0.002)
    assert [p["planet"] for p in fresh["kepler_90"]] == [f"Kepler-90 {x}" for x in "bcdefgh"]


# ﹏𓊝﹏
