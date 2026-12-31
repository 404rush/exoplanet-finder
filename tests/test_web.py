"""The browser code must give the same scores as PyTorch, and sensible answers in the lab."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(
    not shutil.which("node") or not (ROOT / "models/ensemble.pt").exists(), reason="needs Node and a trained model")

LOAD = "const fs=require('fs');for(const f of ['model.js','net.js','lab.js'])(0,eval)(fs.readFileSync('web/'+f,'utf8'));"


def node(code, data=None):
    run = subprocess.run(["node", "-e", LOAD + code], input=json.dumps(data), text=True, capture_output=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_browser_scores_match_python(monkeypatch):
    monkeypatch.chdir(ROOT)
    from exofinder.score import as_inputs
    from exofinder.train import Finder

    rng = np.random.default_rng(0)
    signals = []
    for depth in np.geomspace(1e-4, 0.3, 40):
        views = {key: rng.normal(0, 2e-5, 201 if key == "whole" else 101)
                 for key in ("whole", "zoom", "odd", "even", "second", "shift")}
        half = rng.integers(5, 14)
        for key, share in (("zoom", 1), ("odd", 1), ("even", rng.choice([1, 0.6])), ("second", rng.choice([0, 0.3]))):
            views[key][50 - half : 51 + half] -= depth * share
        views["whole"][100] -= depth
        views["facts"] = np.array([rng.uniform(0, 8), rng.uniform(0, 40), 0.5])
        signals.append(views)
    finder = Finder()
    python = [float(finder.score(as_inputs(views))[0]) for views in signals]
    sent = [{**{k: v.tolist() for k, v in views.items() if k != "facts"},
             "distance": views["facts"][0], "certainty": views["facts"][1]} for views in signals]
    browser = node("const p=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(p.map(NET.score)))", sent)
    assert np.std(python) > 0.1
    assert np.abs(np.array(python) - browser).max() < 0.003


def test_browser_prepares_every_clue_like_python(monkeypatch):
    """Checked apart from the networks, since the shipped ones may not read every clue."""
    from exofinder.dataset import prepare
    from test_dataset import raw
    full = raw(1)
    python = prepare(full)
    sent = {**{k: v[0].tolist() for k, v in full.items() if k != "facts"}, "distance": 5.0, "certainty": 30.0}
    code = (ROOT / "web/net.js").read_text(encoding="utf-8").replace("slice(0, ROWS)", "slice(0, 5)").replace("slice(0, FACTS)", "slice(0, 3)")
    run = subprocess.run(["node", "-e", "const fs=require('fs');(0,eval)(fs.readFileSync('web/model.js','utf8'));" + code +
                          ";const p=NET.prepare(JSON.parse(fs.readFileSync(0,'utf8')));console.log(JSON.stringify([Array.from(p.zoom),p.facts,Array.from(p.whole)]))"],
                         input=json.dumps(sent), text=True, capture_output=True, cwd=ROOT)
    zoom, facts, whole = json.loads(run.stdout)
    assert np.allclose(zoom, python["zoom"][0].ravel(), atol=1e-5)
    assert np.allclose(facts, python["facts"][0], atol=1e-5) and np.allclose(whole, python["whole"][0], atol=1e-5)


def test_lab_physics():
    out = node("""
      const d=(o)=>1-LAB.scene({earths:10.91,height:0,shine:0,days:4,...o}).light(0);
      console.log(JSON.stringify({mid:d({}),half:d({shine:1}),miss:d({height:1.2}),
        edge:LAB.scene({earths:109.1,height:0,shine:0.5,days:4}).light(0.5)}))""")
    # A dark disc a tenth of the Sun's width hides a little over 1%, since the middle is brightest.
    assert 0.0115 < out["mid"] < 0.0135
    assert out["half"] == pytest.approx(out["mid"] / 2)  # a twin star's light dilutes the dip
    assert out["miss"] == 0
    assert out["edge"] == pytest.approx(1 - 0.5 / 1.5, abs=1e-6)  # the companion is fully hidden


def test_lab_tells_a_planet_from_two_stars():
    out = node("""
      const s=(o)=>{const v=LAB.views({height:0.2,grain:80,...o});return NET.score(v)};
      console.log(JSON.stringify([s({earths:2,shine:0,days:10}),s({earths:90,shine:0.5,days:5})]))""")
    assert out[0] > 0.9 and out[1] < 0.05


def test_short_dips_are_restored_the_same_way():
    from exofinder.lightcurve import fill_dip
    whole, zoom = np.zeros(201), np.zeros(101)
    zoom[40:61] = -0.001
    for days, hours in ((300, 5), (120, 9), (40, 6)):
        half = 2.5 * hours / 24
        js = node(f"const p=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(LAB.fillDip(p[0],p[1],{days},{hours / 24},{half})))",
                  [whole.tolist(), zoom.tolist()])
        assert np.allclose(js, fill_dip(whole, zoom, days, hours), atol=1e-9)

def test_lab_moves_the_light_only_for_a_star_next_door():
    here, there = node("""
      const v=(away)=>{const o=LAB.views({earths:40,height:0.2,shine:0,days:6,grain:90,away});return [o.distance,o.certainty,Math.max(...o.shift)]};
      console.log(JSON.stringify([v(0),v(5)]))""")
    assert here[1] < 3 and here[2] < 1e-3
    assert there[0] == pytest.approx(5, rel=0.01) and there[1] > 20


# ﹏𓊝﹏
